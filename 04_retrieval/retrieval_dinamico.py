"""
04 - Retrieval Dinâmico e Avançado

Técnicas que vão além do simples "top-k":
1. K dinâmico baseado em score gap
2. Filtragem por threshold de similaridade
3. Filtragem por metadados (source, category, data)
4. Time decay: boost para documentos mais recentes

Executar: python -m 04_retrieval.retrieval_dinamico
"""

import os
import sys
import math
from datetime import datetime, date

import chromadb
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI

# Adiciona o diretório raiz ao path para imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.sample_docs import ALL_DOCUMENTS, get_all_with_metadata
from utils.display import (
    console,
    print_header,
    print_step,
    print_results,
    print_comparison_table,
    print_metrics,
)

load_dotenv()

client = OpenAI()

# ── Constantes ────────────────────────────────────────────────────────────────

EMBEDDING_MODEL = "text-embedding-3-small"
COLLECTION_NAME = "retrieval_dinamico"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
SCORE_THRESHOLD = 0.5
TIME_DECAY_LAMBDA = 0.01  # fator de decaimento temporal
REFERENCE_DATE = date(2025, 1, 1)  # data de referência para cálculo de recência


# ── Funções auxiliares ────────────────────────────────────────────────────────


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Gera embeddings via OpenAI API."""
    response = client.embeddings.create(input=texts, model=EMBEDDING_MODEL)
    return [item.embedding for item in response.data]


def chunk_documents(documents: list[dict]) -> tuple[list[str], list[str], list[dict]]:
    """
    Divide documentos em chunks usando RecursiveCharacterTextSplitter.
    Retorna: (chunks, ids, metadatas)
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n## ", "\n### ", "\n\n", "\n", " ", ""],
    )

    all_chunks = []
    all_ids = []
    all_metadatas = []

    for doc in documents:
        chunks = splitter.split_text(doc["content"])
        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_ids.append(f"{doc['id']}_chunk_{i}")
            all_metadatas.append({
                "doc_id": doc["id"],
                "title": doc["title"],
                "source": doc["source"],
                "category": doc["category"],
                "updated_at": doc["updated_at"],
            })

    return all_chunks, all_ids, all_metadatas


def build_collection() -> chromadb.Collection:
    """
    Cria coleção no ChromaDB com todos os documentos chunkeados e embedados.
    """
    chroma_client = chromadb.Client()
    collection = chroma_client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    chunks, ids, metadatas = chunk_documents(ALL_DOCUMENTS)

    console.print(f"  Gerando embeddings para {len(chunks)} chunks...")
    embeddings = embed_texts(chunks)

    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=ids,
        metadatas=metadatas,
    )

    console.print(f"  [green]✓[/] {collection.count()} chunks indexados no ChromaDB")
    return collection


def retrieve_raw(
    collection: chromadb.Collection,
    query: str,
    n_results: int = 10,
    where: dict | None = None,
) -> list[dict]:
    """
    Busca bruta no ChromaDB. Retorna resultados com scores de similaridade.
    Permite filtros de metadados via cláusula 'where'.
    """
    query_embedding = embed_texts([query])[0]

    query_params = {
        "query_embeddings": [query_embedding],
        "n_results": n_results,
    }
    if where:
        query_params["where"] = where

    results = collection.query(**query_params)

    retrieved = []
    for i in range(len(results["documents"][0])):
        # ChromaDB retorna distance (cosine); convertemos para similarity
        similarity = 1 - results["distances"][0][i]
        retrieved.append({
            "text": results["documents"][0][i],
            "id": results["ids"][0][i],
            "score": similarity,
            "title": results["metadatas"][0][i].get("title", ""),
            "metadata": results["metadatas"][0][i],
        })

    return retrieved


# ── Técnica 1: K dinâmico baseado em score gap ───────────────────────────────


def dynamic_k_retrieval(
    collection: chromadb.Collection,
    query: str,
    max_k: int = 10,
    gap_threshold: float = 0.15,
) -> list[dict]:
    """
    Em vez de k fixo, analisa o gap entre scores consecutivos.
    Se há uma queda abrupta (gap > threshold), corta ali.
    Ex: scores [0.92, 0.90, 0.88, 0.55, 0.50] → retorna apenas os 3 primeiros.
    """
    results = retrieve_raw(collection, query, n_results=max_k)

    if len(results) <= 1:
        return results

    # Encontra o ponto de corte baseado em gap de scores
    cutoff = len(results)
    for i in range(1, len(results)):
        gap = results[i - 1]["score"] - results[i]["score"]
        if gap > gap_threshold:
            cutoff = i
            break

    return results[:cutoff]


# ── Técnica 2: Filtragem por threshold de similaridade ───────────────────────


def threshold_retrieval(
    collection: chromadb.Collection,
    query: str,
    threshold: float = SCORE_THRESHOLD,
    max_k: int = 10,
) -> list[dict]:
    """
    Retorna apenas resultados com score acima de um limiar mínimo.
    Descarta chunks com baixa similaridade que poderiam confundir a LLM.
    """
    results = retrieve_raw(collection, query, n_results=max_k)
    filtered = [r for r in results if r["score"] >= threshold]
    return filtered


# ── Técnica 3: Filtragem por metadados ───────────────────────────────────────


def metadata_filtered_retrieval(
    collection: chromadb.Collection,
    query: str,
    source: str | None = None,
    category: str | None = None,
    min_date: str | None = None,
    k: int = 5,
) -> list[dict]:
    """
    Usa cláusulas 'where' do ChromaDB para filtrar por metadados
    antes de calcular similaridade. Muito mais eficiente que filtrar pós-retrieval.
    """
    # Monta filtros compostos para o ChromaDB
    conditions = []

    if source:
        conditions.append({"source": {"$eq": source}})
    if category:
        conditions.append({"category": {"$eq": category}})
    if min_date:
        conditions.append({"updated_at": {"$gte": min_date}})

    where = None
    if len(conditions) == 1:
        where = conditions[0]
    elif len(conditions) > 1:
        where = {"$and": conditions}

    return retrieve_raw(collection, query, n_results=k, where=where)


# ── Técnica 4: Time decay ────────────────────────────────────────────────────


def time_decay_retrieval(
    collection: chromadb.Collection,
    query: str,
    decay_lambda: float = TIME_DECAY_LAMBDA,
    reference_date: date = REFERENCE_DATE,
    k: int = 10,
) -> list[dict]:
    """
    Multiplica o score de similaridade por um fator de recência.
    Documentos mais recentes recebem boost.
    Fator: exp(-lambda * dias_desde_update)

    Com lambda=0.01:
      - Doc atualizado hoje: fator ~1.0
      - Doc atualizado há 30 dias: fator ~0.74
      - Doc atualizado há 90 dias: fator ~0.41
      - Doc atualizado há 180 dias: fator ~0.17
    """
    results = retrieve_raw(collection, query, n_results=k)

    for r in results:
        updated_at_str = r["metadata"].get("updated_at", "2024-01-01")
        updated_at = datetime.strptime(updated_at_str, "%Y-%m-%d").date()
        days_since = (reference_date - updated_at).days
        # Garante que days_since não seja negativo
        days_since = max(0, days_since)

        decay_factor = math.exp(-decay_lambda * days_since)

        # Salva os scores individuais para exibição
        r["original_score"] = r["score"]
        r["decay_factor"] = decay_factor
        r["days_since_update"] = days_since
        r["score"] = r["score"] * decay_factor

    # Reordena pelo score ajustado
    results.sort(key=lambda x: x["score"], reverse=True)
    return results


# ── Demo ──────────────────────────────────────────────────────────────────────


def main():
    print_header(
        "04 - Retrieval Dinâmico",
        "Técnicas avançadas: k dinâmico, threshold, metadados, time decay",
    )

    # Indexação
    print_step(1, "Indexando documentos com RecursiveCharacterTextSplitter")
    collection = build_collection()

    # ── Query de demonstração ─────────────────────────────────────────────

    query = "Como resolver problemas de conexão com o banco de dados?"
    console.print(f"\n  [bold]Query de demonstração:[/] {query}\n")

    # ── Técnica 1: K Dinâmico ────────────────────────────────────────────

    print_step(2, "K Dinâmico (baseado em gap de scores)")

    # Primeiro mostra o retrieval fixo para comparação
    fixed_results = retrieve_raw(collection, query, n_results=10)
    console.print("[bold]Retrieval fixo (k=10) - todos os 10 resultados:[/]")
    print_results(query, fixed_results, title="Top-10 (k fixo)")

    # Mostra os gaps entre scores
    console.print("\n[bold]Análise de gaps entre scores consecutivos:[/]")
    gaps_data = []
    for i in range(1, min(len(fixed_results), 10)):
        gap = fixed_results[i - 1]["score"] - fixed_results[i]["score"]
        is_cutoff = gap > 0.15
        gaps_data.append({
            "Posição": f"{i} → {i+1}",
            "Score anterior": f"{fixed_results[i-1]['score']:.4f}",
            "Score atual": f"{fixed_results[i]['score']:.4f}",
            "Gap": f"{gap:.4f}",
            "Corte?": ">>> SIM <<<" if is_cutoff else "",
        })
    print_comparison_table(
        gaps_data,
        ["Posição", "Score anterior", "Score atual", "Gap", "Corte?"],
        title="Gaps entre scores",
    )

    # K dinâmico
    dynamic_results = dynamic_k_retrieval(collection, query, max_k=10, gap_threshold=0.15)
    console.print(f"\n[bold green]K dinâmico retornou {len(dynamic_results)} resultados "
                  f"(vs {len(fixed_results)} do k fixo)[/]")
    print_results(query, dynamic_results, title=f"Top-{len(dynamic_results)} (k dinâmico)")

    # ── Técnica 2: Score Threshold ───────────────────────────────────────

    print_step(3, "Score Threshold (mínimo de similaridade)")

    for threshold in [0.3, 0.5, 0.7]:
        filtered = threshold_retrieval(collection, query, threshold=threshold, max_k=10)
        console.print(f"  Threshold = {threshold:.1f}: [yellow]{len(filtered)}[/] resultados passaram")

    console.print()
    best_threshold = 0.5
    threshold_results = threshold_retrieval(collection, query, threshold=best_threshold, max_k=10)
    print_results(query, threshold_results, title=f"Resultados (threshold ≥ {best_threshold})")

    # ── Técnica 3: Filtragem por Metadados ───────────────────────────────

    print_step(4, "Filtragem por Metadados (ChromaDB where clause)")

    # Sem filtro
    console.print("[bold]Sem filtro de metadados:[/]")
    no_filter = retrieve_raw(collection, query, n_results=5)
    print_results(query, no_filter, title="Sem filtro (top-5)")

    # Apenas runbooks
    console.print("[bold]Apenas fonte 'runbook':[/]")
    runbook_only = metadata_filtered_retrieval(collection, query, source="runbook", k=5)
    print_results(query, runbook_only, title="Filtro: source=runbook")

    # Apenas categoria database
    console.print("[bold]Apenas categoria 'database':[/]")
    db_only = metadata_filtered_retrieval(collection, query, category="database", k=5)
    print_results(query, db_only, title="Filtro: category=database")

    # Filtro por data (documentos atualizados a partir de nov/2024)
    console.print("[bold]Documentos atualizados a partir de 2024-11-01:[/]")
    recent = metadata_filtered_retrieval(collection, query, min_date="2024-11-01", k=5)
    print_results(query, recent, title="Filtro: updated_at >= 2024-11-01")

    # Filtros combinados
    console.print("[bold]Filtros combinados (runbook + atualizado desde 2024-11-01):[/]")
    combined = metadata_filtered_retrieval(
        collection, query, source="runbook", min_date="2024-11-01", k=5
    )
    print_results(query, combined, title="Filtro: runbook + recente")

    # ── Técnica 4: Time Decay ────────────────────────────────────────────

    print_step(5, "Time Decay (boost para documentos recentes)")

    console.print(f"  [dim]Data de referência: {REFERENCE_DATE}[/]")
    console.print(f"  [dim]Lambda (taxa de decaimento): {TIME_DECAY_LAMBDA}[/]")
    console.print()

    # Mostra fator de decaimento para cada data de atualização
    decay_examples = []
    for doc in ALL_DOCUMENTS:
        updated = datetime.strptime(doc["updated_at"], "%Y-%m-%d").date()
        days = (REFERENCE_DATE - updated).days
        factor = math.exp(-TIME_DECAY_LAMBDA * max(0, days))
        decay_examples.append({
            "Documento": doc["title"][:40],
            "Atualizado em": doc["updated_at"],
            "Dias atrás": str(days),
            "Fator decay": f"{factor:.4f}",
        })
    print_comparison_table(
        decay_examples,
        ["Documento", "Atualizado em", "Dias atrás", "Fator decay"],
        title="Fatores de Time Decay por documento",
    )

    # Retrieval com time decay
    decay_results = time_decay_retrieval(collection, query, k=10)

    # Comparação: ranking original vs com time decay
    original_results = retrieve_raw(collection, query, n_results=10)

    console.print("[bold]Ranking original (apenas similaridade):[/]")
    print_results(query, original_results, title="Sem time decay")

    console.print("[bold]Ranking com time decay aplicado:[/]")
    print_results(query, decay_results, title="Com time decay")

    # Tabela detalhada mostrando a decomposição do score
    detail_rows = []
    for r in decay_results[:7]:
        detail_rows.append({
            "Chunk": r["id"][:30],
            "Score original": f"{r['original_score']:.4f}",
            "Decay factor": f"{r['decay_factor']:.4f}",
            "Dias": str(r["days_since_update"]),
            "Score final": f"{r['score']:.4f}",
        })
    print_comparison_table(
        detail_rows,
        ["Chunk", "Score original", "Decay factor", "Dias", "Score final"],
        title="Decomposição: score_final = score_original × decay_factor",
    )

    # ── Resumo ───────────────────────────────────────────────────────────

    print_step(6, "Resumo das técnicas")

    summary = [
        {
            "Técnica": "K Fixo (baseline)",
            "Vantagem": "Simples, previsível",
            "Desvantagem": "Retorna ruído quando poucos docs relevantes",
        },
        {
            "Técnica": "K Dinâmico",
            "Vantagem": "Adapta qtd de resultados à query",
            "Desvantagem": "Gap threshold precisa ser calibrado",
        },
        {
            "Técnica": "Score Threshold",
            "Vantagem": "Garante qualidade mínima",
            "Desvantagem": "Pode retornar 0 resultados",
        },
        {
            "Técnica": "Metadados",
            "Vantagem": "Filtro preciso, eficiente (pré-retrieval)",
            "Desvantagem": "Requer metadados bem estruturados",
        },
        {
            "Técnica": "Time Decay",
            "Vantagem": "Prioriza informação atualizada",
            "Desvantagem": "Lambda precisa ajuste por domínio",
        },
    ]
    print_comparison_table(
        summary,
        ["Técnica", "Vantagem", "Desvantagem"],
        title="Comparação das Técnicas de Retrieval",
    )

    console.print("[bold green]Retrieval Dinâmico concluído![/]\n")


if __name__ == "__main__":
    main()

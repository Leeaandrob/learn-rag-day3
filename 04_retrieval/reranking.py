"""
04 - Reranking com Cross-Encoder

Pipeline de retrieval em dois estágios:
1. Bi-encoder (OpenAI embeddings + ChromaDB) → top-20 candidatos (rápido)
2. Cross-encoder (sentence-transformers) → reranking preciso (lento)

O cross-encoder avalia cada par (query, documento) diretamente,
capturando interações entre tokens que o bi-encoder perde.

Executar: python -m 04_retrieval.reranking
"""

import os
import sys
import time

import chromadb
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from sentence_transformers import CrossEncoder

# Adiciona o diretório raiz ao path para imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.sample_docs import ALL_DOCUMENTS
from utils.display import (
    console,
    print_header,
    print_step,
    print_results,
    print_comparison_table,
    print_metrics,
)

load_dotenv()

openai_client = OpenAI()

# ── Constantes ────────────────────────────────────────────────────────────────

EMBEDDING_MODEL = "text-embedding-3-small"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
COLLECTION_NAME = "reranking_demo"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
FIRST_STAGE_K = 20  # candidatos do bi-encoder
FINAL_K = 5         # resultados finais após reranking


# ── Funções auxiliares ────────────────────────────────────────────────────────


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Gera embeddings via OpenAI API (bi-encoder)."""
    response = openai_client.embeddings.create(input=texts, model=EMBEDDING_MODEL)
    return [item.embedding for item in response.data]


def build_collection() -> chromadb.Collection:
    """
    Indexa documentos no ChromaDB com chunking via RecursiveCharacterTextSplitter.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n## ", "\n### ", "\n\n", "\n", " ", ""],
    )

    chroma_client = chromadb.Client()
    collection = chroma_client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    all_chunks = []
    all_ids = []
    all_metadatas = []

    for doc in ALL_DOCUMENTS:
        chunks = splitter.split_text(doc["content"])
        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_ids.append(f"{doc['id']}_chunk_{i}")
            all_metadatas.append({
                "doc_id": doc["id"],
                "title": doc["title"],
                "source": doc["source"],
                "category": doc["category"],
            })

    console.print(f"  Gerando embeddings para {len(all_chunks)} chunks...")
    embeddings = embed_texts(all_chunks)

    collection.add(
        documents=all_chunks,
        embeddings=embeddings,
        ids=all_ids,
        metadatas=all_metadatas,
    )

    console.print(f"  [green]✓[/] {collection.count()} chunks indexados")
    return collection


def load_cross_encoder() -> CrossEncoder:
    """
    Carrega o modelo cross-encoder para reranking.
    ms-marco-MiniLM-L-6-v2: modelo leve treinado no MS MARCO (passage ranking).
    """
    console.print(f"  Carregando cross-encoder: {CROSS_ENCODER_MODEL}...")
    model = CrossEncoder(CROSS_ENCODER_MODEL)
    console.print(f"  [green]✓[/] Cross-encoder carregado")
    return model


# ── Stage 1: Bi-encoder retrieval ────────────────────────────────────────────


def bi_encoder_retrieve(
    collection: chromadb.Collection,
    query: str,
    k: int = FIRST_STAGE_K,
) -> tuple[list[dict], float]:
    """
    Primeiro estágio: busca rápida com bi-encoder via ChromaDB.
    Retorna top-k candidatos e o tempo de execução.
    """
    start = time.time()

    query_embedding = embed_texts([query])[0]
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
    )

    elapsed = time.time() - start

    retrieved = []
    for i in range(len(results["documents"][0])):
        similarity = 1 - results["distances"][0][i]
        retrieved.append({
            "text": results["documents"][0][i],
            "id": results["ids"][0][i],
            "score": similarity,
            "bi_score": similarity,
            "title": results["metadatas"][0][i].get("title", ""),
            "metadata": results["metadatas"][0][i],
        })

    return retrieved, elapsed


# ── Stage 2: Cross-encoder reranking ─────────────────────────────────────────


def cross_encoder_rerank(
    cross_encoder: CrossEncoder,
    query: str,
    candidates: list[dict],
    top_k: int = FINAL_K,
) -> tuple[list[dict], float]:
    """
    Segundo estágio: reranking preciso com cross-encoder.
    Avalia cada par (query, documento) diretamente.

    O cross-encoder processa query e documento juntos no mesmo transformer,
    permitindo atenção cruzada entre os tokens de ambos - captura interações
    que o bi-encoder (que codifica separadamente) não consegue.
    """
    start = time.time()

    # Prepara pares (query, documento) para o cross-encoder
    pairs = [(query, candidate["text"]) for candidate in candidates]

    # Cross-encoder retorna scores de relevância para cada par
    scores = cross_encoder.predict(pairs)

    elapsed = time.time() - start

    # Adiciona cross-encoder score aos resultados
    for i, candidate in enumerate(candidates):
        candidate["cross_score"] = float(scores[i])

    # Reordena pelo score do cross-encoder
    reranked = sorted(candidates, key=lambda x: x["cross_score"], reverse=True)

    # Atualiza o score principal para o cross-encoder score
    for r in reranked:
        r["score"] = r["cross_score"]

    return reranked[:top_k], elapsed


# ── Pipeline completo ────────────────────────────────────────────────────────


def two_stage_retrieve(
    collection: chromadb.Collection,
    cross_encoder: CrossEncoder,
    query: str,
    first_stage_k: int = FIRST_STAGE_K,
    final_k: int = FINAL_K,
) -> dict:
    """
    Pipeline completo de retrieval em 2 estágios.
    Retorna resultados e métricas de timing.
    """
    # Stage 1: bi-encoder
    candidates, bi_time = bi_encoder_retrieve(collection, query, k=first_stage_k)

    # Stage 2: cross-encoder reranking
    reranked, cross_time = cross_encoder_rerank(cross_encoder, query, candidates, top_k=final_k)

    return {
        "candidates": candidates,
        "reranked": reranked,
        "bi_encoder_time": bi_time,
        "cross_encoder_time": cross_time,
        "total_time": bi_time + cross_time,
    }


# ── Demo ──────────────────────────────────────────────────────────────────────


def demo_query(
    collection: chromadb.Collection,
    cross_encoder: CrossEncoder,
    query: str,
    step_num: int,
    description: str,
):
    """Executa pipeline completo e exibe comparação detalhada para uma query."""

    print_step(step_num, description)
    console.print(f"  [bold]Query:[/] {query}\n")

    result = two_stage_retrieve(collection, cross_encoder, query)

    # Mostra resultados do bi-encoder (top-5 dos 20 candidatos)
    bi_top5 = result["candidates"][:FINAL_K]
    print_results(query, bi_top5, title=f"Stage 1: Bi-encoder (top-{FINAL_K} de {FIRST_STAGE_K})")

    # Mostra resultados rerankeados
    print_results(query, result["reranked"], title=f"Stage 2: Cross-encoder reranking (top-{FINAL_K})")

    # Tabela de comparação detalhada: posição antes vs depois
    comparison_rows = []
    # Cria mapa de posição original (bi-encoder)
    bi_rank_map = {r["id"]: i + 1 for i, r in enumerate(result["candidates"])}

    for new_rank, r in enumerate(result["reranked"]):
        old_rank = bi_rank_map.get(r["id"], "?")
        move = old_rank - (new_rank + 1) if isinstance(old_rank, int) else 0
        if move > 0:
            move_str = f"+{move} posicoes"
        elif move < 0:
            move_str = f"{move} posicoes"
        else:
            move_str = "="

        comparison_rows.append({
            "Rank final": str(new_rank + 1),
            "Rank bi-enc": str(old_rank),
            "Mudanca": move_str,
            "Bi-score": f"{r.get('bi_score', 0):.4f}",
            "Cross-score": f"{r.get('cross_score', 0):.4f}",
            "Chunk": r["id"][:35],
        })

    print_comparison_table(
        comparison_rows,
        ["Rank final", "Rank bi-enc", "Mudanca", "Bi-score", "Cross-score", "Chunk"],
        title="Comparacao: Bi-encoder vs Cross-encoder ranking",
    )

    # Métricas de tempo
    print_metrics({
        "Bi-encoder (Stage 1)": f"{result['bi_encoder_time']:.3f}s ({FIRST_STAGE_K} candidatos)",
        "Cross-encoder (Stage 2)": f"{result['cross_encoder_time']:.3f}s ({FIRST_STAGE_K} pares avaliados)",
        "Tempo total": f"{result['total_time']:.3f}s",
        "Speedup bi vs cross": f"{result['cross_encoder_time'] / max(result['bi_encoder_time'], 0.001):.1f}x mais lento",
    }, title="Timing")


def main():
    print_header(
        "04 - Reranking com Cross-Encoder",
        "Pipeline 2 estagios: bi-encoder (rapido) + cross-encoder (preciso)",
    )

    # Setup
    print_step(1, "Preparando indice e modelos")
    collection = build_collection()
    cross_encoder = load_cross_encoder()

    # ── Demo 1: Query onde reranking faz diferença significativa ──────────

    demo_query(
        collection,
        cross_encoder,
        query="Como resolver erro de muitas conexões no PostgreSQL?",
        step_num=2,
        description="Query tecnica especifica (reranking deve priorizar runbook de DB)",
    )

    # ── Demo 2: Query ambígua que beneficia do reranking ─────────────────

    demo_query(
        collection,
        cross_encoder,
        query="processo para colocar nova versão no ar",
        step_num=3,
        description="Query coloquial sobre deploy (cross-encoder entende melhor a intencao)",
    )

    # ── Demo 3: Query sobre arquitetura ──────────────────────────────────

    demo_query(
        collection,
        cross_encoder,
        query="quais bancos de dados o sistema usa e para que serve cada um?",
        step_num=4,
        description="Query sobre arquitetura (precisa encontrar doc de visao geral)",
    )

    # ── Análise: por que cross-encoder é melhor? ─────────────────────────

    print_step(5, "Por que o cross-encoder melhora o ranking?")

    console.print("""
[bold]Bi-encoder (Stage 1):[/]
  - Codifica query e documento SEPARADAMENTE
  - Compara via similaridade de cosseno no espaco de embeddings
  - Rapido: O(1) por documento (embedding pre-computado)
  - Perde interacoes sutis entre query e documento

[bold]Cross-encoder (Stage 2):[/]
  - Processa query e documento JUNTOS no mesmo transformer
  - Atencao cruzada entre tokens da query e do documento
  - Lento: O(n) passagens pelo modelo para n candidatos
  - Captura relevancia semantica que o bi-encoder perde

[bold]Por que 2 estagios?[/]
  - Cross-encoder em TODOS os docs seria proibitivamente lento
  - Bi-encoder filtra rapidamente de milhares para dezenas
  - Cross-encoder faz reranking preciso nos poucos candidatos
  - Melhor trade-off entre qualidade e latencia
""")

    # ── Benchmark: tempo vs número de candidatos ─────────────────────────

    print_step(6, "Benchmark: tempo do cross-encoder vs numero de candidatos")

    query = "Como funciona a autenticação OAuth 2.0?"

    benchmark_rows = []
    for n_candidates in [5, 10, 20]:
        # Stage 1
        candidates, bi_time = bi_encoder_retrieve(collection, query, k=n_candidates)

        # Stage 2
        _, cross_time = cross_encoder_rerank(cross_encoder, query, candidates, top_k=5)

        benchmark_rows.append({
            "Candidatos": str(n_candidates),
            "Bi-encoder": f"{bi_time:.3f}s",
            "Cross-encoder": f"{cross_time:.3f}s",
            "Total": f"{bi_time + cross_time:.3f}s",
            "Cross/Total": f"{cross_time / (bi_time + cross_time) * 100:.0f}%",
        })

    print_comparison_table(
        benchmark_rows,
        ["Candidatos", "Bi-encoder", "Cross-encoder", "Total", "Cross/Total"],
        title="Tempo por numero de candidatos rerankeados",
    )

    # ── Resumo ───────────────────────────────────────────────────────────

    print_step(7, "Resumo")

    summary = [
        {
            "Aspecto": "Velocidade",
            "Bi-encoder": "Muito rapido (embedding pre-computado)",
            "Cross-encoder": "Lento (avalia cada par individualmente)",
        },
        {
            "Aspecto": "Qualidade",
            "Bi-encoder": "Boa para recall (encontrar candidatos)",
            "Cross-encoder": "Excelente para precision (ordenar corretamente)",
        },
        {
            "Aspecto": "Escalabilidade",
            "Bi-encoder": "Escala para milhoes de docs",
            "Cross-encoder": "Pratico apenas para dezenas/centenas",
        },
        {
            "Aspecto": "Uso ideal",
            "Bi-encoder": "Stage 1: filtragem rapida",
            "Cross-encoder": "Stage 2: reranking preciso",
        },
    ]
    print_comparison_table(
        summary,
        ["Aspecto", "Bi-encoder", "Cross-encoder"],
        title="Bi-encoder vs Cross-encoder",
    )

    console.print("[bold green]Reranking com Cross-Encoder concluido![/]\n")


if __name__ == "__main__":
    main()

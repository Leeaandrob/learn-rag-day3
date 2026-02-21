"""
Comparação de dimensões de embeddings usando modelos OpenAI.

Compara text-embedding-3-small e text-embedding-3-large com diferentes
configurações de dimensão, analisando tempo, memória estimada e qualidade
de retrieval.

Executar: python -m 03_embeddings.comparacao_dimensoes
"""

import os
import sys
import time

# Ajuste de path para importar módulos do projeto
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

from data.sample_docs import ALL_DOCUMENTS, get_all_texts
from utils.display import (
    console,
    print_header,
    print_step,
    print_comparison_table,
    print_results,
    print_metrics,
)

load_dotenv()

# ── Configuração do cliente OpenAI ───────────────────────────────────────────
client = OpenAI()

# ── Configurações de modelos e dimensões para teste ──────────────────────────
CONFIGS = [
    {"model": "text-embedding-3-small", "dimensions": 512, "label": "small-512"},
    {"model": "text-embedding-3-small", "dimensions": None, "label": "small-1536 (default)"},
    {"model": "text-embedding-3-large", "dimensions": 1024, "label": "large-1024"},
    {"model": "text-embedding-3-large", "dimensions": None, "label": "large-3072 (default)"},
]

# Dimensões padrão de cada modelo (quando dimensions=None)
DEFAULT_DIMS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
}

# ── Queries de teste para avaliar qualidade de retrieval ─────────────────────
TEST_QUERIES = [
    "Como funciona a autenticação na API?",
    "Qual o processo de deploy em produção?",
    "Como resolver problema de conexão no PostgreSQL?",
    "Quais são os canais do Slack importantes para o time?",
]


def chunk_documents(documents: list[dict], chunk_size: int = 500, chunk_overlap: int = 100) -> list[dict]:
    """
    Divide os documentos em chunks menores usando RecursiveCharacterTextSplitter.
    Retorna lista de dicts com 'text', 'doc_id' e 'title'.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", " "],
    )

    chunks = []
    for doc in documents:
        splits = splitter.split_text(doc["content"])
        for i, text in enumerate(splits):
            chunks.append({
                "text": text,
                "doc_id": doc["id"],
                "title": doc["title"],
                "chunk_index": i,
            })
    return chunks


def embed_texts(texts: list[str], model: str, dimensions: int | None = None) -> list[list[float]]:
    """
    Gera embeddings para uma lista de textos usando a API da OpenAI.
    Usa o parâmetro dimensions quando especificado.
    """
    kwargs = {"model": model, "input": texts}
    if dimensions is not None:
        kwargs["dimensions"] = dimensions

    response = client.embeddings.create(**kwargs)
    return [item.embedding for item in response.data]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Calcula similaridade de cosseno entre dois vetores."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def search_top_k(
    query_embedding: list[float],
    doc_embeddings: list[list[float]],
    chunks: list[dict],
    k: int = 3,
) -> list[dict]:
    """
    Busca os k chunks mais similares à query usando similaridade de cosseno.
    Retorna lista de dicts com score, id, title e text.
    """
    query_vec = np.array(query_embedding)
    scores = []
    for i, emb in enumerate(doc_embeddings):
        sim = cosine_similarity(query_vec, np.array(emb))
        scores.append((sim, i))

    # Ordenar por score decrescente
    scores.sort(key=lambda x: x[0], reverse=True)

    results = []
    for score, idx in scores[:k]:
        chunk = chunks[idx]
        results.append({
            "score": score,
            "id": chunk["doc_id"],
            "title": chunk["title"],
            "text": chunk["text"],
        })
    return results


def run_config(config: dict, chunks: list[dict]) -> dict:
    """
    Executa embedding + retrieval para uma configuração específica.
    Retorna métricas e resultados de busca.
    """
    model = config["model"]
    dimensions = config["dimensions"]
    label = config["label"]

    console.print(f"\n[bold green]▶ Processando:[/] {label} (model={model}, dimensions={dimensions})")

    texts = [c["text"] for c in chunks]

    # Medir tempo de embedding
    start = time.perf_counter()
    doc_embeddings = embed_texts(texts, model, dimensions)
    embed_time = time.perf_counter() - start

    # Dimensão real obtida
    actual_dims = len(doc_embeddings[0])

    # Estimativa de memória: dimensões × num_chunks × 4 bytes (float32)
    num_chunks = len(chunks)
    memory_bytes = actual_dims * num_chunks * 4
    memory_kb = memory_bytes / 1024
    memory_mb = memory_kb / 1024

    console.print(f"  Dimensão real: {actual_dims}")
    console.print(f"  Chunks embedados: {num_chunks}")
    console.print(f"  Tempo: {embed_time:.2f}s")
    console.print(f"  Memória estimada: {memory_kb:.1f} KB ({memory_mb:.4f} MB)")

    # Executar queries de teste
    query_results = {}
    for query in TEST_QUERIES:
        query_emb = embed_texts([query], model, dimensions)[0]
        results = search_top_k(query_emb, doc_embeddings, chunks, k=3)
        query_results[query] = results

    return {
        "label": label,
        "model": model,
        "dimensions": actual_dims,
        "embed_time": embed_time,
        "memory_kb": memory_kb,
        "memory_mb": memory_mb,
        "num_chunks": num_chunks,
        "query_results": query_results,
    }


def main():
    print_header(
        "Comparação de Dimensões de Embeddings",
        "text-embedding-3-small vs text-embedding-3-large com dimensões variadas",
    )

    # ── Step 1: Preparar chunks ──────────────────────────────────────────────
    print_step(1, "Preparar documentos e chunks")

    chunks = chunk_documents(ALL_DOCUMENTS)
    console.print(f"Total de documentos: {len(ALL_DOCUMENTS)}")
    console.print(f"Total de chunks: {len(chunks)}")

    # Mostrar preview dos primeiros chunks
    for i, chunk in enumerate(chunks[:3]):
        preview = chunk["text"][:80].replace("\n", " ")
        console.print(f"  Chunk {i}: [dim]{preview}...[/]")

    # ── Step 2: Gerar embeddings para cada configuração ──────────────────────
    print_step(2, "Gerar embeddings com diferentes configurações")

    all_results = []
    for config in CONFIGS:
        result = run_config(config, chunks)
        all_results.append(result)

    # ── Step 3: Tabela comparativa de métricas ───────────────────────────────
    print_step(3, "Comparação de métricas entre configurações")

    comparison_rows = []
    for r in all_results:
        comparison_rows.append({
            "Configuração": r["label"],
            "Modelo": r["model"],
            "Dimensões": str(r["dimensions"]),
            "Tempo (s)": f"{r['embed_time']:.2f}",
            "Memória Est.": f"{r['memory_kb']:.1f} KB",
            "Chunks": str(r["num_chunks"]),
        })

    print_comparison_table(
        rows=comparison_rows,
        columns=["Configuração", "Modelo", "Dimensões", "Tempo (s)", "Memória Est.", "Chunks"],
        title="Comparação de Configurações de Embedding",
    )

    # ── Step 4: Comparar resultados de retrieval por query ───────────────────
    print_step(4, "Comparação de retrieval por query")

    for query in TEST_QUERIES:
        console.print(f"\n[bold magenta]Query:[/] {query}\n")

        # Tabela com top-3 doc_ids para cada configuração
        retrieval_rows = []
        for r in all_results:
            results = r["query_results"][query]
            top_ids = [res["id"] for res in results]
            top_scores = [f"{res['score']:.4f}" for res in results]
            retrieval_rows.append({
                "Configuração": r["label"],
                "Top-1 (ID)": top_ids[0] if len(top_ids) > 0 else "-",
                "Score 1": top_scores[0] if len(top_scores) > 0 else "-",
                "Top-2 (ID)": top_ids[1] if len(top_ids) > 1 else "-",
                "Score 2": top_scores[1] if len(top_scores) > 1 else "-",
                "Top-3 (ID)": top_ids[2] if len(top_ids) > 2 else "-",
                "Score 3": top_scores[2] if len(top_scores) > 2 else "-",
            })

        print_comparison_table(
            rows=retrieval_rows,
            columns=["Configuração", "Top-1 (ID)", "Score 1", "Top-2 (ID)", "Score 2", "Top-3 (ID)", "Score 3"],
            title="Resultados de Retrieval",
        )

    # ── Step 5: Análise de trade-offs ────────────────────────────────────────
    print_step(5, "Análise de trade-offs")

    # Encontrar configuração mais rápida e mais lenta
    fastest = min(all_results, key=lambda x: x["embed_time"])
    slowest = max(all_results, key=lambda x: x["embed_time"])
    smallest_mem = min(all_results, key=lambda x: x["memory_kb"])
    largest_mem = max(all_results, key=lambda x: x["memory_kb"])

    tradeoff_metrics = {
        "Mais rápido": f"{fastest['label']} ({fastest['embed_time']:.2f}s)",
        "Mais lento": f"{slowest['label']} ({slowest['embed_time']:.2f}s)",
        "Menor memória": f"{smallest_mem['label']} ({smallest_mem['memory_kb']:.1f} KB)",
        "Maior memória": f"{largest_mem['label']} ({largest_mem['memory_kb']:.1f} KB)",
        "Razão memória (max/min)": f"{largest_mem['memory_kb'] / smallest_mem['memory_kb']:.1f}x",
        "Razão tempo (max/min)": f"{slowest['embed_time'] / fastest['embed_time']:.1f}x",
    }

    print_metrics(tradeoff_metrics, title="Trade-offs de Dimensão")

    console.print("\n[bold blue]Conclusão:[/]")
    console.print(
        "  • Dimensões menores = menos memória e geralmente mais rápido para busca\n"
        "  • Dimensões maiores = potencialmente melhor qualidade semântica\n"
        "  • O parâmetro [bold]dimensions[/] da API OpenAI permite ajustar sem retreinar\n"
        "  • Para produção, testar no seu domínio específico para encontrar o sweet spot\n"
    )


if __name__ == "__main__":
    main()

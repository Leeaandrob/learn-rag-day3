"""
Comparação de configurações de índice HNSW no ChromaDB.

Testa diferentes parâmetros HNSW (M, construction_ef, search_ef) e compara
com busca brute-force por similaridade de cosseno. Analisa tempo de construção,
tempo de query e qualidade dos resultados.

Executar: python -m 03_embeddings.index_design
"""

import os
import sys
import time
import shutil
import tempfile

# Ajuste de path para importar módulos do projeto
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import chromadb
from dotenv import load_dotenv
from openai import OpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

from data.sample_docs import ALL_DOCUMENTS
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

# Modelo de embedding padrão
EMBEDDING_MODEL = "text-embedding-3-small"

# ── Configurações de índice HNSW para teste ──────────────────────────────────
INDEX_CONFIGS = [
    {
        "name": "HNSW Default",
        "description": "Configuração padrão do ChromaDB",
        "metadata": {
            "hnsw:M": 16,
            "hnsw:construction_ef": 100,
            "hnsw:search_ef": 100,
        },
    },
    {
        "name": "HNSW High Recall",
        "description": "Otimizado para alta qualidade de resultados",
        "metadata": {
            "hnsw:M": 48,
            "hnsw:construction_ef": 200,
            "hnsw:search_ef": 200,
        },
    },
    {
        "name": "HNSW Fast Search",
        "description": "Otimizado para velocidade de busca",
        "metadata": {
            "hnsw:M": 8,
            "hnsw:construction_ef": 50,
            "hnsw:search_ef": 10,
        },
    },
]

# ── Queries de teste ─────────────────────────────────────────────────────────
TEST_QUERIES = [
    "Como funciona a autenticação OAuth na API?",
    "Qual o processo de deploy com Kubernetes?",
    "Como resolver problemas de conexão no PostgreSQL?",
    "Quais são as boas práticas de onboarding?",
    "Como funciona o cache Redis e invalidação?",
    "Qual a arquitetura de microsserviços do sistema?",
]


def chunk_documents(documents: list[dict], chunk_size: int = 500, chunk_overlap: int = 100) -> list[dict]:
    """
    Divide os documentos em chunks menores.
    Retorna lista de dicts com texto e metadados.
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
                "id": f"{doc['id']}_chunk{i}",
                "text": text,
                "doc_id": doc["id"],
                "title": doc["title"],
                "source": doc["source"],
                "category": doc["category"],
            })
    return chunks


def generate_embeddings(texts: list[str]) -> list[list[float]]:
    """
    Gera embeddings usando a API OpenAI.
    Faz batch de até 2048 textos por chamada.
    """
    all_embeddings = []
    batch_size = 2048

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        batch_embeddings = [item.embedding for item in response.data]
        all_embeddings.extend(batch_embeddings)

    return all_embeddings


def cosine_similarity_matrix(query_vec: np.ndarray, doc_vecs: np.ndarray) -> np.ndarray:
    """
    Calcula similaridade de cosseno entre um vetor de query e todos os vetores de docs.
    Abordagem vetorizada com numpy para brute-force eficiente.
    """
    # Normalizar vetores
    query_norm = query_vec / np.linalg.norm(query_vec)
    doc_norms = doc_vecs / np.linalg.norm(doc_vecs, axis=1, keepdims=True)

    # Produto escalar = cosseno (vetores já normalizados)
    similarities = doc_norms @ query_norm
    return similarities


def brute_force_search(
    query_embedding: list[float],
    doc_embeddings: np.ndarray,
    chunks: list[dict],
    k: int = 5,
) -> tuple[list[dict], float]:
    """
    Busca brute-force por similaridade de cosseno.
    Retorna resultados e tempo de busca.
    """
    query_vec = np.array(query_embedding)

    start = time.perf_counter()
    similarities = cosine_similarity_matrix(query_vec, doc_embeddings)
    top_indices = np.argsort(similarities)[::-1][:k]
    query_time = time.perf_counter() - start

    results = []
    for idx in top_indices:
        results.append({
            "id": chunks[idx]["doc_id"],
            "title": chunks[idx]["title"],
            "text": chunks[idx]["text"],
            "score": float(similarities[idx]),
        })

    return results, query_time


def build_chromadb_index(
    config: dict,
    chunks: list[dict],
    embeddings: list[list[float]],
    persist_dir: str,
) -> tuple[chromadb.Collection, float]:
    """
    Cria uma collection no ChromaDB com configurações HNSW específicas.
    Retorna a collection e o tempo de construção.
    """
    # Criar cliente persistente em diretório temporário
    chroma_client = chromadb.PersistentClient(path=persist_dir)

    # Remover collection se existir (para testes limpos)
    collection_name = config["name"].lower().replace(" ", "_")
    try:
        chroma_client.delete_collection(collection_name)
    except Exception:
        pass

    start = time.perf_counter()

    # Criar collection com metadados HNSW
    collection = chroma_client.create_collection(
        name=collection_name,
        metadata={
            "hnsw:space": "cosine",
            **config["metadata"],
        },
    )

    # Inserir documentos com embeddings pré-computados
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=embeddings,
        metadatas=[
            {"doc_id": c["doc_id"], "title": c["title"], "source": c["source"]}
            for c in chunks
        ],
    )

    build_time = time.perf_counter() - start

    return collection, build_time


def query_chromadb(
    collection: chromadb.Collection,
    query_embedding: list[float],
    k: int = 5,
) -> tuple[list[dict], float]:
    """
    Executa query no ChromaDB e retorna resultados + tempo.
    """
    start = time.perf_counter()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
        include=["documents", "distances", "metadatas"],
    )
    query_time = time.perf_counter() - start

    # Converter formato ChromaDB para formato padrão
    formatted = []
    if results["ids"] and results["ids"][0]:
        for i in range(len(results["ids"][0])):
            # ChromaDB retorna distância (cosine distance), converter para similaridade
            distance = results["distances"][0][i]
            similarity = 1.0 - distance  # cosine distance → cosine similarity

            formatted.append({
                "id": results["metadatas"][0][i].get("doc_id", results["ids"][0][i]),
                "title": results["metadatas"][0][i].get("title", ""),
                "text": results["documents"][0][i],
                "score": similarity,
            })

    return formatted, query_time


def main():
    print_header(
        "Comparação de Configurações de Índice",
        "HNSW com diferentes parâmetros vs Brute-Force (cosine similarity)",
    )

    # ── Step 1: Preparar chunks e embeddings ─────────────────────────────────
    print_step(1, "Preparar documentos, chunks e embeddings")

    chunks = chunk_documents(ALL_DOCUMENTS)
    console.print(f"Total de documentos: {len(ALL_DOCUMENTS)}")
    console.print(f"Total de chunks: {len(chunks)}")

    console.print("\n[dim]Gerando embeddings com OpenAI (text-embedding-3-small)...[/]")
    texts = [c["text"] for c in chunks]
    start = time.perf_counter()
    embeddings = generate_embeddings(texts)
    embed_time = time.perf_counter() - start
    console.print(f"Embeddings gerados em {embed_time:.2f}s (dimensão: {len(embeddings[0])})")

    # Pré-gerar embeddings das queries também
    console.print("[dim]Gerando embeddings das queries de teste...[/]")
    query_embeddings = generate_embeddings(TEST_QUERIES)

    # Converter embeddings para numpy array (para brute-force)
    doc_embeddings_np = np.array(embeddings)

    # ── Step 2: Construir índices ChromaDB ───────────────────────────────────
    print_step(2, "Construir índices ChromaDB com diferentes configurações HNSW")

    # Diretório temporário para os bancos ChromaDB
    temp_base = tempfile.mkdtemp(prefix="chroma_index_test_")

    index_results = {}

    for config in INDEX_CONFIGS:
        console.print(f"\n[bold green]▶ {config['name']}:[/] {config['description']}")
        console.print(f"  Parâmetros: {config['metadata']}")

        persist_dir = os.path.join(temp_base, config["name"].lower().replace(" ", "_"))
        collection, build_time = build_chromadb_index(config, chunks, embeddings, persist_dir)

        console.print(f"  Tempo de construção: {build_time:.4f}s")

        index_results[config["name"]] = {
            "collection": collection,
            "build_time": build_time,
            "config": config,
        }

    # ── Step 3: Benchmark de queries ─────────────────────────────────────────
    print_step(3, "Benchmark de queries (tempo médio e resultados)")

    # Número de repetições para medir tempo médio
    NUM_REPEATS = 5
    K = 5  # top-k resultados

    benchmark_data = {}

    # Brute-force benchmark
    console.print("\n[bold green]▶ Brute-Force (numpy cosine similarity)[/]")
    bf_query_times = []
    bf_results_per_query = {}

    for qi, query in enumerate(TEST_QUERIES):
        times = []
        for _ in range(NUM_REPEATS):
            results, qt = brute_force_search(query_embeddings[qi], doc_embeddings_np, chunks, k=K)
            times.append(qt)
        avg_time = np.mean(times)
        bf_query_times.append(avg_time)
        bf_results_per_query[query] = results
        console.print(f"  Query {qi + 1}: {avg_time * 1000:.3f}ms (avg)")

    benchmark_data["Brute-Force"] = {
        "build_time": 0.0,  # sem tempo de construção de índice
        "avg_query_time": np.mean(bf_query_times),
        "query_times": bf_query_times,
        "results": bf_results_per_query,
    }

    # ChromaDB benchmarks
    for name, data in index_results.items():
        console.print(f"\n[bold green]▶ {name}[/]")
        query_times = []
        results_per_query = {}

        for qi, query in enumerate(TEST_QUERIES):
            times = []
            results = None
            for _ in range(NUM_REPEATS):
                results, qt = query_chromadb(data["collection"], query_embeddings[qi], k=K)
                times.append(qt)
            avg_time = np.mean(times)
            query_times.append(avg_time)
            results_per_query[query] = results
            console.print(f"  Query {qi + 1}: {avg_time * 1000:.3f}ms (avg)")

        benchmark_data[name] = {
            "build_time": data["build_time"],
            "avg_query_time": np.mean(query_times),
            "query_times": query_times,
            "results": results_per_query,
        }

    # ── Step 4: Tabela comparativa de tempos ─────────────────────────────────
    print_step(4, "Tabela comparativa de tempos")

    timing_rows = []
    for name, data in benchmark_data.items():
        timing_rows.append({
            "Índice": name,
            "Build (s)": f"{data['build_time']:.4f}" if data["build_time"] > 0 else "N/A",
            "Query Avg (ms)": f"{data['avg_query_time'] * 1000:.3f}",
            "Query Min (ms)": f"{min(data['query_times']) * 1000:.3f}",
            "Query Max (ms)": f"{max(data['query_times']) * 1000:.3f}",
        })

    print_comparison_table(
        rows=timing_rows,
        columns=["Índice", "Build (s)", "Query Avg (ms)", "Query Min (ms)", "Query Max (ms)"],
        title="Comparação de Tempos",
    )

    # ── Step 5: Comparar qualidade dos resultados ────────────────────────────
    print_step(5, "Comparação de qualidade dos resultados")

    # Usar brute-force como ground truth (busca exata)
    console.print("[dim]Usando Brute-Force como ground truth (busca exata por cosseno)[/]\n")

    quality_rows = []

    for name, data in benchmark_data.items():
        if name == "Brute-Force":
            continue

        # Calcular overlap com brute-force para cada query
        overlaps = []
        for query in TEST_QUERIES:
            bf_ids = set(r["id"] for r in benchmark_data["Brute-Force"]["results"][query])
            index_ids = set(r["id"] for r in data["results"][query])
            overlap = len(bf_ids & index_ids) / len(bf_ids) if bf_ids else 0
            overlaps.append(overlap)

        avg_overlap = np.mean(overlaps)
        quality_rows.append({
            "Índice": name,
            "Recall@5 vs BF": f"{avg_overlap:.1%}",
            "Overlap por Query": " | ".join(f"{o:.0%}" for o in overlaps),
        })

    print_comparison_table(
        rows=quality_rows,
        columns=["Índice", "Recall@5 vs BF", "Overlap por Query"],
        title="Qualidade vs Brute-Force (Ground Truth)",
    )

    # ── Step 6: Resultados detalhados por query ──────────────────────────────
    print_step(6, "Resultados detalhados para queries selecionadas")

    # Mostrar resultados detalhados para as 2 primeiras queries
    for query in TEST_QUERIES[:2]:
        console.print(f"\n[bold magenta]Query:[/] {query}\n")

        for name in ["Brute-Force"] + [c["name"] for c in INDEX_CONFIGS]:
            if name in benchmark_data:
                results = benchmark_data[name]["results"][query]
                print_results(query=f"{name}", results=results[:3], title=f"Top-3 ({name})")

    # ── Step 7: Análise final ────────────────────────────────────────────────
    print_step(7, "Análise e recomendações")

    # Encontrar o mais rápido para query
    fastest_name = min(benchmark_data, key=lambda k: benchmark_data[k]["avg_query_time"])
    slowest_name = max(benchmark_data, key=lambda k: benchmark_data[k]["avg_query_time"])

    analysis_metrics = {
        "Query mais rápida": f"{fastest_name} ({benchmark_data[fastest_name]['avg_query_time'] * 1000:.3f}ms)",
        "Query mais lenta": f"{slowest_name} ({benchmark_data[slowest_name]['avg_query_time'] * 1000:.3f}ms)",
        "Speedup (mais rápido vs lento)": f"{benchmark_data[slowest_name]['avg_query_time'] / benchmark_data[fastest_name]['avg_query_time']:.1f}x",
    }

    print_metrics(analysis_metrics, title="Resumo de Performance")

    console.print("\n[bold blue]Conclusões:[/]")
    console.print(
        "  • [bold]Brute-force[/] garante resultados exatos mas não escala para milhões de docs\n"
        "  • [bold]HNSW Default[/] é um bom equilíbrio entre velocidade e qualidade\n"
        "  • [bold]HNSW High Recall[/] (M=48, ef=200) melhora qualidade com custo em memória e build time\n"
        "  • [bold]HNSW Fast Search[/] (M=8, ef=10) prioriza velocidade, pode perder resultados relevantes\n"
        "  • Com poucos documentos a diferença é mínima; os parâmetros importam com >100K docs\n"
        "  • Em produção, faça tuning de M e ef baseado no tamanho real do corpus\n"
    )

    # Limpar diretório temporário
    try:
        shutil.rmtree(temp_base)
        console.print("[dim]Diretório temporário removido.[/]")
    except Exception:
        console.print(f"[dim]Diretório temporário em: {temp_base}[/]")


if __name__ == "__main__":
    main()

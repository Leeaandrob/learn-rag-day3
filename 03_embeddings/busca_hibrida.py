"""
Busca Híbrida: Dense (vetorial) + Sparse (BM25) com Reciprocal Rank Fusion.

Combina embeddings OpenAI via ChromaDB (busca densa/semântica) com BM25
(busca esparsa/lexical) usando RRF para fundir rankings. Demonstra cenários
onde cada abordagem brilha e como a busca híbrida supera ambas isoladamente.

Executar: python -m 03_embeddings.busca_hibrida
"""

import os
import sys
import re
import time
import tempfile
import shutil
from collections import defaultdict

# Ajuste de path para importar módulos do projeto
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import chromadb
from dotenv import load_dotenv
from openai import OpenAI
from rank_bm25 import BM25Okapi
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

# ── Configuração ─────────────────────────────────────────────────────────────
client = OpenAI()
EMBEDDING_MODEL = "text-embedding-3-small"

# Constante k para Reciprocal Rank Fusion
RRF_K = 60

# ── Queries de teste organizadas por tipo ────────────────────────────────────
# Queries onde BM25 (termos exatos) tende a ser melhor
KEYWORD_QUERIES = [
    "kubectl rollout undo deployment",
    "pg_stat_activity pg_terminate_backend",
    "rate limiting HTTP 429 Retry-After",
]

# Queries onde busca semântica tende a ser melhor
SEMANTIC_QUERIES = [
    "Como garantir que a aplicação continua funcionando quando uma dependência fica lenta?",
    "Qual a melhor forma de um desenvolvedor novo começar a contribuir?",
    "Como evitar que dados antigos sejam exibidos para o usuário?",
]

# Queries mistas (beneficiam da combinação)
HYBRID_QUERIES = [
    "Como configurar autenticação OAuth com tokens JWT na API Gateway?",
    "Processo de deploy canary com ArgoCD no Kubernetes",
    "Resolver connection pool exhaustion no PostgreSQL com PgBouncer",
]

ALL_TEST_QUERIES = KEYWORD_QUERIES + SEMANTIC_QUERIES + HYBRID_QUERIES


def chunk_documents(documents: list[dict], chunk_size: int = 500, chunk_overlap: int = 100) -> list[dict]:
    """
    Divide documentos em chunks menores com metadados preservados.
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


def tokenize_for_bm25(text: str) -> list[str]:
    """
    Tokeniza texto para BM25: lowercase, remove pontuação, split por espaço.
    Mantém tokens com pelo menos 2 caracteres.
    """
    text = text.lower()
    # Remover pontuação mas manter letras, números, espaços e acentos
    text = re.sub(r"[^\w\s]", " ", text)
    tokens = text.split()
    # Filtrar tokens muito curtos
    return [t for t in tokens if len(t) >= 2]


class DenseRetriever:
    """
    Retriever denso usando embeddings OpenAI + ChromaDB.
    Busca semântica baseada em similaridade de cosseno.
    """

    def __init__(self, chunks: list[dict], persist_dir: str):
        self.chunks = chunks
        self.chunk_map = {c["id"]: c for c in chunks}

        # Gerar embeddings
        console.print("[dim]  Gerando embeddings OpenAI...[/]")
        texts = [c["text"] for c in chunks]
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
        self.embeddings = [item.embedding for item in response.data]

        # Criar índice ChromaDB
        console.print("[dim]  Construindo índice ChromaDB...[/]")
        self.chroma_client = chromadb.PersistentClient(path=persist_dir)

        try:
            self.chroma_client.delete_collection("dense_search")
        except Exception:
            pass

        self.collection = self.chroma_client.create_collection(
            name="dense_search",
            metadata={"hnsw:space": "cosine"},
        )

        self.collection.add(
            ids=[c["id"] for c in chunks],
            documents=texts,
            embeddings=self.embeddings,
            metadatas=[
                {"doc_id": c["doc_id"], "title": c["title"], "source": c["source"]}
                for c in chunks
            ],
        )

    def search(self, query: str, k: int = 10) -> list[dict]:
        """
        Busca densa: gera embedding da query e busca no ChromaDB.
        Retorna lista de resultados com score de similaridade.
        """
        # Gerar embedding da query
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=[query])
        query_embedding = response.data[0].embedding

        # Buscar no ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["documents", "distances", "metadatas"],
        )

        formatted = []
        if results["ids"] and results["ids"][0]:
            for i in range(len(results["ids"][0])):
                chunk_id = results["ids"][0][i]
                distance = results["distances"][0][i]
                similarity = 1.0 - distance  # cosine distance → similarity

                formatted.append({
                    "id": results["metadatas"][0][i].get("doc_id", chunk_id),
                    "chunk_id": chunk_id,
                    "title": results["metadatas"][0][i].get("title", ""),
                    "text": results["documents"][0][i],
                    "score": similarity,
                    "rank": i + 1,
                })

        return formatted


class SparseRetriever:
    """
    Retriever esparso usando BM25 (Okapi).
    Busca lexical baseada em frequência de termos.
    """

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks

        # Tokenizar todos os chunks para o corpus BM25
        console.print("[dim]  Construindo índice BM25...[/]")
        self.tokenized_corpus = [tokenize_for_bm25(c["text"]) for c in chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def search(self, query: str, k: int = 10) -> list[dict]:
        """
        Busca esparsa: tokeniza query e calcula scores BM25.
        Retorna lista de resultados ordenados por score BM25.
        """
        tokenized_query = tokenize_for_bm25(query)
        scores = self.bm25.get_scores(tokenized_query)

        # Pegar top-k índices
        top_indices = np.argsort(scores)[::-1][:k]

        results = []
        for rank, idx in enumerate(top_indices):
            chunk = self.chunks[idx]
            results.append({
                "id": chunk["doc_id"],
                "chunk_id": chunk["id"],
                "title": chunk["title"],
                "text": chunk["text"],
                "score": float(scores[idx]),
                "rank": rank + 1,
            })

        return results


def reciprocal_rank_fusion(
    dense_results: list[dict],
    sparse_results: list[dict],
    k: int = 60,
    top_n: int = 10,
) -> list[dict]:
    """
    Reciprocal Rank Fusion (RRF) para combinar dois rankings.

    RRF_score(d) = sum(1 / (k + rank_i)) para cada lista onde d aparece.

    Parâmetros:
      - dense_results: resultados da busca densa (semântica)
      - sparse_results: resultados da busca esparsa (BM25)
      - k: constante de suavização (padrão 60, valor clássico do paper)
      - top_n: número de resultados finais a retornar
    """
    rrf_scores = defaultdict(float)
    chunk_data = {}  # Armazena dados do chunk para construir resultado final

    # Contribuição do ranking denso
    for result in dense_results:
        chunk_id = result["chunk_id"]
        rank = result["rank"]
        rrf_scores[chunk_id] += 1.0 / (k + rank)
        chunk_data[chunk_id] = {
            "id": result["id"],
            "chunk_id": chunk_id,
            "title": result["title"],
            "text": result["text"],
            "dense_rank": rank,
            "dense_score": result["score"],
        }

    # Contribuição do ranking esparso
    for result in sparse_results:
        chunk_id = result["chunk_id"]
        rank = result["rank"]
        rrf_scores[chunk_id] += 1.0 / (k + rank)
        if chunk_id not in chunk_data:
            chunk_data[chunk_id] = {
                "id": result["id"],
                "chunk_id": chunk_id,
                "title": result["title"],
                "text": result["text"],
            }
        chunk_data[chunk_id]["sparse_rank"] = rank
        chunk_data[chunk_id]["sparse_score"] = result["score"]

    # Ordenar por RRF score decrescente
    sorted_chunks = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

    # Construir resultado final
    results = []
    for rank, (chunk_id, rrf_score) in enumerate(sorted_chunks[:top_n], 1):
        data = chunk_data[chunk_id]
        results.append({
            "id": data["id"],
            "chunk_id": chunk_id,
            "title": data["title"],
            "text": data["text"],
            "score": rrf_score,
            "rank": rank,
            "dense_rank": data.get("dense_rank", "-"),
            "sparse_rank": data.get("sparse_rank", "-"),
            "dense_score": data.get("dense_score", 0),
            "sparse_score": data.get("sparse_score", 0),
        })

    return results


def compare_searches(
    query: str,
    dense_retriever: DenseRetriever,
    sparse_retriever: SparseRetriever,
    k: int = 10,
    top_n: int = 5,
) -> dict:
    """
    Executa as 3 estratégias de busca para uma query e retorna resultados comparativos.
    """
    # Busca densa
    dense_results = dense_retriever.search(query, k=k)

    # Busca esparsa
    sparse_results = sparse_retriever.search(query, k=k)

    # Busca híbrida (RRF)
    hybrid_results = reciprocal_rank_fusion(dense_results, sparse_results, k=RRF_K, top_n=top_n)

    return {
        "query": query,
        "dense": dense_results[:top_n],
        "sparse": sparse_results[:top_n],
        "hybrid": hybrid_results,
    }


def display_comparison(comparison: dict):
    """
    Exibe comparação lado a lado dos resultados das 3 estratégias.
    """
    query = comparison["query"]

    console.print(f"\n{'=' * 100}")
    console.print(f"[bold magenta]Query:[/] {query}")
    console.print(f"{'=' * 100}")

    # Mostrar resultados de cada estratégia
    for strategy_name, results in [
        ("Dense (Semântica)", comparison["dense"]),
        ("Sparse (BM25)", comparison["sparse"]),
        ("Hybrid (RRF)", comparison["hybrid"]),
    ]:
        print_results(
            query=strategy_name,
            results=results[:3],
            title=f"Top-3 — {strategy_name}",
        )

    # Tabela de comparação de rankings
    console.print()
    rows = []
    # Coletar todos os chunk_ids únicos do top-5 de cada estratégia
    all_chunk_ids = set()
    for r in comparison["dense"][:5]:
        all_chunk_ids.add(r["chunk_id"])
    for r in comparison["sparse"][:5]:
        all_chunk_ids.add(r["chunk_id"])
    for r in comparison["hybrid"][:5]:
        all_chunk_ids.add(r["chunk_id"])

    # Mapear chunk_id → rank em cada estratégia
    dense_ranks = {r["chunk_id"]: r["rank"] for r in comparison["dense"]}
    sparse_ranks = {r["chunk_id"]: r["rank"] for r in comparison["sparse"]}
    hybrid_ranks = {r["chunk_id"]: r["rank"] for r in comparison["hybrid"]}

    # Construir tabela
    for chunk_id in sorted(all_chunk_ids):
        # Buscar doc_id a partir de qualquer resultado
        doc_id = chunk_id.rsplit("_chunk", 1)[0] if "_chunk" in chunk_id else chunk_id
        rows.append({
            "Chunk": chunk_id,
            "Doc": doc_id,
            "Rank Dense": str(dense_ranks.get(chunk_id, "-")),
            "Rank BM25": str(sparse_ranks.get(chunk_id, "-")),
            "Rank Hybrid": str(hybrid_ranks.get(chunk_id, "-")),
        })

    # Ordenar por rank híbrido
    rows.sort(key=lambda x: int(x["Rank Hybrid"]) if x["Rank Hybrid"] != "-" else 999)

    print_comparison_table(
        rows=rows,
        columns=["Chunk", "Doc", "Rank Dense", "Rank BM25", "Rank Hybrid"],
        title="Comparação de Rankings",
    )


def main():
    print_header(
        "Busca Híbrida: Dense + Sparse com RRF",
        "Combinando embeddings semânticos (OpenAI) com BM25 via Reciprocal Rank Fusion",
    )

    # ── Step 1: Preparar chunks ──────────────────────────────────────────────
    print_step(1, "Preparar documentos e chunks")

    chunks = chunk_documents(ALL_DOCUMENTS)
    console.print(f"Total de documentos: {len(ALL_DOCUMENTS)}")
    console.print(f"Total de chunks: {len(chunks)}")

    # ── Step 2: Construir retrievers ─────────────────────────────────────────
    print_step(2, "Construir retrievers (Dense + Sparse)")

    temp_dir = tempfile.mkdtemp(prefix="chroma_hybrid_")

    console.print("\n[bold]Dense Retriever (OpenAI + ChromaDB):[/]")
    dense_retriever = DenseRetriever(chunks, persist_dir=temp_dir)

    console.print("\n[bold]Sparse Retriever (BM25):[/]")
    sparse_retriever = SparseRetriever(chunks)

    console.print("\n[green]Ambos os retrievers prontos![/]")

    # ── Step 3: Queries com termos técnicos (BM25 brilha) ────────────────────
    print_step(3, "Queries com termos técnicos exatos (vantagem BM25)")

    console.print(
        "[dim]Queries com comandos e termos técnicos específicos tendem a\n"
        "ter melhor match com BM25 (busca lexical exata).[/]\n"
    )

    keyword_comparisons = []
    for query in KEYWORD_QUERIES:
        comparison = compare_searches(query, dense_retriever, sparse_retriever, k=10, top_n=5)
        keyword_comparisons.append(comparison)
        display_comparison(comparison)

    # ── Step 4: Queries semânticas (busca densa brilha) ──────────────────────
    print_step(4, "Queries semânticas / parafraseadas (vantagem Dense)")

    console.print(
        "[dim]Queries que descrevem o conceito sem usar os termos exatos tendem a\n"
        "ter melhor match com embeddings (busca semântica).[/]\n"
    )

    semantic_comparisons = []
    for query in SEMANTIC_QUERIES:
        comparison = compare_searches(query, dense_retriever, sparse_retriever, k=10, top_n=5)
        semantic_comparisons.append(comparison)
        display_comparison(comparison)

    # ── Step 5: Queries mistas (híbrido brilha) ──────────────────────────────
    print_step(5, "Queries mistas - termos técnicos + semântica (vantagem Hybrid)")

    console.print(
        "[dim]Queries que combinam termos técnicos com descrições semânticas\n"
        "se beneficiam da fusão dos dois rankings via RRF.[/]\n"
    )

    hybrid_comparisons = []
    for query in HYBRID_QUERIES:
        comparison = compare_searches(query, dense_retriever, sparse_retriever, k=10, top_n=5)
        hybrid_comparisons.append(comparison)
        display_comparison(comparison)

    # ── Step 6: Análise comparativa global ───────────────────────────────────
    print_step(6, "Análise comparativa global")

    # Calcular diversidade: quantos docs únicos cada estratégia encontra no top-3
    all_comparisons = keyword_comparisons + semantic_comparisons + hybrid_comparisons

    def unique_docs_in_top_k(comparisons: list[dict], strategy: str, k: int = 3) -> set:
        """Conta docs únicos encontrados no top-k de todas as queries."""
        docs = set()
        for comp in comparisons:
            for r in comp[strategy][:k]:
                docs.add(r["id"])
        return docs

    summary_rows = []
    for category_name, comparisons in [
        ("Keyword (técnicas)", keyword_comparisons),
        ("Semânticas", semantic_comparisons),
        ("Mistas", hybrid_comparisons),
        ("TODAS", all_comparisons),
    ]:
        dense_docs = unique_docs_in_top_k(comparisons, "dense")
        sparse_docs = unique_docs_in_top_k(comparisons, "sparse")
        hybrid_docs = unique_docs_in_top_k(comparisons, "hybrid")

        summary_rows.append({
            "Categoria": category_name,
            "Queries": str(len(comparisons)),
            "Docs únicos (Dense)": str(len(dense_docs)),
            "Docs únicos (BM25)": str(len(sparse_docs)),
            "Docs únicos (Hybrid)": str(len(hybrid_docs)),
        })

    print_comparison_table(
        rows=summary_rows,
        columns=["Categoria", "Queries", "Docs únicos (Dense)", "Docs únicos (BM25)", "Docs únicos (Hybrid)"],
        title="Diversidade de Resultados (docs únicos no top-3)",
    )

    # ── Step 7: Explicação do RRF ────────────────────────────────────────────
    print_step(7, "Como funciona o Reciprocal Rank Fusion (RRF)")

    console.print(
        "[bold]Fórmula:[/] RRF_score(d) = Σ 1/(k + rank_i)\n\n"
        f"[bold]k = {RRF_K}[/] (constante de suavização)\n\n"
        "[bold]Exemplo:[/]\n"
        f"  Doc aparece como rank 1 no Dense e rank 3 no BM25:\n"
        f"  RRF = 1/({RRF_K}+1) + 1/({RRF_K}+3) = {1/(RRF_K+1):.6f} + {1/(RRF_K+3):.6f} = {1/(RRF_K+1) + 1/(RRF_K+3):.6f}\n\n"
        f"  Doc aparece como rank 5 no Dense e rank 1 no BM25:\n"
        f"  RRF = 1/({RRF_K}+5) + 1/({RRF_K}+1) = {1/(RRF_K+5):.6f} + {1/(RRF_K+1):.6f} = {1/(RRF_K+5) + 1/(RRF_K+1):.6f}\n\n"
        f"  Doc aparece só no Dense como rank 1 (ausente no BM25):\n"
        f"  RRF = 1/({RRF_K}+1) = {1/(RRF_K+1):.6f}\n\n"
        "[bold]Vantagens do RRF:[/]\n"
        "  • Não depende da escala dos scores originais (usa apenas posições)\n"
        "  • Robusto: um doc bem ranqueado em ambas as listas sobe naturalmente\n"
        "  • Simples de implementar e tunar (só o parâmetro k)\n"
        "  • Extensível: pode combinar 3+ listas facilmente\n"
    )

    # ── Step 8: Conclusões ───────────────────────────────────────────────────
    print_step(8, "Conclusões")

    console.print(
        "[bold blue]Quando usar cada abordagem:[/]\n\n"
        "  [bold]Dense (semântica):[/]\n"
        "    • Queries em linguagem natural / conversacionais\n"
        "    • Quando o usuário descreve o conceito sem usar termos exatos\n"
        "    • Busca cross-lingual ou com sinônimos\n\n"
        "  [bold]Sparse (BM25):[/]\n"
        "    • Queries com termos técnicos, códigos, comandos\n"
        "    • Busca por strings exatas (nomes de funções, IDs, etc.)\n"
        "    • Quando a cobertura lexical é importante\n\n"
        "  [bold]Hybrid (RRF):[/]\n"
        "    • Cenário geral de produção (melhor robustez)\n"
        "    • Queries mistas (termos técnicos + descrição semântica)\n"
        "    • Quando não se sabe de antemão o tipo de query do usuário\n"
        "    • Custo: 2x o tempo de busca (executa ambas as estratégias)\n"
    )

    # Limpar diretório temporário
    try:
        shutil.rmtree(temp_dir)
        console.print("[dim]Diretório temporário removido.[/]")
    except Exception:
        console.print(f"[dim]Diretório temporário em: {temp_dir}[/]")


if __name__ == "__main__":
    main()

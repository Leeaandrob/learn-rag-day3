"""
02 - Enriquecimento de Metadata em Chunks

Demonstra como enriquecer chunks com metadata estruturada:
1. Informações do documento fonte (título, source, categoria)
2. Posição do chunk (índice, is_first, is_last)
3. Análise de conteúdo (has_code, has_headers, estimated_tokens)
4. Entidades extraídas (tecnologias mencionadas, endpoints)

Armazena no ChromaDB e demonstra retrieval filtrado por metadata.

Executar: python -m 02_chunking.metadata_enrichment
"""

import os
import sys
import re
import json
import time

import chromadb
import tiktoken
from dotenv import load_dotenv
from openai import OpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.sample_docs import ALL_DOCUMENTS, get_all_with_metadata
from utils.display import (
    console,
    print_header,
    print_step,
    print_chunks,
    print_comparison_table,
    print_side_by_side,
    print_results,
    print_metrics,
)

load_dotenv()

client = OpenAI()
encoder = tiktoken.encoding_for_model("gpt-4o")


# ── Constantes para extração de entidades ──────────────────────────────────

# Tecnologias e ferramentas conhecidas para detecção
KNOWN_TECHNOLOGIES = [
    "python", "fastapi", "go", "golang", "javascript", "typescript",
    "postgresql", "postgres", "mongodb", "redis", "elasticsearch",
    "docker", "kubernetes", "kubectl", "argocd", "grafana", "kibana",
    "jaeger", "rabbitmq", "kong", "minio", "pgbouncer",
    "oauth", "jwt", "git", "github", "slack", "jira", "aws",
    "nginx", "harbor", "helm", "terraform",
]

# Padrão para detectar endpoints de API
ENDPOINT_PATTERN = re.compile(
    r'(?:GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)\s+(/[a-zA-Z0-9_/{}\-]+)',
    re.IGNORECASE,
)

# Padrão alternativo para URLs em paths
PATH_PATTERN = re.compile(
    r'`(/[a-zA-Z0-9_/{}\-]+)`',
)


# ── Funções de chunking ───────────────────────────────────────────────────

def create_chunks(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """
    Usa RecursiveCharacterTextSplitter para gerar chunks de qualidade.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", " ", ""],
        length_function=len,
    )
    return splitter.split_text(text)


# ── Funções de extração de metadata ────────────────────────────────────────

def extract_technologies(text: str) -> list[str]:
    """
    Detecta tecnologias e ferramentas mencionadas no chunk.
    Busca por nomes conhecidos no texto (case-insensitive).
    """
    text_lower = text.lower()
    found = []
    for tech in KNOWN_TECHNOLOGIES:
        # Busca a tecnologia como palavra inteira (evita falsos positivos)
        pattern = r'\b' + re.escape(tech) + r'\b'
        if re.search(pattern, text_lower):
            found.append(tech)
    return sorted(set(found))


def extract_endpoints(text: str) -> list[str]:
    """
    Detecta endpoints de API mencionados no chunk.
    Busca padrões como 'GET /users/{id}' ou `/auth/token`.
    """
    endpoints = set()

    # Busca endpoints com método HTTP explícito
    for match in ENDPOINT_PATTERN.finditer(text):
        endpoints.add(match.group(1))

    # Busca paths em backticks
    for match in PATH_PATTERN.finditer(text):
        path = match.group(1)
        # Filtra apenas paths que parecem endpoints (não caminhos de arquivo)
        if not path.endswith(('.yaml', '.yml', '.json', '.py', '.go', '.js')):
            endpoints.add(path)

    return sorted(endpoints)


def estimate_tokens(text: str) -> int:
    """Estima o número de tokens usando tiktoken."""
    return len(encoder.encode(text))


def has_code_blocks(text: str) -> bool:
    """Verifica se o chunk contém blocos de código (``` ou indentação de 4+ espaços)."""
    if "```" in text:
        return True
    # Verifica linhas com indentação de código (4 espaços ou tab no início)
    for line in text.split("\n"):
        if line.startswith("    ") and line.strip() and not line.strip().startswith("-"):
            return True
    return False


def has_markdown_headers(text: str) -> bool:
    """Verifica se o chunk contém headers Markdown (# ## ###)."""
    return bool(re.search(r'^#{1,6}\s', text, re.MULTILINE))


def enrich_chunk(
    chunk_text: str,
    chunk_index: int,
    total_chunks: int,
    doc_metadata: dict,
) -> dict:
    """
    Enriquece um chunk com metadata estruturada completa.

    Retorna dicionário com:
    - text: conteúdo original do chunk
    - metadata: dicionário com todas as metadata extraídas
    """
    technologies = extract_technologies(chunk_text)
    endpoints = extract_endpoints(chunk_text)
    tokens = estimate_tokens(chunk_text)

    metadata = {
        # Informações do documento fonte
        "doc_id": doc_metadata["id"],
        "doc_title": doc_metadata["title"],
        "doc_source": doc_metadata["source"],
        "doc_category": doc_metadata["category"],
        "doc_updated_at": doc_metadata["updated_at"],

        # Posição do chunk no documento
        "chunk_index": chunk_index,
        "total_chunks": total_chunks,
        "is_first": chunk_index == 0,
        "is_last": chunk_index == total_chunks - 1,

        # Análise de conteúdo
        "has_code": has_code_blocks(chunk_text),
        "has_headers": has_markdown_headers(chunk_text),
        "char_count": len(chunk_text),
        "estimated_tokens": tokens,

        # Entidades extraídas
        "technologies": json.dumps(technologies),  # ChromaDB aceita strings
        "endpoints": json.dumps(endpoints),
        "tech_count": len(technologies),
        "endpoint_count": len(endpoints),
    }

    return {
        "text": chunk_text,
        "metadata": metadata,
    }


# ── Funções de indexação e retrieval ───────────────────────────────────────

def embed_texts(texts: list[str], model: str = "text-embedding-3-small") -> list[list[float]]:
    """Gera embeddings via OpenAI API."""
    response = client.embeddings.create(input=texts, model=model)
    return [item.embedding for item in response.data]


def build_enriched_index(documents: list[dict]) -> tuple[chromadb.Collection, list[dict]]:
    """
    Pipeline completo: doc → chunk → enrich → embed → store no ChromaDB.
    Retorna a collection e a lista de chunks enriquecidos.
    """
    chroma_client = chromadb.Client()  # in-memory
    collection = chroma_client.create_collection(
        name="enriched_chunks",
        metadata={"hnsw:space": "cosine"},
    )

    all_enriched = []
    all_texts = []
    all_ids = []
    all_metadatas = []

    for doc in documents:
        # Gera chunks com RecursiveCharacterTextSplitter
        chunks = create_chunks(doc["content"])

        for i, chunk_text in enumerate(chunks):
            # Enriquece com metadata
            enriched = enrich_chunk(chunk_text, i, len(chunks), doc)
            all_enriched.append(enriched)

            chunk_id = f"{doc['id']}_chunk_{i}"
            all_texts.append(enriched["text"])
            all_ids.append(chunk_id)
            all_metadatas.append(enriched["metadata"])

    # Gera embeddings em batch
    console.print(f"  Gerando embeddings para {len(all_texts)} chunks enriquecidos...")
    embeddings = embed_texts(all_texts)

    # Armazena no ChromaDB
    collection.add(
        documents=all_texts,
        embeddings=embeddings,
        ids=all_ids,
        metadatas=all_metadatas,
    )

    return collection, all_enriched


def retrieve_with_filters(
    collection: chromadb.Collection,
    query: str,
    where: dict = None,
    k: int = 5,
) -> list[dict]:
    """
    Busca chunks no ChromaDB com filtros opcionais de metadata.
    """
    query_embedding = embed_texts([query])[0]

    query_params = {
        "query_embeddings": [query_embedding],
        "n_results": k,
    }
    if where:
        query_params["where"] = where

    results = collection.query(**query_params)

    retrieved = []
    for i in range(len(results["documents"][0])):
        retrieved.append({
            "text": results["documents"][0][i],
            "id": results["ids"][0][i],
            "score": 1 - results["distances"][0][i],
            "metadata": results["metadatas"][0][i],
        })

    return retrieved


# ── Formatação de chunks enriquecidos ──────────────────────────────────────

def format_plain_chunk(chunk_text: str) -> str:
    """Formata um chunk sem metadata (versão 'antes')."""
    return chunk_text[:400]


def format_enriched_chunk(enriched: dict) -> str:
    """Formata um chunk enriquecido com metadata (versão 'depois')."""
    meta = enriched["metadata"]
    techs = json.loads(meta["technologies"]) if meta["technologies"] != "[]" else []
    eps = json.loads(meta["endpoints"]) if meta["endpoints"] != "[]" else []

    lines = [
        f"[doc] {meta['doc_title']} ({meta['doc_source']})",
        f"[cat] {meta['doc_category']}",
        f"[pos] chunk {meta['chunk_index']+1}/{meta['total_chunks']}"
        f" {'(primeiro)' if meta['is_first'] else '(ultimo)' if meta['is_last'] else ''}",
        f"[tokens] ~{meta['estimated_tokens']}",
        f"[code] {'sim' if meta['has_code'] else 'nao'}"
        f" | [headers] {'sim' if meta['has_headers'] else 'nao'}",
    ]

    if techs:
        lines.append(f"[techs] {', '.join(techs)}")
    if eps:
        lines.append(f"[endpoints] {', '.join(eps)}")

    lines.append("---")
    lines.append(enriched["text"][:200] + "...")

    return "\n".join(lines)


# ── Demo principal ─────────────────────────────────────────────────────────

def main():
    print_header(
        "02 - Enriquecimento de Metadata",
        "Chunks enriquecidos com metadata estruturada + retrieval filtrado no ChromaDB",
    )

    documents = get_all_with_metadata()

    # ── Step 1: Mostrar o problema — chunks sem metadata ───────────────────

    print_step(1, "Problema: chunks sem metadata")

    sample_doc = documents[0]  # API Auth
    plain_chunks = create_chunks(sample_doc["content"])

    console.print(f"  Documento: [bold]{sample_doc['title']}[/]")
    console.print(f"  Chunks gerados: {len(plain_chunks)}")
    console.print()

    console.print("[red]Problema:[/] Chunks não carregam contexto sobre de onde vieram.\n")
    print_chunks(plain_chunks[:2], title="Chunks sem metadata")

    # ── Step 2: Processo de enriquecimento ─────────────────────────────────

    print_step(2, "Enriquecimento de metadata")

    console.print("  Extraindo metadata para cada chunk...\n")

    # Mostra o enriquecimento de 3 chunks do mesmo documento
    enriched_samples = []
    for i, chunk_text in enumerate(plain_chunks):
        enriched = enrich_chunk(chunk_text, i, len(plain_chunks), sample_doc)
        enriched_samples.append(enriched)

        # Mostra detalhes dos primeiros 3
        if i < 3:
            meta = enriched["metadata"]
            techs = json.loads(meta["technologies"])
            eps = json.loads(meta["endpoints"])

            console.print(f"  [bold]Chunk {i}:[/]")
            console.print(f"    Documento: {meta['doc_title']}")
            console.print(f"    Posição: {meta['chunk_index']+1}/{meta['total_chunks']}"
                          f" | first={meta['is_first']} | last={meta['is_last']}")
            console.print(f"    Tokens estimados: {meta['estimated_tokens']}")
            console.print(f"    Tem código: {meta['has_code']} | Tem headers: {meta['has_headers']}")
            console.print(f"    Tecnologias: {techs if techs else '(nenhuma)'}")
            console.print(f"    Endpoints: {eps if eps else '(nenhum)'}")
            console.print()

    # ── Step 3: Antes vs Depois ────────────────────────────────────────────

    print_step(3, "Antes vs Depois — chunk plain vs enriquecido")

    for i in range(min(2, len(enriched_samples))):
        plain_view = format_plain_chunk(plain_chunks[i])
        enriched_view = format_enriched_chunk(enriched_samples[i])

        print_side_by_side(
            plain_view,
            enriched_view,
            left_title=f"Chunk {i} (plain)",
            right_title=f"Chunk {i} (enriquecido)",
        )

    # ── Step 4: Indexar todos os documentos com metadata ───────────────────

    print_step(4, "Indexando TODOS os documentos com metadata enriquecida no ChromaDB")

    start_time = time.time()
    collection, all_enriched = build_enriched_index(documents)
    index_time = time.time() - start_time

    console.print(f"  [green]Indexados {collection.count()} chunks em {index_time:.2f}s[/]\n")

    # Mostra distribuição de metadata
    categories = {}
    sources = {}
    code_count = 0
    total_tokens = 0

    for e in all_enriched:
        meta = e["metadata"]
        cat = meta["doc_category"]
        src = meta["doc_source"]
        categories[cat] = categories.get(cat, 0) + 1
        sources[src] = sources.get(src, 0) + 1
        if meta["has_code"]:
            code_count += 1
        total_tokens += meta["estimated_tokens"]

    console.print("  [bold]Distribuição por categoria:[/]")
    for cat, count in sorted(categories.items()):
        console.print(f"    {cat}: {count} chunks")

    console.print(f"\n  [bold]Distribuição por source:[/]")
    for src, count in sorted(sources.items()):
        console.print(f"    {src}: {count} chunks")

    console.print(f"\n  Chunks com código: {code_count}/{len(all_enriched)}")
    console.print(f"  Total estimado de tokens: {total_tokens}")

    # ── Step 5: Retrieval filtrado por metadata ────────────────────────────

    print_step(5, "Retrieval filtrado por metadata")

    # Query 1: busca geral (sem filtro)
    query = "Como resolver problemas de conexão com o banco de dados?"

    console.print(f"[bold]Query:[/] {query}\n")
    console.print("[bold cyan]5a. Sem filtro (busca em tudo):[/]")
    results_no_filter = retrieve_with_filters(collection, query, k=5)
    print_results(query, results_no_filter, title="Sem filtro")

    # Mostra de onde vieram os resultados
    console.print("  [dim]Sources dos resultados:[/]")
    for r in results_no_filter:
        console.print(f"    - {r['metadata']['doc_title']} ({r['metadata']['doc_source']}, "
                      f"cat={r['metadata']['doc_category']})")

    # Query 2: filtro por source = runbook (só troubleshooting)
    console.print("\n[bold cyan]5b. Filtro: source = 'runbook' (só troubleshooting):[/]")
    results_runbook = retrieve_with_filters(
        collection, query,
        where={"doc_source": "runbook"},
        k=5,
    )
    print_results(query, results_runbook, title="Filtro: source=runbook")

    # Query 3: filtro por chunks que contêm código
    console.print("\n[bold cyan]5c. Filtro: has_code = true (só chunks com código):[/]")
    results_code = retrieve_with_filters(
        collection, query,
        where={"has_code": True},
        k=5,
    )
    print_results(query, results_code, title="Filtro: has_code=true")

    # Query 4: filtro combinado — categoria + posição
    query2 = "Como funciona a autenticação OAuth?"
    console.print(f"\n[bold cyan]5d. Filtro combinado: category='authentication':[/]")
    results_auth = retrieve_with_filters(
        collection, query2,
        where={"doc_category": "authentication"},
        k=5,
    )
    print_results(query2, results_auth, title="Filtro: category=authentication")

    # ── Step 6: Comparação de relevância com e sem filtro ──────────────────

    print_step(6, "Impacto do filtro na relevância")

    # Compara scores com e sem filtro
    comparison_rows = []

    # Pega os top-3 resultados com e sem filtro para a query de banco
    for i in range(min(3, len(results_no_filter))):
        r = results_no_filter[i]
        comparison_rows.append({
            "Filtro": "Nenhum",
            "Rank": str(i + 1),
            "Score": f"{r['score']:.4f}",
            "Source": r["metadata"]["doc_source"],
            "Categoria": r["metadata"]["doc_category"],
            "Trecho": r["text"][:60].replace("\n", " ") + "...",
        })

    for i in range(min(3, len(results_runbook))):
        r = results_runbook[i]
        comparison_rows.append({
            "Filtro": "source=runbook",
            "Rank": str(i + 1),
            "Score": f"{r['score']:.4f}",
            "Source": r["metadata"]["doc_source"],
            "Categoria": r["metadata"]["doc_category"],
            "Trecho": r["text"][:60].replace("\n", " ") + "...",
        })

    print_comparison_table(
        comparison_rows,
        ["Filtro", "Rank", "Score", "Source", "Categoria", "Trecho"],
        title="Relevância: sem filtro vs com filtro",
    )

    # ── Step 7: Métricas finais ────────────────────────────────────────────

    print_step(7, "Métricas do pipeline")

    print_metrics({
        "Documentos processados": len(documents),
        "Total de chunks": collection.count(),
        "Chunks com código": code_count,
        "Total tokens estimados": total_tokens,
        "Categorias": ", ".join(sorted(categories.keys())),
        "Sources": ", ".join(sorted(sources.keys())),
        "Tempo de indexação": f"{index_time:.2f}s",
        "Modelo de embedding": "text-embedding-3-small",
    })

    # ── Conclusão ──────────────────────────────────────────────────────────

    console.print("\n[bold cyan]━━━ Conclusoes ━━━[/]\n")
    console.print("  1. [bold]Metadata estruturada[/] transforma chunks opacos em unidades ricas de informacao.")
    console.print("  2. [bold]Filtros por metadata[/] no ChromaDB permitem retrieval mais preciso:")
    console.print("     - Filtrar por source/categoria reduz ruido e melhora relevancia")
    console.print("     - Filtrar por has_code retorna so chunks com exemplos praticos")
    console.print("  3. [bold]Entidades extraidas[/] (tecnologias, endpoints) habilitam buscas facetadas.")
    console.print("  4. [bold]Posicao do chunk[/] (first/last) ajuda a LLM a entender contexto de navegacao.")
    console.print("  5. [bold]Contagem de tokens[/] permite otimizar o context window da LLM.\n")


if __name__ == "__main__":
    main()

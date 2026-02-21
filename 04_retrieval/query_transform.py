"""
04 - Transformação de Queries

Técnicas para melhorar a query antes do retrieval:
1. Rephrase: reescrever para ser mais específica
2. Expand: gerar variações que cobrem diferentes aspectos
3. Decompose: quebrar query complexa em sub-queries
4. HyDE: gerar documento hipotético e usar como query

Executar: python -m 04_retrieval.query_transform
"""

import os
import sys
import json

import chromadb
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI

# Adiciona o diretório raiz ao path para imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.sample_docs import ALL_DOCUMENTS
from utils.display import (
    console,
    print_header,
    print_step,
    print_results,
    print_comparison_table,
    print_side_by_side,
)

load_dotenv()

client = OpenAI()

# ── Constantes ────────────────────────────────────────────────────────────────

EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4o"
COLLECTION_NAME = "query_transform"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


# ── Funções auxiliares ────────────────────────────────────────────────────────


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Gera embeddings via OpenAI API."""
    response = client.embeddings.create(input=texts, model=EMBEDDING_MODEL)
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


def retrieve(collection: chromadb.Collection, query: str, k: int = 5) -> list[dict]:
    """Busca os k chunks mais similares à query."""
    query_embedding = embed_texts([query])[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
    )

    retrieved = []
    for i in range(len(results["documents"][0])):
        similarity = 1 - results["distances"][0][i]
        retrieved.append({
            "text": results["documents"][0][i],
            "id": results["ids"][0][i],
            "score": similarity,
            "title": results["metadatas"][0][i].get("title", ""),
            "metadata": results["metadatas"][0][i],
        })

    return retrieved


def retrieve_multi_query(
    collection: chromadb.Collection,
    queries: list[str],
    k_per_query: int = 3,
) -> list[dict]:
    """
    Executa retrieval para múltiplas queries e faz merge dos resultados.
    Remove duplicatas mantendo o maior score de cada chunk.
    Usado para Expand e Decompose.
    """
    seen = {}  # id -> resultado com maior score

    for query in queries:
        results = retrieve(collection, query, k=k_per_query)
        for r in results:
            chunk_id = r["id"]
            if chunk_id not in seen or r["score"] > seen[chunk_id]["score"]:
                seen[chunk_id] = r

    # Ordena por score decrescente
    merged = sorted(seen.values(), key=lambda x: x["score"], reverse=True)
    return merged


def llm_call(system_prompt: str, user_prompt: str) -> str:
    """Chamada ao LLM com system e user prompt."""
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.7,
    )
    return response.choices[0].message.content


# ── Técnica 1: Rephrase ──────────────────────────────────────────────────────


def rephrase_query(query: str) -> str:
    """
    Reescreve a query para ser mais específica e otimizada para busca semântica.
    Transforma linguagem coloquial em termos técnicos precisos.
    """
    system_prompt = """Você é um especialista em otimização de buscas em bases de conhecimento técnicas.
Sua tarefa é reescrever a query do usuário para que seja mais específica, técnica e otimizada
para recuperação semântica em uma base de documentação interna.

Regras:
- Mantenha o mesmo significado/intenção
- Use termos técnicos precisos
- Expanda abreviações e jargões
- Inclua sinônimos relevantes
- Retorne APENAS a query reescrita, sem explicações"""

    return llm_call(system_prompt, f"Query original: {query}")


# ── Técnica 2: Expand ────────────────────────────────────────────────────────


def expand_query(query: str) -> list[str]:
    """
    Gera 3 variações da query cobrindo diferentes aspectos/ângulos do mesmo tema.
    Cada variação foca em um aspecto diferente para aumentar recall.
    """
    system_prompt = """Você é um especialista em information retrieval.
Sua tarefa é gerar 3 variações de uma query de busca, onde cada variação
aborda um aspecto diferente da mesma pergunta para maximizar o recall.

Regras:
- Cada variação deve focar em um ângulo diferente
- Mantenha a intenção original
- Use termos técnicos variados
- Retorne APENAS as 3 queries, uma por linha, numeradas (1. 2. 3.)
- Sem explicações adicionais"""

    result = llm_call(system_prompt, f"Query original: {query}")

    # Parseia as 3 queries da resposta
    queries = []
    for line in result.strip().split("\n"):
        line = line.strip()
        if line and line[0].isdigit():
            # Remove numeração (1. 2. 3.) do início
            cleaned = line.lstrip("0123456789").lstrip(".").lstrip(")").strip()
            if cleaned:
                queries.append(cleaned)

    # Fallback: se o parsing falhar, usa a resposta inteira como uma query
    if not queries:
        queries = [result.strip()]

    return queries[:3]


# ── Técnica 3: Decompose ─────────────────────────────────────────────────────


def decompose_query(query: str) -> list[str]:
    """
    Decompõe uma query complexa em sub-queries mais simples e focadas.
    Útil para perguntas que envolvem múltiplos tópicos ou passos.
    """
    system_prompt = """Você é um especialista em decomposição de perguntas complexas.
Sua tarefa é quebrar uma pergunta complexa em sub-perguntas mais simples e específicas,
cada uma buscando um pedaço de informação necessário para responder a pergunta original.

Regras:
- Gere entre 2 e 4 sub-perguntas
- Cada sub-pergunta deve ser auto-contida e buscável
- Juntas, as sub-perguntas devem cobrir toda a informação necessária
- Retorne APENAS as sub-perguntas, uma por linha, numeradas
- Sem explicações adicionais"""

    result = llm_call(system_prompt, f"Pergunta complexa: {query}")

    # Parseia as sub-queries
    sub_queries = []
    for line in result.strip().split("\n"):
        line = line.strip()
        if line and line[0].isdigit():
            cleaned = line.lstrip("0123456789").lstrip(".").lstrip(")").strip()
            if cleaned:
                sub_queries.append(cleaned)

    if not sub_queries:
        sub_queries = [result.strip()]

    return sub_queries


# ── Técnica 4: HyDE (Hypothetical Document Embedding) ────────────────────────


def hyde_transform(query: str) -> str:
    """
    Gera um documento hipotético que responderia à pergunta.
    O embedding desse documento hipotético é usado como query de busca.
    Intuição: um "documento resposta" está mais próximo dos docs reais
    no espaço de embeddings do que a pergunta original.
    """
    system_prompt = """Você é um engenheiro de software sênior escrevendo documentação técnica interna.
Dada uma pergunta, escreva um trecho de documento que responderia perfeitamente essa pergunta.
O trecho deve parecer um documento real de uma wiki interna ou runbook.

Regras:
- Escreva como se fosse documentação real (não uma resposta a uma pergunta)
- Use formatação de doc técnico (headers, listas, exemplos de código quando relevante)
- Seja específico e detalhado
- Máximo de 200 palavras
- Retorne APENAS o documento hipotético"""

    return llm_call(system_prompt, f"Pergunta: {query}")


# ── Demo ──────────────────────────────────────────────────────────────────────


def demo_technique(
    name: str,
    collection: chromadb.Collection,
    original_query: str,
    transformed_queries: list[str],
    use_multi: bool = False,
    k: int = 5,
):
    """
    Executa e exibe comparação entre query original e transformada(s).
    """
    # Resultados com query original
    original_results = retrieve(collection, original_query, k=k)

    # Resultados com query(ies) transformada(s)
    if use_multi and len(transformed_queries) > 1:
        transformed_results = retrieve_multi_query(collection, transformed_queries, k_per_query=3)
        transformed_results = transformed_results[:k]  # limita ao top-k
    else:
        # Para rephrase e HyDE, usa a primeira/única query transformada
        transformed_results = retrieve(collection, transformed_queries[0], k=k)

    # Exibe as queries transformadas
    console.print(f"[bold]Query original:[/] {original_query}")
    if len(transformed_queries) == 1:
        console.print(f"[bold green]Query transformada:[/] {transformed_queries[0]}")
    else:
        console.print(f"[bold green]Queries geradas ({len(transformed_queries)}):[/]")
        for i, q in enumerate(transformed_queries):
            console.print(f"  {i+1}. {q}")
    console.print()

    # Comparação de resultados
    print_results(original_query, original_results, title=f"{name}: Query Original (top-{k})")
    label = f"{name}: Query Transformada (top-{k})"
    print_results(
        transformed_queries[0] if len(transformed_queries) == 1 else "Multi-query merge",
        transformed_results,
        title=label,
    )

    # Análise: quais chunks são novos?
    original_ids = {r["id"] for r in original_results}
    transformed_ids = {r["id"] for r in transformed_results}
    novos = transformed_ids - original_ids
    removidos = original_ids - transformed_ids

    if novos or removidos:
        console.print(f"  [green]Chunks novos:[/] {len(novos)}")
        console.print(f"  [red]Chunks removidos:[/] {len(removidos)}")
        if novos:
            for chunk_id in list(novos)[:3]:
                console.print(f"    + {chunk_id}")
        if removidos:
            for chunk_id in list(removidos)[:3]:
                console.print(f"    - {chunk_id}")
    else:
        console.print("  [dim]Mesmos resultados (sem mudança no ranking)[/]")
    console.print()


def main():
    print_header(
        "04 - Transformação de Queries",
        "Rephrase, Expand, Decompose e HyDE para melhorar retrieval",
    )

    # Indexação
    print_step(1, "Indexando documentos no ChromaDB")
    collection = build_collection()

    # ── Query para demonstração ──────────────────────────────────────────

    query = "tá dando erro de conexão no banco, o que faço?"
    console.print(f"\n  [bold]Query original (coloquial):[/] {query}\n")

    # ── Técnica 1: Rephrase ──────────────────────────────────────────────

    print_step(2, "Rephrase (reescrita da query)")
    console.print("[dim]Pedindo ao GPT-4o para reescrever a query de forma técnica...[/]\n")

    rephrased = rephrase_query(query)
    demo_technique("Rephrase", collection, query, [rephrased], k=5)

    # ── Técnica 2: Expand ────────────────────────────────────────────────

    print_step(3, "Expand (variações da query)")
    console.print("[dim]Gerando 3 variações da query com GPT-4o...[/]\n")

    expanded = expand_query(query)
    demo_technique("Expand", collection, query, expanded, use_multi=True, k=5)

    # ── Técnica 3: Decompose ─────────────────────────────────────────────

    print_step(4, "Decompose (sub-queries)")

    # Usa uma query mais complexa para decomposição
    complex_query = "Como fazer deploy em produção e o que verificar se a latência da API aumentar depois?"
    console.print(f"  [bold]Query complexa:[/] {complex_query}\n")
    console.print("[dim]Decompondo a query complexa em sub-perguntas...[/]\n")

    sub_queries = decompose_query(complex_query)
    demo_technique("Decompose", collection, complex_query, sub_queries, use_multi=True, k=5)

    # ── Técnica 4: HyDE ─────────────────────────────────────────────────

    print_step(5, "HyDE (Hypothetical Document Embedding)")

    hyde_query = "como configurar rate limiting na API?"
    console.print(f"  [bold]Query:[/] {hyde_query}\n")
    console.print("[dim]Gerando documento hipotético com GPT-4o...[/]\n")

    hypothetical_doc = hyde_transform(hyde_query)
    console.print("[bold]Documento hipotético gerado:[/]")
    console.print(f"[dim]{hypothetical_doc[:500]}[/]\n")

    demo_technique("HyDE", collection, hyde_query, [hypothetical_doc], k=5)

    # ── Resumo ───────────────────────────────────────────────────────────

    print_step(6, "Resumo das técnicas de transformação")

    summary = [
        {
            "Técnica": "Rephrase",
            "Descrição": "Reescreve query para termos técnicos",
            "Quando usar": "Query coloquial ou vaga",
            "Custo LLM": "1 chamada",
        },
        {
            "Técnica": "Expand",
            "Descrição": "Gera variações cobrindo diferentes ângulos",
            "Quando usar": "Aumentar recall, query ampla",
            "Custo LLM": "1 chamada + N retrievals",
        },
        {
            "Técnica": "Decompose",
            "Descrição": "Quebra em sub-perguntas focadas",
            "Quando usar": "Pergunta multi-tópico complexa",
            "Custo LLM": "1 chamada + N retrievals",
        },
        {
            "Técnica": "HyDE",
            "Descrição": "Gera doc hipotético como proxy de busca",
            "Quando usar": "Query curta, docs longos e detalhados",
            "Custo LLM": "1 chamada (gera ~200 tokens)",
        },
    ]
    print_comparison_table(
        summary,
        ["Técnica", "Descrição", "Quando usar", "Custo LLM"],
        title="Técnicas de Query Transformation",
    )

    console.print("[bold green]Query Transformation concluído![/]\n")


if __name__ == "__main__":
    main()

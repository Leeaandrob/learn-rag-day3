"""
01 - Pipeline RAG Ingênuo Completo

Demonstra o fluxo básico: embed → store → retrieve → LLM
Usa OpenAI embeddings + ChromaDB + GPT-4o

Executar: python -m 01_naive_rag.naive_pipeline
"""

import os
import sys
import time

import chromadb
import tiktoken
from dotenv import load_dotenv
from openai import OpenAI

# Adiciona o diretório raiz ao path para imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.sample_docs import ALL_DOCUMENTS
from utils.display import (
    console,
    print_header,
    print_step,
    print_chunks,
    print_results,
    print_llm_response,
    print_metrics,
)

load_dotenv()

client = OpenAI()
encoder = tiktoken.encoding_for_model("gpt-4o")


# ── Funções do Pipeline ─────────────────────────────────────────────────────


def naive_chunk(text: str, chunk_size: int = 500) -> list[str]:
    """
    Chunking ingênuo: corta o texto a cada N caracteres.
    Problema: quebra no meio de frases, perde contexto.
    """
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunks.append(text[i : i + chunk_size])
    return chunks


def embed_texts(texts: list[str], model: str = "text-embedding-3-small") -> list[list[float]]:
    """Gera embeddings via OpenAI API."""
    response = client.embeddings.create(input=texts, model=model)
    return [item.embedding for item in response.data]


def build_index(documents: list[dict]) -> chromadb.Collection:
    """
    Indexa todos os documentos no ChromaDB.
    Pipeline: doc → naive_chunk → embed → store
    """
    chroma_client = chromadb.Client()  # in-memory, sem persistência
    collection = chroma_client.create_collection(
        name="naive_rag",
        metadata={"hnsw:space": "cosine"},
    )

    all_chunks = []
    all_ids = []
    all_metadatas = []

    for doc in documents:
        chunks = naive_chunk(doc["content"])
        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_ids.append(f"{doc['id']}_chunk_{i}")
            all_metadatas.append({
                "doc_id": doc["id"],
                "title": doc["title"],
                "source": doc["source"],
            })

    # Embed em batch
    console.print(f"  Gerando embeddings para {len(all_chunks)} chunks...")
    embeddings = embed_texts(all_chunks)

    collection.add(
        documents=all_chunks,
        embeddings=embeddings,
        ids=all_ids,
        metadatas=all_metadatas,
    )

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
        retrieved.append({
            "text": results["documents"][0][i],
            "id": results["ids"][0][i],
            "score": 1 - results["distances"][0][i],  # cosine distance → similarity
            "metadata": results["metadatas"][0][i],
        })

    return retrieved


def generate_answer(query: str, context_chunks: list[dict]) -> tuple[str, dict]:
    """
    Gera resposta com GPT-4o usando os chunks como contexto.
    Retorna a resposta e métricas de custo.
    """
    # Monta o contexto concatenando chunks
    context = "\n\n---\n\n".join([c["text"] for c in context_chunks])

    prompt = f"""Responda a pergunta abaixo usando APENAS o contexto fornecido.
Se o contexto não contiver informação suficiente, diga que não sabe.

Contexto:
{context}

Pergunta: {query}

Resposta:"""

    # Conta tokens para métricas
    prompt_tokens = len(encoder.encode(prompt))

    start = time.time()
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=500,
    )
    latency = time.time() - start

    answer = response.choices[0].message.content
    completion_tokens = response.usage.completion_tokens
    total_tokens = response.usage.total_tokens

    # Custo estimado (GPT-4o pricing: $2.50/1M input, $10/1M output)
    cost = (prompt_tokens * 2.50 + completion_tokens * 10.0) / 1_000_000

    metrics = {
        "Tokens de input": prompt_tokens,
        "Tokens de output": completion_tokens,
        "Total tokens": total_tokens,
        "Latência (s)": f"{latency:.2f}",
        "Custo estimado (USD)": f"${cost:.6f}",
        "Chunks usados": len(context_chunks),
    }

    return answer, metrics


# ── Demo ─────────────────────────────────────────────────────────────────────


def main():
    print_header(
        "01 - Pipeline RAG Ingênuo",
        "Fluxo completo: chunk → embed → store → retrieve → LLM",
    )

    # Step 1: Indexação
    print_step(1, "Indexando documentos no ChromaDB")
    collection = build_index(ALL_DOCUMENTS)
    console.print(f"  [green]✓[/] {collection.count()} chunks indexados")

    # Step 2: Query simples que funciona bem
    print_step(2, "Query simples (caso feliz)")
    query = "Como fazer deploy em produção?"
    results = retrieve(collection, query, k=3)
    print_results(query, results)

    answer, metrics = generate_answer(query, results)
    print_llm_response(answer, model="GPT-4o")
    print_metrics(metrics)

    # Step 3: Mostrar os chunks recuperados
    print_step(3, "Inspeção dos chunks recuperados")
    print_chunks([r["text"] for r in results], title="Chunks enviados à LLM")

    console.print("\n[bold green]Pipeline Naive RAG completo![/]")
    console.print("[dim]Execute demo_falhas.py para ver onde este approach quebra.[/]\n")


if __name__ == "__main__":
    main()

"""
05 - Context Engineering para RAG

Pipeline completo de engenharia de contexto em 4 estágios:
1. Deduplicação — remove chunks quase-duplicados via similaridade cosseno
2. Reordenação — mitiga o efeito "Lost in the Middle"
3. Compressão — usa LLM para comprimir chunks mantendo informação-chave
4. Citação — adiciona tags de fonte para rastreabilidade

Compara a resposta final com a abordagem naive (chunks brutos concatenados).

Executar: python -m 05_context.context_engineering
"""

import os
import sys
import time

import chromadb
import numpy as np
import tiktoken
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
    print_chunks,
    print_comparison_table,
    print_results,
    print_llm_response,
    print_metrics,
    print_side_by_side,
)

load_dotenv()

client = OpenAI()
encoder = tiktoken.encoding_for_model("gpt-4o")

# ── Configurações ─────────────────────────────────────────────────────────

EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4o"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
DEDUP_THRESHOLD = 0.92  # similaridade cosseno acima disso = duplicado
TOP_K = 8               # quantos chunks recuperar inicialmente

# Custo GPT-4o (USD por 1M tokens)
INPUT_COST_PER_M = 2.50
OUTPUT_COST_PER_M = 10.00


# ── Funções auxiliares ────────────────────────────────────────────────────


def count_tokens(text: str) -> int:
    """Conta tokens usando o tokenizer do modelo."""
    return len(encoder.encode(text))


def estimate_cost(input_tokens: int, output_tokens: int = 0) -> float:
    """Estima custo em USD baseado nos preços do GPT-4o."""
    return (input_tokens * INPUT_COST_PER_M + output_tokens * OUTPUT_COST_PER_M) / 1_000_000


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Gera embeddings via OpenAI API."""
    response = client.embeddings.create(input=texts, model=EMBEDDING_MODEL)
    return [item.embedding for item in response.data]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Calcula similaridade cosseno entre dois vetores."""
    a_arr = np.array(a)
    b_arr = np.array(b)
    dot = np.dot(a_arr, b_arr)
    norm = np.linalg.norm(a_arr) * np.linalg.norm(b_arr)
    if norm == 0:
        return 0.0
    return float(dot / norm)


def stage_metrics(label: str, chunks: list[dict]) -> dict:
    """Calcula métricas de um estágio do pipeline."""
    texts = [c["text"] for c in chunks]
    total_tokens = sum(count_tokens(t) for t in texts)
    cost = estimate_cost(total_tokens)
    return {
        "Estágio": label,
        "Num chunks": str(len(chunks)),
        "Total tokens": str(total_tokens),
        "Custo contexto (USD)": f"${cost:.6f}",
    }


# ── Indexação e Retrieval ─────────────────────────────────────────────────


def build_index(documents: list[dict]) -> chromadb.Collection:
    """
    Indexa todos os documentos no ChromaDB.
    Pipeline: doc -> RecursiveCharacterTextSplitter -> embed -> store
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
        length_function=len,
    )

    chroma_client = chromadb.Client()  # in-memory
    collection = chroma_client.create_collection(
        name="context_engineering",
        metadata={"hnsw:space": "cosine"},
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
                "updated_at": doc.get("updated_at", ""),
            })

    console.print(f"  Gerando embeddings para {len(all_chunks)} chunks...")
    embeddings = embed_texts(all_chunks)

    collection.add(
        documents=all_chunks,
        embeddings=embeddings,
        ids=all_ids,
        metadatas=all_metadatas,
    )

    return collection


def retrieve(collection: chromadb.Collection, query: str, k: int = TOP_K) -> list[dict]:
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
            "score": 1 - results["distances"][0][i],  # cosine distance -> similarity
            "metadata": results["metadatas"][0][i],
        })

    return retrieved


# ── Estágio 1: Deduplicação ──────────────────────────────────────────────


def deduplicate_chunks(chunks: list[dict], threshold: float = DEDUP_THRESHOLD) -> list[dict]:
    """
    Remove chunks quase-duplicados usando similaridade cosseno.
    Quando dois chunks são similares acima do threshold, mantém o mais longo
    (que tende a ter mais contexto).
    """
    if not chunks:
        return chunks

    # Gera embeddings para todos os chunks
    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)

    # Marca duplicados para remoção
    to_remove = set()

    for i in range(len(chunks)):
        if i in to_remove:
            continue
        for j in range(i + 1, len(chunks)):
            if j in to_remove:
                continue

            sim = cosine_similarity(embeddings[i], embeddings[j])

            if sim > threshold:
                # Mantém o chunk com mais conteúdo (mais tokens = mais contexto)
                len_i = len(chunks[i]["text"])
                len_j = len(chunks[j]["text"])
                if len_i >= len_j:
                    to_remove.add(j)
                else:
                    to_remove.add(i)

    deduped = [c for idx, c in enumerate(chunks) if idx not in to_remove]
    return deduped


# ── Estágio 2: Reordenação (Lost in the Middle) ──────────────────────────


def reorder_lost_in_middle(chunks: list[dict]) -> list[dict]:
    """
    Reordena chunks para mitigar o efeito "Lost in the Middle".

    Pesquisa (Liu et al., 2023) mostra que LLMs prestam mais atenção ao
    início e ao fim do contexto. Chunks no meio recebem menos atenção.

    Estratégia: coloca os chunks mais relevantes nas posições de maior atenção
    (início e fim), e os menos relevantes no meio.

    Dado: chunks ordenados por relevância decrescente [1, 2, 3, 4, 5, 6]
    Resultado: [1, 3, 5, 6, 4, 2] — ímpares no início, pares no fim (invertidos)
    """
    if len(chunks) <= 2:
        return chunks

    # Garante que os chunks estão ordenados por score (maior primeiro)
    sorted_chunks = sorted(chunks, key=lambda c: c.get("score", 0), reverse=True)

    # Separa posições ímpares (início) e pares (fim, invertidos)
    beginning = []  # posições 0, 2, 4, ... (mais relevantes)
    end = []        # posições 1, 3, 5, ... (menos relevantes, invertidos)

    for i, chunk in enumerate(sorted_chunks):
        if i % 2 == 0:
            beginning.append(chunk)
        else:
            end.append(chunk)

    # Os do fim ficam na ordem inversa para que o segundo mais relevante
    # fique na última posição (alta atenção)
    end.reverse()

    reordered = beginning + end
    return reordered


# ── Estágio 3: Compressão via LLM ────────────────────────────────────────


def compress_chunk(chunk_text: str) -> str:
    """
    Usa GPT-4o para comprimir um chunk mantendo informação-chave.
    Remove verbosidade, mantém fatos, dados, comandos e instruções.
    """
    prompt = f"""Comprima o texto abaixo para uma versão mais curta, mantendo TODAS as informações-chave:
- Fatos, números, nomes e dados específicos
- Comandos, URLs e exemplos de código
- Relações causais e instruções importantes

Remova apenas verbosidade e redundância. NÃO invente informação nova.
Responda APENAS com o texto comprimido, sem explicações.

Texto:
{chunk_text}

Texto comprimido:"""

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=300,
    )

    return response.choices[0].message.content.strip()


def compress_chunks(chunks: list[dict]) -> list[dict]:
    """
    Comprime todos os chunks usando LLM.
    Retorna chunks com texto comprimido e métricas de compressão.
    """
    compressed = []
    total_original = 0
    total_compressed = 0

    for i, chunk in enumerate(chunks):
        original_text = chunk["text"]
        original_tokens = count_tokens(original_text)
        total_original += original_tokens

        console.print(f"  Comprimindo chunk {i+1}/{len(chunks)}...", end=" ")

        compressed_text = compress_chunk(original_text)
        compressed_tokens = count_tokens(compressed_text)
        total_compressed += compressed_tokens

        ratio = compressed_tokens / original_tokens if original_tokens > 0 else 1.0
        console.print(f"[green]{original_tokens} -> {compressed_tokens} tokens ({ratio:.0%})[/]")

        new_chunk = chunk.copy()
        new_chunk["text"] = compressed_text
        new_chunk["original_text"] = original_text
        new_chunk["compression_ratio"] = ratio
        compressed.append(new_chunk)

    overall_ratio = total_compressed / total_original if total_original > 0 else 1.0
    console.print(f"\n  [bold green]Compressão total: {total_original} -> {total_compressed} tokens ({overall_ratio:.0%})[/]")

    return compressed


# ── Estágio 4: Citação (Source Tagging) ───────────────────────────────────


def tag_with_citations(chunks: list[dict]) -> list[dict]:
    """
    Adiciona tags de fonte a cada chunk para que a LLM possa citar fontes.
    Formato: [Source: título | fonte | categoria]
    """
    tagged = []
    for chunk in chunks:
        meta = chunk.get("metadata", {})
        title = meta.get("title", "Desconhecido")
        source = meta.get("source", "N/A")
        category = meta.get("category", "N/A")

        citation_tag = f"[Source: {title} | {source} | {category}]"
        tagged_text = f"{citation_tag}\n{chunk['text']}"

        new_chunk = chunk.copy()
        new_chunk["text"] = tagged_text
        new_chunk["citation_tag"] = citation_tag
        tagged.append(new_chunk)

    return tagged


# ── Geração de Resposta ───────────────────────────────────────────────────


def generate_answer(query: str, chunks: list[dict], label: str = "") -> tuple[str, dict]:
    """
    Gera resposta com GPT-4o usando os chunks como contexto.
    Retorna resposta e métricas.
    """
    context = "\n\n---\n\n".join([c["text"] for c in chunks])

    prompt = f"""Responda a pergunta abaixo usando APENAS o contexto fornecido.
Se o contexto não contiver informação suficiente, diga que não sabe.
Quando possível, cite a fonte da informação usando as tags [Source: ...] presentes no contexto.

Contexto:
{context}

Pergunta: {query}

Resposta:"""

    prompt_tokens = count_tokens(prompt)

    start = time.time()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=600,
    )
    latency = time.time() - start

    answer = response.choices[0].message.content
    completion_tokens = response.usage.completion_tokens
    total_tokens = response.usage.total_tokens
    cost = estimate_cost(prompt_tokens, completion_tokens)

    metrics = {
        "Abordagem": label,
        "Tokens input": str(prompt_tokens),
        "Tokens output": str(completion_tokens),
        "Total tokens": str(total_tokens),
        "Latencia (s)": f"{latency:.2f}",
        "Custo (USD)": f"${cost:.6f}",
        "Num chunks": str(len(chunks)),
    }

    return answer, metrics


# ── Geração Naive (baseline) ─────────────────────────────────────────────


def generate_naive_answer(query: str, chunks: list[dict]) -> tuple[str, dict]:
    """
    Abordagem naive: concatena os chunks brutos sem nenhum tratamento.
    Serve como baseline de comparação.
    """
    context = "\n\n".join([c["text"] for c in chunks])

    prompt = f"""Responda a pergunta usando o contexto abaixo.

Contexto:
{context}

Pergunta: {query}

Resposta:"""

    prompt_tokens = count_tokens(prompt)

    start = time.time()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=600,
    )
    latency = time.time() - start

    answer = response.choices[0].message.content
    completion_tokens = response.usage.completion_tokens
    total_tokens = response.usage.total_tokens
    cost = estimate_cost(prompt_tokens, completion_tokens)

    metrics = {
        "Abordagem": "Naive (chunks brutos)",
        "Tokens input": str(prompt_tokens),
        "Tokens output": str(completion_tokens),
        "Total tokens": str(total_tokens),
        "Latencia (s)": f"{latency:.2f}",
        "Custo (USD)": f"${cost:.6f}",
        "Num chunks": str(len(chunks)),
    }

    return answer, metrics


# ── Demo principal ────────────────────────────────────────────────────────


def main():
    print_header(
        "05 - Context Engineering para RAG",
        "Pipeline: Deduplicação -> Reordenação -> Compressão -> Citação",
    )

    # ── Indexação ─────────────────────────────────────────────────────────

    print_step(1, "Indexando documentos no ChromaDB")
    collection = build_index(ALL_DOCUMENTS)
    console.print(f"  [green]OK[/] {collection.count()} chunks indexados\n")

    # ── Retrieval ─────────────────────────────────────────────────────────

    query = "Como resolver problemas de alta latência na API e quais são os passos de deploy em produção?"

    print_step(2, "Retrieval inicial")
    console.print(f"  Query: [bold]{query}[/]")
    console.print(f"  Top-K: {TOP_K}\n")

    raw_chunks = retrieve(collection, query, k=TOP_K)
    print_results(query, raw_chunks, title="Chunks Recuperados (brutos)")

    # Métricas do estágio inicial
    initial_metrics = stage_metrics("0. Retrieval (bruto)", raw_chunks)

    # ── Estágio 1: Deduplicação ──────────────────────────────────────────

    print_step(3, "Estágio 1 — Deduplicação (threshold={:.2f})".format(DEDUP_THRESHOLD))
    console.print(f"  Chunks antes: {len(raw_chunks)}")

    deduped_chunks = deduplicate_chunks(raw_chunks, threshold=DEDUP_THRESHOLD)
    removed = len(raw_chunks) - len(deduped_chunks)

    console.print(f"  Chunks depois: {len(deduped_chunks)}")
    console.print(f"  [yellow]Removidos {removed} chunk(s) duplicado(s)[/]")

    dedup_metrics = stage_metrics("1. Pós-deduplicação", deduped_chunks)

    # ── Estágio 2: Reordenação (Lost in the Middle) ──────────────────────

    print_step(4, "Estágio 2 — Reordenação (Lost in the Middle)")

    # Mostra ordem antes
    console.print("  [dim]Ordem original (por relevância decrescente):[/]")
    for i, c in enumerate(deduped_chunks):
        console.print(f"    {i+1}. score={c['score']:.4f} | {c['metadata']['title'][:50]}")

    reordered_chunks = reorder_lost_in_middle(deduped_chunks)

    console.print("\n  [dim]Ordem reordenada (mais relevantes no início e fim):[/]")
    for i, c in enumerate(reordered_chunks):
        position_label = ""
        if i == 0:
            position_label = " [green]<-- início (alta atenção)[/]"
        elif i == len(reordered_chunks) - 1:
            position_label = " [green]<-- fim (alta atenção)[/]"
        elif i == len(reordered_chunks) // 2:
            position_label = " [yellow]<-- meio (baixa atenção)[/]"
        console.print(f"    {i+1}. score={c['score']:.4f} | {c['metadata']['title'][:50]}{position_label}")

    reorder_metrics = stage_metrics("2. Pós-reordenação", reordered_chunks)

    # ── Estágio 3: Compressão ────────────────────────────────────────────

    print_step(5, "Estágio 3 — Compressão via LLM")
    console.print("  Comprimindo cada chunk com GPT-4o...\n")

    compressed_chunks = compress_chunks(reordered_chunks)

    compress_metrics = stage_metrics("3. Pós-compressão", compressed_chunks)

    # Mostra antes vs depois de um chunk como exemplo
    if compressed_chunks and "original_text" in compressed_chunks[0]:
        console.print()
        print_side_by_side(
            compressed_chunks[0]["original_text"],
            compressed_chunks[0]["text"],
            left_title="Chunk Original",
            right_title="Chunk Comprimido",
        )

    # ── Estágio 4: Citação ───────────────────────────────────────────────

    print_step(6, "Estágio 4 — Adição de tags de citação")

    tagged_chunks = tag_with_citations(compressed_chunks)

    console.print("  Exemplo de chunk taggeado:\n")
    if tagged_chunks:
        console.print(f"  [cyan]{tagged_chunks[0]['text'][:300]}[/]\n")

    citation_metrics = stage_metrics("4. Pós-citação", tagged_chunks)

    # ── Tabela de métricas por estágio ───────────────────────────────────

    print_step(7, "Métricas comparativas por estágio")

    all_stage_metrics = [
        initial_metrics,
        dedup_metrics,
        reorder_metrics,
        compress_metrics,
        citation_metrics,
    ]

    print_comparison_table(
        all_stage_metrics,
        columns=["Estágio", "Num chunks", "Total tokens", "Custo contexto (USD)"],
        title="Evolução do Contexto pelo Pipeline",
    )

    # ── Comparação: Naive vs Context Engineering ─────────────────────────

    print_step(8, "Comparação final — Naive vs Context Engineering")

    # Resposta naive (chunks brutos, sem nenhum tratamento)
    console.print("  [dim]Gerando resposta NAIVE (chunks brutos)...[/]")
    naive_answer, naive_metrics = generate_naive_answer(query, raw_chunks)

    # Resposta com context engineering (pipeline completo)
    console.print("  [dim]Gerando resposta com CONTEXT ENGINEERING...[/]")
    engineered_answer, eng_metrics = generate_answer(
        query, tagged_chunks, label="Context Engineering"
    )

    # Mostra respostas lado a lado
    console.print()
    print_side_by_side(
        naive_answer,
        engineered_answer,
        left_title="Resposta Naive",
        right_title="Resposta Context Engineering",
    )

    # Mostra respostas completas
    print_llm_response(naive_answer, model="GPT-4o (Naive)")
    print_llm_response(engineered_answer, model="GPT-4o (Context Engineering)")

    # Tabela comparativa de métricas
    print_comparison_table(
        [naive_metrics, eng_metrics],
        columns=["Abordagem", "Tokens input", "Tokens output", "Total tokens", "Latencia (s)", "Custo (USD)", "Num chunks"],
        title="Naive vs Context Engineering",
    )

    # ── Conclusão ─────────────────────────────────────────────────────────

    console.print("\n[bold cyan]--- Conclusões ---[/]\n")
    console.print("  1. [bold]Deduplicação[/] reduz redundância — menos tokens, menos custo, menos confusão para a LLM.")
    console.print("  2. [bold]Reordenação[/] coloca info crítica onde a LLM presta mais atenção (início e fim).")
    console.print("  3. [bold]Compressão[/] reduz tokens significativamente mantendo a informação essencial.")
    console.print("  4. [bold]Citação[/] permite que a LLM referencie fontes, aumentando confiabilidade.")
    console.print("\n  [dim]Próximo: prompt_templates.py — templates de prompt para produção[/]\n")


if __name__ == "__main__":
    main()

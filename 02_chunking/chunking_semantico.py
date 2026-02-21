"""
02 - Chunking Semântico com OpenAI Embeddings

Divide o texto em sentenças, gera embeddings para cada uma,
e encontra pontos de quebra onde a similaridade cosseno entre
sentenças consecutivas cai abaixo de um threshold.

Demonstra:
1. Implementação do algoritmo de chunking semântico
2. Tuning de threshold (3 valores) com comparação visual
3. Análise de qualidade dos chunks resultantes

Executar: python -m 02_chunking.chunking_semantico
"""

import os
import sys
import re
import time

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.sample_docs import ALL_DOCUMENTS, get_all_texts
from utils.display import (
    console,
    print_header,
    print_step,
    print_chunks,
    print_comparison_table,
    print_side_by_side,
    print_metrics,
)

load_dotenv()

client = OpenAI()


# ── Utilidades ─────────────────────────────────────────────────────────────

def split_into_sentences(text: str) -> list[str]:
    """
    Divide o texto em sentenças usando regex.
    Lida com abreviações comuns e blocos de código Markdown.
    Preserva blocos de código como unidades únicas.
    """
    # Primeiro, extrai blocos de código para não quebrá-los
    code_blocks = []
    code_pattern = re.compile(r'```[\s\S]*?```', re.MULTILINE)

    def replace_code(match):
        code_blocks.append(match.group(0))
        return f"__CODE_BLOCK_{len(code_blocks) - 1}__"

    text_no_code = code_pattern.sub(replace_code, text)

    # Divide por sentenças — ponto/exclamação/interrogação seguido de espaço ou fim de linha
    # Também divide por quebras de linha duplas (parágrafos) e headers Markdown
    raw_sentences = re.split(
        r'(?<=[.!?])\s+|(?:\n\n+)|(?=^#{1,3}\s)',
        text_no_code,
        flags=re.MULTILINE,
    )

    # Restaura blocos de código e limpa
    sentences = []
    for s in raw_sentences:
        s = s.strip()
        if not s:
            continue
        # Restaura blocos de código
        for i, block in enumerate(code_blocks):
            s = s.replace(f"__CODE_BLOCK_{i}__", block)
        sentences.append(s)

    return sentences


def embed_texts(texts: list[str], model: str = "text-embedding-3-small") -> np.ndarray:
    """
    Gera embeddings via OpenAI API.
    Retorna array numpy (n_texts, embedding_dim).
    """
    # Processa em batches de até 100 para evitar limites da API
    all_embeddings = []
    batch_size = 100

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.embeddings.create(input=batch, model=model)
        batch_embeddings = [item.embedding for item in response.data]
        all_embeddings.extend(batch_embeddings)

    return np.array(all_embeddings)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Calcula similaridade cosseno entre dois vetores."""
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))


def compute_pairwise_similarities(embeddings: np.ndarray) -> list[float]:
    """
    Calcula a similaridade cosseno entre cada par de sentenças consecutivas.
    Retorna lista de (n-1) valores de similaridade.
    """
    similarities = []
    for i in range(len(embeddings) - 1):
        sim = cosine_similarity(embeddings[i], embeddings[i + 1])
        similarities.append(sim)
    return similarities


# ── Algoritmo de Chunking Semântico ────────────────────────────────────────

def semantic_chunk(
    text: str,
    threshold: float = 0.75,
    min_chunk_sentences: int = 2,
) -> tuple[list[str], list[float]]:
    """
    Chunking semântico:
    1. Divide o texto em sentenças
    2. Gera embedding para cada sentença
    3. Calcula similaridade cosseno entre sentenças consecutivas
    4. Onde a similaridade cai abaixo do threshold → ponto de quebra

    Retorna:
        - Lista de chunks (strings)
        - Lista de similaridades entre sentenças consecutivas
    """
    # Passo 1: dividir em sentenças
    sentences = split_into_sentences(text)

    if len(sentences) <= 1:
        return [text], []

    # Passo 2: gerar embeddings
    embeddings = embed_texts(sentences)

    # Passo 3: calcular similaridades entre consecutivas
    similarities = compute_pairwise_similarities(embeddings)

    # Passo 4: encontrar pontos de quebra (onde similaridade < threshold)
    breakpoints = []
    for i, sim in enumerate(similarities):
        if sim < threshold:
            breakpoints.append(i)

    # Passo 5: agrupar sentenças em chunks com base nos breakpoints
    chunks = []
    current_start = 0

    for bp in breakpoints:
        # O breakpoint indica que entre sentença[bp] e sentença[bp+1] há uma mudança de tema
        end = bp + 1
        # Garante tamanho mínimo
        if end - current_start >= min_chunk_sentences:
            chunk_text = " ".join(sentences[current_start:end])
            chunks.append(chunk_text)
            current_start = end

    # Adiciona o último grupo de sentenças
    if current_start < len(sentences):
        chunk_text = " ".join(sentences[current_start:])
        chunks.append(chunk_text)

    return chunks, similarities


# ── Visualização de similaridades ──────────────────────────────────────────

def print_similarity_chart(
    similarities: list[float],
    threshold: float,
    title: str = "Similaridade entre sentenças consecutivas",
):
    """
    Mostra um gráfico ASCII das similaridades com a linha de threshold.
    Destaca em vermelho os pontos abaixo do threshold (pontos de quebra).
    """
    console.print(f"\n[bold yellow]{title}[/]")
    console.print(f"[dim]Threshold: {threshold:.2f} | Barras vermelhas = pontos de quebra[/]\n")

    bar_width = 40  # largura máxima da barra

    for i, sim in enumerate(similarities):
        bar_len = int(sim * bar_width)
        # Cor: vermelho se abaixo do threshold, verde se acima
        if sim < threshold:
            color = "red"
            marker = " ← QUEBRA"
        else:
            color = "green"
            marker = ""

        bar = "█" * bar_len + "░" * (bar_width - bar_len)
        console.print(
            f"  [{color}]S{i:2d}→S{i+1:2d} │{bar}│ {sim:.3f}{marker}[/]"
        )

    console.print()


# ── Demo principal ─────────────────────────────────────────────────────────

def main():
    print_header(
        "02 - Chunking Semântico",
        "Divisão baseada em similaridade de embeddings entre sentenças",
    )

    # Usa o documento de Arquitetura — tem múltiplas seções temáticas claras
    doc = ALL_DOCUMENTS[4]  # wiki-arch-02: Arquitetura do Sistema
    text = doc["content"]

    console.print(f"[bold]Documento:[/] {doc['title']}")
    console.print(f"[bold]Tamanho:[/] {len(text)} caracteres\n")

    # ── Step 1: Dividir em sentenças ───────────────────────────────────────

    print_step(1, "Divisão em sentenças")

    sentences = split_into_sentences(text)
    console.print(f"  Sentenças encontradas: [bold]{len(sentences)}[/]\n")

    for i, s in enumerate(sentences):
        preview = s[:100].replace('\n', ' ')
        if len(s) > 100:
            preview += "..."
        console.print(f"  [dim]S{i:2d}[/] {preview}")

    # ── Step 2: Gerar embeddings e calcular similaridades ──────────────────

    print_step(2, "Embeddings e similaridades entre sentenças consecutivas")

    start_time = time.time()
    embeddings = embed_texts(sentences)
    embed_time = time.time() - start_time

    similarities = compute_pairwise_similarities(embeddings)

    console.print(f"  Embeddings gerados em {embed_time:.2f}s")
    console.print(f"  Dimensão: {embeddings.shape}")
    console.print(f"  Similaridades calculadas: {len(similarities)}")
    console.print(f"  Similaridade média: {np.mean(similarities):.3f}")
    console.print(f"  Similaridade min: {np.min(similarities):.3f}")
    console.print(f"  Similaridade max: {np.max(similarities):.3f}\n")

    # ── Step 3: Tuning de threshold — 3 valores ───────────────────────────

    print_step(3, "Tuning de threshold — comparando 3 valores")

    # Calcula thresholds com base na distribuição das similaridades
    mean_sim = float(np.mean(similarities))
    std_sim = float(np.std(similarities))

    thresholds = [
        round(mean_sim - std_sim, 2),      # baixo: poucos cortes
        round(mean_sim, 2),                  # médio: cortes moderados
        round(mean_sim + 0.5 * std_sim, 2), # alto: muitos cortes
    ]

    # Garante que os thresholds estejam em faixa razoável
    thresholds = [max(0.3, min(0.95, t)) for t in thresholds]
    threshold_labels = ["Baixo (poucos cortes)", "Médio (balanceado)", "Alto (muitos cortes)"]

    results = []

    for threshold, label in zip(thresholds, threshold_labels):
        console.print(f"\n[bold magenta]── Threshold: {threshold:.2f} ({label}) ──[/]")

        # Visualiza as similaridades com a linha de threshold
        print_similarity_chart(similarities, threshold)

        # Gera os chunks usando os embeddings já calculados
        # (reimplementa a lógica de chunking para reusar os embeddings)
        breakpoints = [i for i, sim in enumerate(similarities) if sim < threshold]

        chunks = []
        current_start = 0
        min_sentences = 2

        for bp in breakpoints:
            end = bp + 1
            if end - current_start >= min_sentences:
                chunk_text = " ".join(sentences[current_start:end])
                chunks.append(chunk_text)
                current_start = end

        if current_start < len(sentences):
            chunk_text = " ".join(sentences[current_start:])
            chunks.append(chunk_text)

        # Mostra os chunks resultantes
        print_chunks(chunks, title=f"Chunks (threshold={threshold:.2f})")

        # Calcula métricas
        sizes = [len(c) for c in chunks]
        metrics = {
            "Threshold": f"{threshold:.2f}",
            "Label": label,
            "Num chunks": str(len(chunks)),
            "Tam médio": f"{np.mean(sizes):.0f}" if sizes else "0",
            "Tam min": str(min(sizes)) if sizes else "0",
            "Tam max": str(max(sizes)) if sizes else "0",
            "Breakpoints": str(len(breakpoints)),
        }
        results.append(metrics)

    # ── Step 4: Tabela comparativa dos thresholds ──────────────────────────

    print_step(4, "Tabela comparativa dos thresholds")

    columns = [
        "Label",
        "Threshold",
        "Num chunks",
        "Tam médio",
        "Tam min",
        "Tam max",
        "Breakpoints",
    ]
    print_comparison_table(results, columns, title="Comparação de Thresholds Semânticos")

    # ── Step 5: Comparação com chunking fixo ───────────────────────────────

    print_step(5, "Semântico vs Fixo — comparação direta")

    # Threshold médio como referência
    best_threshold = thresholds[1]  # usa o balanceado
    chunks_semantic, _ = semantic_chunk(text, threshold=best_threshold)

    # Chunking fixo com tamanho similar ao médio dos chunks semânticos
    avg_semantic_size = int(np.mean([len(c) for c in chunks_semantic])) if chunks_semantic else 400
    chunks_fixed = []
    for i in range(0, len(text), avg_semantic_size):
        c = text[i : i + avg_semantic_size].strip()
        if c:
            chunks_fixed.append(c)

    console.print(f"  Chunks semânticos (threshold={best_threshold}): {len(chunks_semantic)}")
    console.print(f"  Chunks fixos (size={avg_semantic_size}): {len(chunks_fixed)}\n")

    # Mostra primeiro chunk de cada
    if chunks_semantic and chunks_fixed:
        print_side_by_side(
            chunks_semantic[0],
            chunks_fixed[0],
            left_title=f"Semântico (chunk 0)",
            right_title=f"Fixo (chunk 0)",
        )

    # Mostra segundo chunk se houver
    if len(chunks_semantic) > 1 and len(chunks_fixed) > 1:
        print_side_by_side(
            chunks_semantic[1],
            chunks_fixed[1],
            left_title=f"Semântico (chunk 1)",
            right_title=f"Fixo (chunk 1)",
        )

    # Tabela final de comparação
    comparison = [
        {
            "Estratégia": "Semântico",
            "Num chunks": str(len(chunks_semantic)),
            "Tam médio": f"{np.mean([len(c) for c in chunks_semantic]):.0f}",
            "Coerência": "Alta (divisão por tema)",
            "Custo": "Requer API de embeddings",
        },
        {
            "Estratégia": "Fixo",
            "Num chunks": str(len(chunks_fixed)),
            "Tam médio": f"{np.mean([len(c) for c in chunks_fixed]):.0f}",
            "Coerência": "Baixa (corte arbitrário)",
            "Custo": "Zero (só string split)",
        },
    ]

    print_comparison_table(
        comparison,
        ["Estratégia", "Num chunks", "Tam médio", "Coerência", "Custo"],
        title="Semântico vs Fixo",
    )

    # ── Step 6: Métricas finais ────────────────────────────────────────────

    print_step(6, "Métricas do processo")

    print_metrics({
        "Documento": doc["title"],
        "Sentenças detectadas": len(sentences),
        "Modelo de embedding": "text-embedding-3-small",
        "Dimensão embedding": str(embeddings.shape[1]),
        "Tempo de embedding": f"{embed_time:.2f}s",
        "Thresholds testados": ", ".join(f"{t:.2f}" for t in thresholds),
        "Similaridade média": f"{mean_sim:.3f}",
        "Desvio padrão": f"{std_sim:.3f}",
    })

    # ── Conclusão ──────────────────────────────────────────────────────────

    console.print("\n[bold cyan]━━━ Conclusões ━━━[/]\n")
    console.print("  1. [bold]Chunking semântico[/] agrupa sentenças por similaridade de significado.")
    console.print("  2. O [bold]threshold[/] é o parâmetro mais importante: muito baixo → poucos chunks grandes;")
    console.print("     muito alto → muitos chunks pequenos (fragmentados).")
    console.print("  3. Usar [bold]média - 1 desvio padrão[/] como threshold é um bom ponto de partida.")
    console.print("  4. [bold]Custo:[/] requer chamada de API para embeddings, mas produz chunks muito mais coerentes.")
    console.print("\n  [dim]Próximo passo: enriquecimento de metadata (metadata_enrichment.py)[/]\n")


if __name__ == "__main__":
    main()

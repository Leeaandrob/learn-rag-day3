"""
02 - Estratégias de Chunking Comparadas

Compara 4 abordagens de chunking no mesmo texto:
1. Tamanho fixo (por caracteres)
2. RecursiveCharacterTextSplitter (langchain)
3. Sliding window com overlap
4. Hierárquico (markdown-aware, baseado em headers)

Executar: python -m 02_chunking.estrategias_chunking
"""

import os
import sys
import re

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    MarkdownHeaderTextSplitter,
)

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


# ── Parâmetros globais ──────────────────────────────────────────────────────

CHUNK_SIZE = 400  # tamanho-alvo em caracteres
OVERLAP = 80      # overlap para sliding window e recursive


# ── Estratégia 1: Tamanho fixo (por caracteres) ────────────────────────────

def chunk_fixed_size(text: str, chunk_size: int = CHUNK_SIZE) -> list[str]:
    """
    Chunking ingênuo: corta o texto a cada N caracteres.
    Não respeita limites de frase, palavra ou estrutura.
    """
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunk = text[i : i + chunk_size]
        if chunk.strip():  # ignora chunks vazios
            chunks.append(chunk)
    return chunks


# ── Estratégia 2: RecursiveCharacterTextSplitter ───────────────────────────

def chunk_recursive(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
) -> list[str]:
    """
    Usa RecursiveCharacterTextSplitter da langchain.
    Tenta dividir por: \n\n → \n → ' ' → '' nessa ordem,
    respeitando melhor os limites naturais do texto.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", " ", ""],
        length_function=len,
    )
    return splitter.split_text(text)


# ── Estratégia 3: Sliding window com overlap ───────────────────────────────

def chunk_sliding_window(
    text: str,
    window_size: int = CHUNK_SIZE,
    step: int = None,
) -> list[str]:
    """
    Janela deslizante: avança 'step' caracteres por vez,
    gerando chunks com overlap controlado.
    Tenta alinhar o corte no final de frases quando possível.
    """
    if step is None:
        step = window_size - OVERLAP  # overlap padrão

    chunks = []
    start = 0
    while start < len(text):
        end = start + window_size

        # Tenta alinhar o final do chunk no fim de uma frase (., !, ?)
        if end < len(text):
            # Procura o último ponto final dentro dos últimos 20% do chunk
            search_zone_start = end - int(window_size * 0.2)
            search_zone = text[search_zone_start:end]
            # Busca último terminador de frase
            last_sentence_end = -1
            for match in re.finditer(r'[.!?]\s', search_zone):
                last_sentence_end = match.start() + 1  # inclui o ponto
            if last_sentence_end > 0:
                end = search_zone_start + last_sentence_end

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        # Avança pelo step, mas se ajustamos o end, recalcula
        start = start + step

    return chunks


# ── Estratégia 4: Hierárquico (markdown headers) ──────────────────────────

def chunk_hierarchical(text: str) -> list[str]:
    """
    Chunking baseado na estrutura de headers Markdown.
    Usa MarkdownHeaderTextSplitter para dividir por seções,
    preservando o contexto hierárquico (qual header pai cada chunk pertence).
    """
    # Define os headers que servem como pontos de divisão
    headers_to_split = [
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
    ]

    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split,
        strip_headers=False,  # mantém os headers no conteúdo
    )

    md_chunks = splitter.split_text(text)

    # Extrai o conteúdo textual de cada Document
    chunks = []
    for doc in md_chunks:
        content = doc.page_content.strip()
        if content:
            # Prefixa com o caminho hierárquico dos headers
            header_path_parts = []
            for level in ["h1", "h2", "h3"]:
                if level in doc.metadata:
                    header_path_parts.append(doc.metadata[level])
            if header_path_parts:
                header_path = " > ".join(header_path_parts)
                # Só adiciona o caminho se o conteúdo ainda não começa com header
                if not content.startswith("#"):
                    content = f"[{header_path}]\n{content}"
            chunks.append(content)

    return chunks


# ── Análise de qualidade dos chunks ────────────────────────────────────────

def analyze_chunks(chunks: list[str], strategy_name: str) -> dict:
    """
    Calcula métricas de qualidade para um conjunto de chunks.
    Retorna dicionário com métricas para comparação.
    """
    sizes = [len(c) for c in chunks]
    avg_size = sum(sizes) / len(sizes) if sizes else 0
    min_size = min(sizes) if sizes else 0
    max_size = max(sizes) if sizes else 0

    # Conta chunks que quebram no meio de uma frase
    # (não terminam com pontuação final ou fechamento de bloco)
    mid_sentence_breaks = 0
    for chunk in chunks:
        stripped = chunk.rstrip()
        if stripped and not stripped.endswith(('.', '!', '?', '```', ':', '"', ')', ']')):
            mid_sentence_breaks += 1

    # Conta chunks que contêm blocos de código incompletos
    broken_code_blocks = 0
    for chunk in chunks:
        backtick_count = chunk.count("```")
        if backtick_count % 2 != 0:  # número ímpar = bloco cortado
            broken_code_blocks += 1

    # Conta chunks que preservam ao menos um header
    chunks_with_headers = sum(1 for c in chunks if re.search(r'^#+\s', c, re.MULTILINE))

    return {
        "Estratégia": strategy_name,
        "Num chunks": str(len(chunks)),
        "Tam médio": f"{avg_size:.0f}",
        "Tam min": str(min_size),
        "Tam max": str(max_size),
        "Quebras mid-frase": f"{mid_sentence_breaks}/{len(chunks)}",
        "Código cortado": f"{broken_code_blocks}/{len(chunks)}",
        "Com headers": f"{chunks_with_headers}/{len(chunks)}",
    }


# ── Demo principal ─────────────────────────────────────────────────────────

def main():
    print_header(
        "02 - Estratégias de Chunking",
        "Comparando 4 abordagens no mesmo texto: fixo, recursive, sliding window, hierárquico",
    )

    # Usa um documento com boa estrutura Markdown para a comparação
    # (Guia de Deploy tem headers, código, listas)
    doc = ALL_DOCUMENTS[3]  # wiki-deploy-01: Guia de Deploy
    text = doc["content"]

    console.print(f"[bold]Documento de teste:[/] {doc['title']}")
    console.print(f"[bold]Tamanho:[/] {len(text)} caracteres")
    console.print(f"[bold]Parâmetros:[/] chunk_size={CHUNK_SIZE}, overlap={OVERLAP}\n")

    # ── Step 1: Chunking com tamanho fixo ──────────────────────────────────

    print_step(1, "Tamanho Fixo (corte a cada N caracteres)")

    chunks_fixed = chunk_fixed_size(text, CHUNK_SIZE)
    print_chunks(chunks_fixed, title="Tamanho Fixo")

    console.print("[red]Problema:[/] Corta no meio de palavras, código e frases.")
    console.print("  Não tem overlap — informação na fronteira se perde.\n")

    # ── Step 2: RecursiveCharacterTextSplitter ─────────────────────────────

    print_step(2, "RecursiveCharacterTextSplitter (langchain)")

    chunks_recursive = chunk_recursive(text, CHUNK_SIZE, OVERLAP)
    print_chunks(chunks_recursive, title="Recursive (langchain)")

    console.print("[green]Melhoria:[/] Respeita separadores naturais (\\n\\n, \\n, espaço).")
    console.print("  Overlap de {0} chars garante continuidade entre chunks.\n".format(OVERLAP))

    # ── Step 3: Sliding window ─────────────────────────────────────────────

    print_step(3, "Sliding Window com alinhamento de frases")

    chunks_sliding = chunk_sliding_window(text, CHUNK_SIZE)
    print_chunks(chunks_sliding, title="Sliding Window")

    console.print("[green]Melhoria:[/] Tenta alinhar o final do chunk em fins de frase.")
    console.print("  Overlap controlado garante que nada se perde entre janelas.\n")

    # ── Step 4: Hierárquico (Markdown headers) ─────────────────────────────

    print_step(4, "Hierárquico (divisão por headers Markdown)")

    chunks_hierarchical = chunk_hierarchical(text)
    print_chunks(chunks_hierarchical, title="Hierárquico (Markdown)")

    console.print("[green]Melhoria:[/] Cada chunk corresponde a uma seção lógica do documento.")
    console.print("  O caminho hierárquico (h1 > h2 > h3) preserva contexto de navegação.\n")

    # ── Step 5: Comparação lado a lado ─────────────────────────────────────

    print_step(5, "Comparação lado a lado (primeiro chunk de cada estratégia)")

    # Mostra o primeiro chunk de fixo vs recursive
    if chunks_fixed and chunks_recursive:
        print_side_by_side(
            chunks_fixed[0],
            chunks_recursive[0],
            left_title="Fixo (chunk 0)",
            right_title="Recursive (chunk 0)",
        )

    # Mostra o primeiro chunk de sliding vs hierárquico
    if chunks_sliding and chunks_hierarchical:
        print_side_by_side(
            chunks_sliding[0],
            chunks_hierarchical[0],
            left_title="Sliding (chunk 0)",
            right_title="Hierárquico (chunk 0)",
        )

    # ── Step 6: Tabela comparativa de métricas ─────────────────────────────

    print_step(6, "Tabela comparativa de métricas")

    metrics_fixed = analyze_chunks(chunks_fixed, "Tamanho Fixo")
    metrics_recursive = analyze_chunks(chunks_recursive, "Recursive (langchain)")
    metrics_sliding = analyze_chunks(chunks_sliding, "Sliding Window")
    metrics_hierarchical = analyze_chunks(chunks_hierarchical, "Hierárquico (Markdown)")

    all_metrics = [metrics_fixed, metrics_recursive, metrics_sliding, metrics_hierarchical]

    columns = [
        "Estratégia",
        "Num chunks",
        "Tam médio",
        "Tam min",
        "Tam max",
        "Quebras mid-frase",
        "Código cortado",
        "Com headers",
    ]

    print_comparison_table(all_metrics, columns, title="Comparação de Estratégias de Chunking")

    # ── Step 7: Teste com múltiplos documentos ─────────────────────────────

    print_step(7, "Métricas agregadas em TODOS os documentos do corpus")

    # Aplica cada estratégia em todos os documentos e agrega
    all_texts = get_all_texts()

    strategies = {
        "Tamanho Fixo": chunk_fixed_size,
        "Recursive (langchain)": lambda t: chunk_recursive(t, CHUNK_SIZE, OVERLAP),
        "Sliding Window": lambda t: chunk_sliding_window(t, CHUNK_SIZE),
        "Hierárquico (Markdown)": chunk_hierarchical,
    }

    aggregate_metrics = []
    for name, func in strategies.items():
        all_chunks = []
        for t in all_texts:
            all_chunks.extend(func(t))
        metrics = analyze_chunks(all_chunks, name)
        metrics["Total chunks (corpus)"] = str(len(all_chunks))
        aggregate_metrics.append(metrics)

    columns_agg = [
        "Estratégia",
        "Total chunks (corpus)",
        "Tam médio",
        "Quebras mid-frase",
        "Código cortado",
        "Com headers",
    ]

    print_comparison_table(
        aggregate_metrics,
        columns_agg,
        title="Métricas Agregadas (todos os documentos)",
    )

    # ── Conclusão ──────────────────────────────────────────────────────────

    console.print("\n[bold cyan]━━━ Conclusões ━━━[/]\n")
    console.print("  1. [bold]Tamanho fixo[/] é o pior: quebra tudo, sem overlap, sem respeito à estrutura.")
    console.print("  2. [bold]Recursive[/] é um bom default: respeita separadores naturais + overlap.")
    console.print("  3. [bold]Sliding window[/] garante cobertura, mas pode gerar muitos chunks redundantes.")
    console.print("  4. [bold]Hierárquico[/] é ideal para Markdown: chunks = seções lógicas do documento.")
    console.print("\n  [dim]Próximo passo: chunking semântico (chunking_semantico.py)[/]\n")


if __name__ == "__main__":
    main()

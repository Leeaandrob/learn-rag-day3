"""
01 - Demo de Falhas do RAG Ingênuo

Mostra cenários onde o pipeline naive quebra:
1. Query ambígua retornando chunks irrelevantes
2. Chunks cortados no meio de frases
3. Contexto duplicado inflando custo
4. Perda de contexto por chunking fixo

Executar: python -m 01_naive_rag.demo_falhas
"""

import importlib
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.sample_docs import ALL_DOCUMENTS
from utils.display import (
    console,
    print_header,
    print_step,
    print_chunks,
    print_results,
    print_comparison_table,
    print_llm_response,
    print_metrics,
)

# Módulo começa com número, precisa de importlib
_naive = importlib.import_module("01_naive_rag.naive_pipeline")
naive_chunk = _naive.naive_chunk
embed_texts = _naive.embed_texts
build_index = _naive.build_index
retrieve = _naive.retrieve
generate_answer = _naive.generate_answer

load_dotenv()


def main():
    print_header(
        "01 - Falhas do RAG Ingênuo",
        "Cenários onde o pipeline básico produz resultados ruins",
    )

    # Indexar documentos
    console.print("[dim]Indexando documentos...[/]")
    collection = build_index(ALL_DOCUMENTS)

    # ── Falha 1: Chunks cortados no meio ────────────────────────────────────

    print_step(1, "Chunks cortados no meio de frases/código")

    sample_text = ALL_DOCUMENTS[0]["content"]
    chunks = naive_chunk(sample_text, chunk_size=300)

    console.print("[red]Problema:[/] Chunking fixo de 300 chars corta no meio de palavras e código\n")
    for i, chunk in enumerate(chunks[:3]):
        # Destaca se o chunk começa ou termina no meio de uma palavra
        starts_mid = not chunk[0].isupper() and not chunk.startswith("#") and not chunk.startswith("\n")
        ends_mid = not chunk.endswith((".", "\n", "`", '"'))
        issues = []
        if starts_mid:
            issues.append("começa no meio")
        if ends_mid:
            issues.append("termina no meio")

        status = f" [red]({', '.join(issues)})[/]" if issues else " [green](ok)[/]"
        console.print(f"  [bold]Chunk {i}[/]{status}")
        console.print(f"  Início: [yellow]{repr(chunk[:60])}[/]")
        console.print(f"  Fim:    [yellow]{repr(chunk[-60:])}[/]")
        console.print()

    # ── Falha 2: Query ambígua → chunks irrelevantes ────────────────────────

    print_step(2, "Query ambígua retorna chunks misturados de temas diferentes")

    query = "connection"  # Termo ambíguo: aparece em DB, cache e API docs
    results = retrieve(collection, query, k=5)
    print_results(query, results, title="Resultados para query ambígua")

    console.print("[red]Problema:[/] 'connection' aparece em contextos completamente diferentes")
    console.print("  - Conexão de banco de dados (PostgreSQL)")
    console.print("  - Conexão VPN (deploy)")
    console.print("  - Conexão de API (autenticação)")
    console.print("  A LLM recebe contexto misturado e pode hallucinar.\n")

    # ── Falha 3: Contexto duplicado inflando custo ──────────────────────────

    print_step(3, "Contexto duplicado inflando custo de tokens")

    query = "Como funciona a autenticação?"
    results = retrieve(collection, query, k=5)

    # Calcular overlap entre chunks
    texts = [r["text"] for r in results]
    overlaps = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            # Overlap simples por palavras em comum
            words_i = set(texts[i].lower().split())
            words_j = set(texts[j].lower().split())
            overlap = len(words_i & words_j) / max(len(words_i | words_j), 1)
            if overlap > 0.3:
                overlaps.append({
                    "Par": f"Chunk {i} ↔ Chunk {j}",
                    "Overlap": f"{overlap:.0%}",
                    "Palavras em comum": str(len(words_i & words_j)),
                })

    if overlaps:
        print_comparison_table(
            overlaps,
            ["Par", "Overlap", "Palavras em comum"],
            title="Overlap entre chunks recuperados",
        )
        console.print("[red]Problema:[/] Chunks adjacentes do mesmo doc têm alto overlap.")
        console.print("  Isso desperdiça tokens de contexto com informação repetida.\n")
    else:
        console.print("[green]Nenhum overlap significativo nesta query.[/]\n")

    # ── Falha 4: Perda de hierarquia do documento ───────────────────────────

    print_step(4, "Perda de hierarquia e estrutura do documento")

    # Mostrar que o chunking fixo perde os headers
    doc = ALL_DOCUMENTS[1]  # API Users
    chunks = naive_chunk(doc["content"], chunk_size=400)

    console.print(f"[bold]Documento:[/] {doc['title']}")
    console.print(f"[bold]Chunks gerados:[/] {len(chunks)}\n")

    for i, chunk in enumerate(chunks[:3]):
        has_header = "#" in chunk
        has_code = "```" in chunk
        has_complete_code = chunk.count("```") % 2 == 0 if "```" in chunk else True

        console.print(f"  Chunk {i}: header={'[green]sim[/]' if has_header else '[red]não[/]'}, "
                       f"código={'[green]completo[/]' if has_complete_code else '[red]cortado[/]'}")

    console.print("\n[red]Problema:[/] Chunks sem header perdem contexto de qual seção pertencem.")
    console.print("  Blocos de código podem ser cortados no meio, gerando confusão.\n")

    # ── Resumo ──────────────────────────────────────────────────────────────

    console.print("\n[bold red]━━━ Resumo dos Problemas ━━━[/]\n")
    problems = [
        {"#": "1", "Problema": "Chunks cortados no meio de palavras/código", "Impacto": "Contexto incompreensível para a LLM"},
        {"#": "2", "Problema": "Query ambígua → chunks de temas misturados", "Impacto": "Hallucination, respostas confusas"},
        {"#": "3", "Problema": "Chunks duplicados/overlapping", "Impacto": "Desperdício de tokens, custo maior"},
        {"#": "4", "Problema": "Perda de hierarquia do documento", "Impacto": "Chunk sem contexto de seção"},
    ]
    print_comparison_table(problems, ["#", "Problema", "Impacto"], title="Problemas do RAG Ingênuo")

    console.print("[bold cyan]→ Solução: Módulos 02-05 abordam cada um desses problemas![/]\n")


if __name__ == "__main__":
    main()

"""
Helpers de display com rich para output bonito no terminal.
Tabelas, painéis, comparações side-by-side.
"""

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.columns import Columns
from rich.text import Text
from rich.syntax import Syntax
from rich import box

console = Console()


def print_header(title: str, subtitle: str = ""):
    """Header principal de cada demo."""
    console.print()
    console.print(Panel(
        f"[bold white]{title}[/]\n[dim]{subtitle}[/]" if subtitle else f"[bold white]{title}[/]",
        border_style="blue",
        padding=(1, 2),
    ))
    console.print()


def print_step(number: int, description: str):
    """Marca um passo numerado na demo."""
    console.print(f"\n[bold cyan]━━━ Step {number}: {description} ━━━[/]\n")


def print_chunks(chunks: list[str], title: str = "Chunks", show_index: bool = True):
    """Mostra chunks em painéis numerados."""
    console.print(f"\n[bold yellow]{title}[/] ({len(chunks)} chunks)\n")
    for i, chunk in enumerate(chunks):
        label = f"Chunk {i}" if show_index else ""
        preview = chunk[:200] + "..." if len(chunk) > 200 else chunk
        console.print(Panel(
            preview,
            title=label,
            title_align="left",
            border_style="dim",
            width=100,
        ))


def print_comparison_table(
    rows: list[dict],
    columns: list[str],
    title: str = "Comparação",
):
    """Tabela de comparação genérica."""
    table = Table(title=title, box=box.ROUNDED, show_lines=True)
    for col in columns:
        table.add_column(col, style="cyan" if col == columns[0] else "white")
    for row in rows:
        table.add_row(*[str(row.get(col, "")) for col in columns])
    console.print()
    console.print(table)
    console.print()


def print_results(query: str, results: list[dict], title: str = "Resultados"):
    """Mostra resultados de retrieval com scores."""
    console.print(Panel(
        f"[bold]{query}[/]",
        title="Query",
        border_style="green",
    ))

    table = Table(title=title, box=box.SIMPLE_HEAVY)
    table.add_column("#", style="dim", width=3)
    table.add_column("Score", style="yellow", width=8)
    table.add_column("Documento", style="cyan", width=30)
    table.add_column("Trecho", width=60)

    for i, r in enumerate(results):
        score = f"{r.get('score', 0):.4f}"
        doc_id = r.get("id", r.get("title", "?"))
        text = r.get("text", r.get("content", ""))
        preview = text[:100].replace("\n", " ") + "..." if len(text) > 100 else text.replace("\n", " ")
        table.add_row(str(i + 1), score, str(doc_id), preview)

    console.print(table)


def print_side_by_side(left: str, right: str, left_title: str, right_title: str):
    """Comparação lado a lado em painéis."""
    left_panel = Panel(left[:500], title=left_title, border_style="blue", width=50)
    right_panel = Panel(right[:500], title=right_title, border_style="green", width=50)
    console.print(Columns([left_panel, right_panel]))


def print_metrics(metrics: dict, title: str = "Métricas"):
    """Mostra métricas em formato key-value."""
    table = Table(title=title, box=box.ROUNDED)
    table.add_column("Métrica", style="cyan")
    table.add_column("Valor", style="yellow")
    for k, v in metrics.items():
        table.add_row(k, str(v))
    console.print()
    console.print(table)


def print_llm_response(response: str, model: str = ""):
    """Mostra resposta da LLM em painel destacado."""
    title = f"Resposta LLM ({model})" if model else "Resposta LLM"
    console.print()
    console.print(Panel(
        response,
        title=title,
        border_style="magenta",
        padding=(1, 2),
    ))

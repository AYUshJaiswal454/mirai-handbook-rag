"""CLI for querying the Mirai Academic & Hostel Policy Advisor."""

from __future__ import annotations

import argparse

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

from rag import answer
from retriever import get_chunk_count


def _print_result(console: Console, question: str, result: dict) -> None:
    sources_str = ", ".join(result["sources"]) if result["sources"] else "None"
    console.print(
        Panel(
            f"[bold]Answer:[/bold] {escape(result['answer'])}\n"
            f"[bold]Sources:[/bold] {escape(sources_str)}\n"
            f"[dim]Dict: {escape(repr(result))}[/dim]",
            title=escape(question),
            border_style="green" if result["sources"] else "yellow",
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask questions against the Mirai Academic & Hostel Handbook."
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="Question to ask. Omit to start an interactive session.",
    )
    args = parser.parse_args()

    console = Console()
    get_chunk_count()

    if args.question:
        res = answer(args.question)
        _print_result(console, args.question, res)
        return

    console.print(
        "[bold cyan]Interactive Mirai Handbook Advisor[/bold cyan] "
        "(type 'exit' or 'quit' to stop)"
    )
    while True:
        try:
            question = console.input("\n[bold yellow]Question>[/bold yellow] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nBye!")
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            break
        res = answer(question)
        _print_result(console, question, res)


if __name__ == "__main__":
    main()

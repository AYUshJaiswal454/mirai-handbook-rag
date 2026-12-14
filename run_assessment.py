"""Run the 5 graded assessment questions, display results, and save outputs."""

from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

import config
from rag import answer_with_debug
from retriever import get_chunk_count

ASSESSMENT_QUESTIONS = [
    {
        "id": "Q1",
        "question": (
            "I have 72% attendance this semester. How many attendance marks will I "
            "receive, and am I eligible to appear for the final examination?"
        ),
    },
    {
        "id": "Q2",
        "question": (
            "Within how many days after recovery must a student submit supporting "
            "documents for Medical Leave? What happens if the documents are submitted "
            "after this period?"
        ),
    },
    {
        "id": "Q3",
        "question": (
            "What is the monthly subscription fee for using the campus swimming pool "
            "and indoor squash court?"
        ),
    },
    {
        "id": "Q4",
        "question": (
            "What minimum percentage of batch-student support is required to propose "
            "a new student club, and which authority reviews the proposal first?"
        ),
    },
    {
        "id": "Q5",
        "question": (
            "What is the default WPA2 password for the Mirai_Student_5G campus Wi-Fi network?"
        ),
    },
]


def _save_outputs(results: list[dict], out_dir: Path) -> None:
    """Write outputs/answers.json and outputs/answers.md."""
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "answers.json"
    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")

    md_lines = [
        "# Mirai Handbook RAG — Assessment Answers",
        "",
        "| Q# | Question | Answer | Sources |",
        "| --- | --- | --- | --- |",
    ]
    for row in results:
        sources_str = ", ".join(row["sources"]) if row["sources"] else "[]"
        q_escaped = row["question"].replace("|", "\\|")
        a_escaped = row["answer"].replace("|", "\\|")
        md_lines.append(f"| {row['id']} | {q_escaped} | {a_escaped} | {sources_str} |")

    md_lines.extend(["", "## Portal Copy", ""])
    for row in results:
        if row["sources"]:
            md_lines.append(
                f"- **{row['id']}:** {row['answer']} (Source: {', '.join(row['sources'])})"
            )
        else:
            md_lines.append(f"- **{row['id']}:** {row['answer']}")

    md_path = out_dir / "answers.md"
    md_path.write_text("\n".join(md_lines) + "\n")


def main() -> None:
    console = Console()
    chunk_count = get_chunk_count()

    console.print(
        Panel.fit(
            f"[bold cyan]Mirai Academic & Hostel Policy Advisor[/bold cyan]\n"
            f"LLM Model: [green]{config.GEMINI_MODEL}[/green]\n"
            f"Embedding Model: [green]{config.EMBED_MODEL}[/green]\n"
            f"Chunk Count: [green]{chunk_count}[/green]\n"
            f"DB Path: [green]./{config.CHROMA_DIR}[/green]",
            title="RAG Assessment Run",
        )
    )

    results: list[dict] = []
    for item in ASSESSMENT_QUESTIONS:
        qid = item["id"]
        question = item["question"]

        console.print(f"\n[bold yellow]{qid}.[/bold yellow] [bold]{question}[/bold]")
        result, chunks = answer_with_debug(question)

        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("Chunk ID", style="cyan")
        table.add_column("Page", justify="right")
        table.add_column("Similarity", justify="right")
        table.add_column("BM25", justify="right")
        table.add_column("RRF", justify="right")

        for ch in chunks:
            table.add_row(
                ch["id"],
                str(ch["page"]),
                f"{ch['similarity']:.4f}",
                f"{ch['bm25']:.4f}",
                f"{ch['rrf']:.6f}",
            )
        console.print(table)
        console.print("[bold green]answer() output:[/bold green]", result)

        results.append(
            {
                "id": qid,
                "question": question,
                "answer": result["answer"],
                "sources": result["sources"],
            }
        )

    out_dir = config.BASE_DIR / "outputs"
    _save_outputs(results, out_dir)

    portal_lines = []
    for row in results:
        ans_escaped = escape(row["answer"])
        if row["sources"]:
            portal_lines.append(
                f"{row['id']}: {ans_escaped} (Source: {', '.join(row['sources'])})"
            )
        else:
            portal_lines.append(f"{row['id']}: {ans_escaped}")

    console.print("\n")
    console.print(
        Panel(
            "\n".join(portal_lines),
            title="PORTAL COPY",
            border_style="bright_blue",
        )
    )
    console.print(
        f"[dim]Saved outputs/answers.json and outputs/answers.md in {out_dir}[/dim]"
    )


if __name__ == "__main__":
    main()

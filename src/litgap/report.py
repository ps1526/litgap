"""Render a :class:`NoveltyReport` to the terminal or to JSON."""

from __future__ import annotations

from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from litgap.models import NoveltyReport, Paper


def _score_color(score: float) -> str:
    if score >= 75:
        return "green"
    if score >= 45:
        return "yellow"
    return "red"


def render(report: NoveltyReport, console: Console, limit: int = 10) -> None:
    """Pretty-print the full report to ``console``."""
    color = _score_color(report.novelty_score)
    header = Text()
    header.append(f"{report.novelty_score:.0f}/100", style=f"bold {color}")
    header.append(f"  ({report.verdict()})", style=color)
    header.append(f"\nidea: {report.profile.title}", style="dim")
    header.append(f"\nengine: {report.engine}", style="dim")
    console.print(
        Panel(header, title="Novelty score", border_style=color, expand=False)
    )

    if report.narrative:
        console.print(
            Panel(report.narrative, title="Analysis", border_style="cyan")
        )

    _render_prior_art(report.prior_art, console, limit)
    _render_topics(report, console)


def _render_prior_art(papers: list[Paper], console: Console, limit: int) -> None:
    if not papers:
        console.print(
            "[yellow]No related prior work found. "
            "Try different wording or a broader idea.[/yellow]"
        )
        return

    table = Table(
        title="Closest prior work",
        title_style="bold",
        show_lines=False,
        expand=True,
    )
    table.add_column("#", justify="right", style="dim", width=3)
    table.add_column("sim", justify="right", width=5)
    table.add_column("year", justify="right", width=5)
    table.add_column("cites", justify="right", width=6)
    table.add_column("title", overflow="fold")

    for i, paper in enumerate(papers[:limit], start=1):
        sim = f"{paper.similarity:.2f}"
        sim_style = "green" if paper.similarity >= 0.5 else "white"
        title = Text(paper.title)
        if paper.url:
            title.stylize(f"link {paper.url}")
        subtitle = paper.display_authors()
        if paper.source:
            subtitle += f"  [{paper.source}]"
        cell = Text.assemble(title, "\n", (subtitle, "dim"))
        table.add_row(
            str(i),
            Text(sim, style=sim_style),
            str(paper.year or "?"),
            str(paper.citation_count),
            cell,
        )
    console.print(table)


def _render_topics(report: NoveltyReport, console: Console) -> None:
    if report.gaps:
        gap_text = Text()
        for topic in report.gaps:
            gap_text.append(f"  - {topic.name}", style="bold")
            gap_text.append(
                f"  ({topic.paper_count} related paper"
                f"{'s' if topic.paper_count != 1 else ''})\n",
                style="dim",
            )
        console.print(
            Panel(
                gap_text,
                title="Potential gaps (idea terms with little prior work)",
                border_style="green",
            )
        )

    if report.covered_topics:
        covered = ", ".join(
            f"{t.name} ({t.paper_count})" for t in report.covered_topics[:10]
        )
        console.print(
            Panel(
                covered,
                title="Well-explored themes in your idea",
                border_style="yellow",
            )
        )


def to_dict(report: NoveltyReport) -> dict[str, Any]:
    """Serialize a report to a JSON-friendly dictionary."""
    return {
        "idea": {
            "title": report.profile.title,
            "source": report.profile.source,
            "keywords": report.profile.keywords,
        },
        "novelty_score": report.novelty_score,
        "verdict": report.verdict(),
        "engine": report.engine,
        "narrative": report.narrative,
        "prior_art": [
            {
                "title": p.title,
                "similarity": p.similarity,
                "year": p.year,
                "citation_count": p.citation_count,
                "authors": p.authors,
                "url": p.url,
                "source": p.source,
                "tldr": p.tldr,
            }
            for p in report.prior_art
        ],
        "gaps": [
            {"name": t.name, "paper_count": t.paper_count} for t in report.gaps
        ],
        "covered_topics": [
            {"name": t.name, "paper_count": t.paper_count}
            for t in report.covered_topics
        ],
    }

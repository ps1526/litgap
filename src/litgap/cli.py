"""Command-line interface for litgap."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from litgap import llm, profile, report, score
from litgap.cache import Cache
from litgap.models import QueryProfile
from litgap.sources import retrieve

app = typer.Typer(
    help="Assess research novelty and surface literature gaps.",
    no_args_is_help=True,
    add_completion=False,
)
cache_app = typer.Typer(help="Manage the local paper cache.", no_args_is_help=True)
app.add_typer(cache_app, name="cache")

console = Console()
err_console = Console(stderr=True)


def _build_profile(
    text: str | None, file: Path | None, repo: Path | None
) -> QueryProfile:
    provided = [x is not None for x in (text, file, repo)]
    if sum(provided) != 1:
        err_console.print(
            "[red]Provide exactly one of --text, --file, or --repo.[/red]"
        )
        raise typer.Exit(code=2)
    if text is not None:
        return profile.from_text(text)
    if file is not None:
        return profile.from_file(file)
    assert repo is not None
    return profile.from_repo(repo)


@app.command()
def check(
    text: Annotated[
        str | None, typer.Option("--text", "-t", help="Idea as a text string.")
    ] = None,
    file: Annotated[
        Path | None,
        typer.Option("--file", "-f", help="Read the idea from a text file."),
    ] = None,
    repo: Annotated[
        Path | None,
        typer.Option("--repo", "-r", help="Extract the idea from a code repo."),
    ] = None,
    limit: Annotated[
        int, typer.Option("--limit", "-n", help="Papers to retrieve per source.")
    ] = 25,
    year_from: Annotated[
        int | None,
        typer.Option("--year-from", help="Only consider work from this year on."),
    ] = None,
    use_arxiv: Annotated[
        bool, typer.Option("--arxiv/--no-arxiv", help="Also search arXiv preprints.")
    ] = False,
    no_llm: Annotated[
        bool,
        typer.Option("--no-llm", help="Disable the LLM engine even if a key is set."),
    ] = False,
    no_cache: Annotated[
        bool, typer.Option("--no-cache", help="Bypass the local cache.")
    ] = False,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the full report as JSON.")
    ] = False,
) -> None:
    """Assess how novel an idea is against existing literature."""
    query_profile = _build_profile(text, file, repo)
    cache = Cache(enabled=not no_cache)

    use_llm = llm.available() and not no_llm
    status = err_console if as_json else console
    with status.status("Searching academic sources..."):
        papers = retrieve(
            query_profile, limit, year_from, cache, use_arxiv=use_arxiv
        )

    embed_fn = llm.embed if use_llm else None
    result = score.analyze(query_profile, papers, embed_fn=embed_fn)

    if use_llm:
        with status.status("Writing novelty narrative..."):
            result.narrative = llm.write_narrative(query_profile, result)

    cache.close()

    if as_json:
        console.print_json(json.dumps(report.to_dict(result)))
    else:
        report.render(result, console)


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="Search terms.")],
    limit: Annotated[
        int, typer.Option("--limit", "-n", help="Papers to retrieve per source.")
    ] = 15,
    year_from: Annotated[
        int | None,
        typer.Option("--year-from", help="Only consider work from this year on."),
    ] = None,
    use_arxiv: Annotated[
        bool, typer.Option("--arxiv/--no-arxiv", help="Also search arXiv preprints.")
    ] = False,
    no_cache: Annotated[
        bool, typer.Option("--no-cache", help="Bypass the local cache.")
    ] = False,
) -> None:
    """Look up related papers without the full novelty analysis."""
    query_profile = profile.from_text(query)
    cache = Cache(enabled=not no_cache)
    with console.status("Searching academic sources..."):
        papers = retrieve(
            query_profile, limit, year_from, cache, use_arxiv=use_arxiv
        )
    cache.close()

    papers.sort(key=lambda p: p.citation_count, reverse=True)
    if not papers:
        console.print("[yellow]No papers found.[/yellow]")
        raise typer.Exit(code=0)
    for p in papers[:limit]:
        console.print(
            f"[bold]{p.title}[/bold] "
            f"[dim]({p.year or '?'}, {p.citation_count} cites)[/dim]"
        )
        if p.url:
            console.print(f"  [blue]{p.url}[/blue]")


@cache_app.command("info")
def cache_info() -> None:
    """Show where the cache lives and how big it is."""
    cache = Cache()
    info = cache.info()
    cache.close()
    console.print(f"path:    {info['path']}")
    console.print(f"entries: {info['entries']}")
    size_kb = int(info["size_bytes"]) / 1024  # type: ignore[call-overload]
    console.print(f"size:    {size_kb:.1f} KiB")


@cache_app.command("clear")
def cache_clear() -> None:
    """Delete every cached search response."""
    cache = Cache()
    removed = cache.clear()
    cache.close()
    console.print(f"[green]Cleared {removed} cached entr"
                  f"{'y' if removed == 1 else 'ies'}.[/green]")


if __name__ == "__main__":
    app()

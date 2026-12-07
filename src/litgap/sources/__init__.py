"""Retrieval layer: query multiple academic sources and merge the results."""

from __future__ import annotations

import re

from litgap.cache import Cache
from litgap.models import Paper, QueryProfile
from litgap.sources import arxiv, openalex, semantic_scholar

__all__ = ["retrieve", "arxiv", "openalex", "semantic_scholar"]

_WS_RE = re.compile(r"\s+")


def _norm_title(title: str) -> str:
    """Normalize a title for duplicate detection across sources."""
    return _WS_RE.sub(" ", re.sub(r"[^a-z0-9 ]", "", title.lower())).strip()


def retrieve(
    profile: QueryProfile,
    limit: int,
    year_from: int | None,
    cache: Cache,
    use_arxiv: bool = False,
) -> list[Paper]:
    """Retrieve related papers from all enabled sources, de-duplicated.

    OpenAlex and Semantic Scholar are always queried. arXiv is optional. We
    deduplicate on normalized title, preferring the record with the richer
    abstract so downstream scoring has the most text to work with.
    """
    query = profile.search_query()
    collected: list[Paper] = []
    collected.extend(openalex.search(query, limit, year_from, cache))
    collected.extend(semantic_scholar.search(query, limit, year_from, cache))
    if use_arxiv:
        collected.extend(arxiv.search(query, limit, year_from, cache))

    best_by_title: dict[str, Paper] = {}
    for paper in collected:
        if not paper.title or paper.title == "(untitled)":
            continue
        norm = _norm_title(paper.title)
        if not norm:
            continue
        existing = best_by_title.get(norm)
        if existing is None or len(paper.abstract) > len(existing.abstract):
            # Preserve concepts from whichever record had them.
            if existing is not None and not paper.concepts:
                paper.concepts = existing.concepts
            best_by_title[norm] = paper

    return list(best_by_title.values())

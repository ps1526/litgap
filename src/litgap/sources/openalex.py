"""OpenAlex source: keyless, broad coverage, with topic concepts.

OpenAlex stores abstracts as an inverted index (word -> positions) which we
reconstruct back into plain text. Concepts are used later for gap analysis.
"""

from __future__ import annotations

import json

import httpx

from litgap.cache import Cache
from litgap.models import Paper

_BASE = "https://api.openalex.org/works"
# OpenAlex asks that you identify yourself for the faster "polite pool".
_MAILTO = "litgap@example.com"


def search(
    query: str,
    limit: int,
    year_from: int | None,
    cache: Cache,
    client: httpx.Client | None = None,
) -> list[Paper]:
    """Search OpenAlex for works matching ``query``."""
    key = f"openalex:{query}:{limit}:{year_from}"
    cached = cache.get(key)
    if cached is not None:
        return [_paper_from_work(w) for w in json.loads(cached)]

    params: dict[str, str] = {
        "search": query,
        "per-page": str(min(limit, 50)),
        "mailto": _MAILTO,
    }
    if year_from is not None:
        params["filter"] = f"from_publication_date:{year_from}-01-01"

    works = _fetch(params, client)
    cache.set(key, json.dumps(works))
    return [_paper_from_work(w) for w in works]


def _fetch(
    params: dict[str, str], client: httpx.Client | None
) -> list[dict[str, object]]:
    owns_client = client is None
    client = client or httpx.Client(timeout=30.0)
    try:
        resp = client.get(_BASE, params=params)
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results", [])
        return results if isinstance(results, list) else []
    except (httpx.HTTPError, ValueError):
        return []
    finally:
        if owns_client:
            client.close()


def _reconstruct_abstract(inverted: dict[str, list[int]] | None) -> str:
    if not inverted:
        return ""
    positions: list[tuple[int, str]] = []
    for word, idxs in inverted.items():
        for i in idxs:
            positions.append((i, word))
    positions.sort()
    return " ".join(word for _, word in positions)


def _paper_from_work(work: dict[str, object]) -> Paper:
    authorships = work.get("authorships") or []
    authors: list[str] = []
    if isinstance(authorships, list):
        for a in authorships:
            if isinstance(a, dict):
                author = a.get("author")
                if isinstance(author, dict):
                    name = author.get("display_name")
                    if isinstance(name, str):
                        authors.append(name)

    concepts: list[str] = []
    raw_concepts = work.get("concepts") or []
    if isinstance(raw_concepts, list):
        for c in raw_concepts:
            if isinstance(c, dict):
                name = c.get("display_name")
                score = c.get("score", 0)
                if isinstance(name, str) and isinstance(score, int | float):
                    if score >= 0.3:
                        concepts.append(name)

    inverted = work.get("abstract_inverted_index")
    abstract = _reconstruct_abstract(
        inverted if isinstance(inverted, dict) else None
    )

    year = work.get("publication_year")
    citations = work.get("cited_by_count", 0)
    return Paper(
        paper_id=str(work.get("id", "")),
        title=str(work.get("title") or "(untitled)"),
        abstract=abstract,
        year=int(year) if isinstance(year, int) else None,
        citation_count=int(citations) if isinstance(citations, int) else 0,
        url=str(work.get("id", "")),
        authors=authors,
        concepts=concepts,
        source="openalex",
    )

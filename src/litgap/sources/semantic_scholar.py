"""Semantic Scholar source: relevance search with TL;DR summaries.

Works without an API key (lower rate limits). If ``S2_API_KEY`` is set it is
sent as the ``x-api-key`` header for higher limits.
"""

from __future__ import annotations

import json
import os

import httpx

from litgap.cache import Cache
from litgap.models import Paper

_BASE = "https://api.semanticscholar.org/graph/v1/paper/search"
_FIELDS = "title,abstract,year,citationCount,url,authors,tldr"


def search(
    query: str,
    limit: int,
    year_from: int | None,
    cache: Cache,
    client: httpx.Client | None = None,
) -> list[Paper]:
    """Search Semantic Scholar for papers matching ``query``."""
    key = f"s2:{query}:{limit}:{year_from}"
    cached = cache.get(key)
    if cached is not None:
        return [_paper_from_item(it) for it in json.loads(cached)]

    params: dict[str, str] = {
        "query": query,
        "limit": str(min(limit, 100)),
        "fields": _FIELDS,
    }
    if year_from is not None:
        params["year"] = f"{year_from}-"

    items = _fetch(params, client)
    cache.set(key, json.dumps(items))
    return [_paper_from_item(it) for it in items]


def _fetch(
    params: dict[str, str], client: httpx.Client | None
) -> list[dict[str, object]]:
    owns_client = client is None
    client = client or httpx.Client(timeout=30.0)
    headers = {}
    api_key = os.environ.get("S2_API_KEY")
    if api_key:
        headers["x-api-key"] = api_key
    try:
        resp = client.get(_BASE, params=params, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        items = data.get("data", [])
        return items if isinstance(items, list) else []
    except (httpx.HTTPError, ValueError):
        return []
    finally:
        if owns_client:
            client.close()


def _paper_from_item(item: dict[str, object]) -> Paper:
    authors_raw = item.get("authors") or []
    authors: list[str] = []
    if isinstance(authors_raw, list):
        for a in authors_raw:
            if isinstance(a, dict):
                name = a.get("name")
                if isinstance(name, str):
                    authors.append(name)

    tldr_obj = item.get("tldr")
    tldr = ""
    if isinstance(tldr_obj, dict):
        text = tldr_obj.get("text")
        if isinstance(text, str):
            tldr = text

    year = item.get("year")
    citations = item.get("citationCount", 0)
    abstract = item.get("abstract") or ""
    return Paper(
        paper_id=str(item.get("paperId", "")),
        title=str(item.get("title") or "(untitled)"),
        abstract=str(abstract),
        year=int(year) if isinstance(year, int) else None,
        citation_count=int(citations) if isinstance(citations, int) else 0,
        url=str(item.get("url", "")),
        authors=authors,
        source="semantic_scholar",
        tldr=tldr,
    )

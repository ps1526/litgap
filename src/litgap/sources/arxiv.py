"""arXiv source: recent preprints, parsed from the Atom API.

Optional and off by default; useful for very recent work that may not yet be
indexed elsewhere.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET

import httpx

from litgap.cache import Cache
from litgap.models import Paper

_BASE = "http://export.arxiv.org/api/query"
_ATOM = "{http://www.w3.org/2005/Atom}"


def search(
    query: str,
    limit: int,
    year_from: int | None,
    cache: Cache,
    client: httpx.Client | None = None,
) -> list[Paper]:
    """Search arXiv for preprints matching ``query``."""
    key = f"arxiv:{query}:{limit}:{year_from}"
    cached = cache.get(key)
    if cached is not None:
        return [_paper_from_dict(d) for d in json.loads(cached)]

    params = {
        "search_query": f"all:{query}",
        "max_results": str(min(limit, 50)),
        "sortBy": "relevance",
    }
    papers = _fetch(params, client, year_from)
    cache.set(key, json.dumps([_paper_to_dict(p) for p in papers]))
    return papers


def _fetch(
    params: dict[str, str], client: httpx.Client | None, year_from: int | None
) -> list[Paper]:
    owns_client = client is None
    client = client or httpx.Client(timeout=30.0)
    try:
        resp = client.get(_BASE, params=params)
        resp.raise_for_status()
        return _parse_feed(resp.text, year_from)
    except (httpx.HTTPError, ET.ParseError):
        return []
    finally:
        if owns_client:
            client.close()


def _parse_feed(xml_text: str, year_from: int | None) -> list[Paper]:
    root = ET.fromstring(xml_text)
    papers: list[Paper] = []
    for entry in root.findall(f"{_ATOM}entry"):
        title = (entry.findtext(f"{_ATOM}title") or "").strip()
        summary = (entry.findtext(f"{_ATOM}summary") or "").strip()
        url = (entry.findtext(f"{_ATOM}id") or "").strip()
        published = (entry.findtext(f"{_ATOM}published") or "").strip()
        year: int | None = None
        if len(published) >= 4 and published[:4].isdigit():
            year = int(published[:4])
        if year_from is not None and year is not None and year < year_from:
            continue
        authors = [
            name.strip()
            for author in entry.findall(f"{_ATOM}author")
            if (name := author.findtext(f"{_ATOM}name")) is not None
        ]
        papers.append(
            Paper(
                paper_id=url,
                title=title or "(untitled)",
                abstract=summary,
                year=year,
                url=url,
                authors=authors,
                source="arxiv",
            )
        )
    return papers


def _paper_to_dict(p: Paper) -> dict[str, object]:
    return {
        "paper_id": p.paper_id,
        "title": p.title,
        "abstract": p.abstract,
        "year": p.year,
        "url": p.url,
        "authors": p.authors,
    }


def _paper_from_dict(d: dict[str, object]) -> Paper:
    year = d.get("year")
    authors = d.get("authors") or []
    return Paper(
        paper_id=str(d.get("paper_id", "")),
        title=str(d.get("title", "(untitled)")),
        abstract=str(d.get("abstract", "")),
        year=int(year) if isinstance(year, int) else None,
        url=str(d.get("url", "")),
        authors=[str(a) for a in authors] if isinstance(authors, list) else [],
        source="arxiv",
    )

from pathlib import Path

import httpx

from litgap import profile
from litgap.cache import Cache
from litgap.models import Paper
from litgap.sources import openalex, retrieve, semantic_scholar

_OPENALEX_PAYLOAD = {
    "results": [
        {
            "id": "https://openalex.org/W1",
            "title": "Deep learning for vision",
            "publication_year": 2020,
            "cited_by_count": 42,
            "authorships": [{"author": {"display_name": "Ada Lovelace"}}],
            "concepts": [{"display_name": "Computer vision", "score": 0.8}],
            "abstract_inverted_index": {"Deep": [0], "learning": [1], "vision": [2]},
        }
    ]
}

_S2_PAYLOAD = {
    "data": [
        {
            "paperId": "p1",
            "title": "Deep learning for vision",
            "abstract": "A survey of deep nets.",
            "year": 2021,
            "citationCount": 10,
            "url": "https://example.com/p1",
            "authors": [{"name": "Alan Turing"}],
            "tldr": {"text": "deep nets work"},
        }
    ]
}


def _client(payload: dict[str, object]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_openalex_parses_and_reconstructs_abstract(tmp_path: Path) -> None:
    cache = Cache(path=tmp_path / "c.db")
    papers = openalex.search(
        "vision", 10, None, cache, client=_client(_OPENALEX_PAYLOAD)
    )
    assert len(papers) == 1
    assert papers[0].abstract == "Deep learning vision"
    assert papers[0].authors == ["Ada Lovelace"]
    assert "Computer vision" in papers[0].concepts
    cache.close()


def test_semantic_scholar_parses_tldr(tmp_path: Path) -> None:
    cache = Cache(path=tmp_path / "c.db")
    papers = semantic_scholar.search(
        "vision", 10, None, cache, client=_client(_S2_PAYLOAD)
    )
    assert papers[0].tldr == "deep nets work"
    assert papers[0].citation_count == 10
    cache.close()


def test_openalex_network_error_returns_empty(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    cache = Cache(path=tmp_path / "c.db")
    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert openalex.search("x", 5, None, cache, client=client) == []
    cache.close()


def test_retrieve_dedupes_across_sources(tmp_path: Path, monkeypatch: object) -> None:
    cache = Cache(path=tmp_path / "c.db")
    # Both sources return a paper with the same title; retrieve should merge
    # into one, keeping the richer abstract and the OpenAlex concepts.
    oa = [
        Paper(
            paper_id="W1",
            title="Deep Learning for Vision",
            abstract="short",
            concepts=["Computer vision"],
            source="openalex",
        )
    ]
    s2 = [
        Paper(
            paper_id="p1",
            title="Deep learning for vision",
            abstract="a much longer and richer abstract about deep nets",
            source="semantic_scholar",
        )
    ]
    monkeypatch.setattr(openalex, "search", lambda *a, **k: oa)  # type: ignore[attr-defined]
    monkeypatch.setattr(semantic_scholar, "search", lambda *a, **k: s2)  # type: ignore[attr-defined]

    p = profile.from_text("deep learning for vision")
    papers = retrieve(p, 5, None, cache)
    assert len(papers) == 1  # merged by normalized title
    assert papers[0].abstract.startswith("a much longer")  # richer kept
    assert papers[0].concepts == ["Computer vision"]  # concepts preserved
    cache.close()

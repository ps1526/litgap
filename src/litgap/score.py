"""Score a research idea against retrieved prior work.

The default engine is a pure-Python TF-IDF cosine similarity, so litgap needs
no ML dependencies. An optional embedding function can be supplied (see
``litgap.llm``) to blend in semantic similarity.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable

from litgap.models import GapTopic, NoveltyReport, Paper, QueryProfile
from litgap.text import content_tokens

EmbedFn = Callable[[list[str]], list[list[float]]]


def _paper_document(paper: Paper) -> str:
    return " ".join([paper.title, paper.abstract, paper.tldr])


def _tfidf_vectors(
    docs: list[list[str]],
) -> tuple[list[dict[str, float]], dict[str, float]]:
    """Build L2-normalized TF-IDF vectors and the IDF table for a corpus."""
    n = len(docs)
    df: Counter[str] = Counter()
    for tokens in docs:
        for term in set(tokens):
            df[term] += 1
    idf = {
        term: math.log((n + 1) / (freq + 1)) + 1.0 for term, freq in df.items()
    }

    vectors: list[dict[str, float]] = []
    for tokens in docs:
        counts = Counter(tokens)
        vec = {term: tf * idf.get(term, 0.0) for term, tf in counts.items()}
        norm = math.sqrt(sum(w * w for w in vec.values()))
        if norm > 0:
            vec = {term: w / norm for term, w in vec.items()}
        vectors.append(vec)
    return vectors, idf


def _cosine_sparse(a: dict[str, float], b: dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(w * b.get(term, 0.0) for term, w in a.items())


def _cosine_dense(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _lexical_similarities(
    profile: QueryProfile, papers: list[Paper]
) -> list[float]:
    query_doc = content_tokens(profile.text)
    paper_docs = [content_tokens(_paper_document(p)) for p in papers]
    vectors, _ = _tfidf_vectors([query_doc, *paper_docs])
    query_vec = vectors[0]
    return [_cosine_sparse(query_vec, vectors[i + 1]) for i in range(len(papers))]


def _semantic_similarities(
    profile: QueryProfile, papers: list[Paper], embed_fn: EmbedFn
) -> list[float]:
    texts = [profile.text] + [_paper_document(p) for p in papers]
    embeddings = embed_fn(texts)
    query_emb = embeddings[0]
    return [_cosine_dense(query_emb, embeddings[i + 1]) for i in range(len(papers))]


def _novelty_from_similarities(similarities: list[float]) -> float:
    """Turn per-paper similarities into a 0-100 novelty score.

    Heavily weighted toward the single closest match (if one paper already
    does almost exactly this, novelty is low) with a smaller contribution
    from the mean of the top three.
    """
    if not similarities:
        return 100.0
    ordered = sorted(similarities, reverse=True)
    top = ordered[0]
    top3 = ordered[:3]
    mean_top3 = sum(top3) / len(top3)
    overlap = 0.7 * top + 0.3 * mean_top3
    return round(max(0.0, min(100.0, 100.0 * (1.0 - overlap))), 1)


def _gap_analysis(
    profile: QueryProfile, papers: list[Paper]
) -> tuple[list[GapTopic], list[GapTopic]]:
    """Classify each idea keyword as covered or a gap, by prior-art mentions."""
    keywords = profile.keywords or content_tokens(profile.text)[:12]
    paper_token_sets = [set(content_tokens(_paper_document(p))) for p in papers]

    topics: list[GapTopic] = []
    for kw in keywords:
        count = sum(1 for tokens in paper_token_sets if kw in tokens)
        topics.append(GapTopic(name=kw, paper_count=count, in_query=True))

    n_papers = max(len(papers), 1)
    gap_threshold = max(1, n_papers // 10)

    gaps = sorted(
        (t for t in topics if t.paper_count <= gap_threshold),
        key=lambda t: t.paper_count,
    )
    covered = sorted(
        (t for t in topics if t.paper_count > gap_threshold),
        key=lambda t: t.paper_count,
        reverse=True,
    )
    return gaps, covered


def analyze(
    profile: QueryProfile,
    papers: list[Paper],
    embed_fn: EmbedFn | None = None,
) -> NoveltyReport:
    """Produce a :class:`NoveltyReport` for ``profile`` given ``papers``."""
    lexical = _lexical_similarities(profile, papers)
    engine = "lexical"

    if embed_fn is not None and papers:
        try:
            semantic = _semantic_similarities(profile, papers, embed_fn)
            # Blend: take the stronger signal per paper.
            similarities = [max(a, b) for a, b in zip(lexical, semantic, strict=True)]
            engine = "semantic+lexical"
        except Exception:
            similarities = lexical
    else:
        similarities = lexical

    for paper, sim in zip(papers, similarities, strict=True):
        paper.similarity = round(sim, 4)

    ranked = sorted(papers, key=lambda p: p.similarity, reverse=True)
    novelty = _novelty_from_similarities(similarities)
    gaps, covered = _gap_analysis(profile, papers)

    return NoveltyReport(
        profile=profile,
        novelty_score=novelty,
        prior_art=ranked,
        gaps=gaps,
        covered_topics=covered,
        engine=engine,
    )

"""Optional LLM-powered analysis.

Everything here is best-effort and lazily imported. If the ``openai`` package
is not installed or ``OPENAI_API_KEY`` is unset, the functions report as
unavailable and litgap falls back to its lexical engine.
"""

from __future__ import annotations

import os

from litgap.models import NoveltyReport, QueryProfile

_EMBED_MODEL = "text-embedding-3-small"
_CHAT_MODEL = "gpt-4o-mini"


def available() -> bool:
    """Return True if an OpenAI key is set and the SDK can be imported."""
    if not os.environ.get("OPENAI_API_KEY"):
        return False
    try:
        import openai  # noqa: F401
    except ImportError:
        return False
    return True


def _client() -> object | None:
    try:
        from openai import OpenAI
    except ImportError:
        return None
    try:
        return OpenAI()
    except Exception:
        return None


def embed(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts. Raises if the LLM backend is unavailable.

    This signature matches ``litgap.score.EmbedFn`` so it can be passed
    straight into :func:`litgap.score.analyze`.
    """
    client = _client()
    if client is None:
        raise RuntimeError("OpenAI client unavailable")
    # Truncate very long documents to keep token usage sane.
    trimmed = [t[:8000] for t in texts]
    response = client.embeddings.create(model=_EMBED_MODEL, input=trimmed)  # type: ignore[attr-defined]
    return [item.embedding for item in response.data]


def write_narrative(profile: QueryProfile, report: NoveltyReport) -> str:
    """Ask an LLM to summarize novelty and gaps. Returns "" on any failure."""
    client = _client()
    if client is None:
        return ""

    top = report.prior_art[:5]
    bullets = "\n".join(
        f"- {p.title} ({p.year or 'n.d.'}), similarity {p.similarity:.2f}: "
        f"{(p.tldr or p.abstract)[:240]}"
        for p in top
    )
    gaps = ", ".join(t.name for t in report.gaps) or "none detected"
    prompt = (
        "You are helping a researcher assess the novelty of an idea.\n\n"
        f"IDEA:\n{profile.text[:2000]}\n\n"
        f"CLOSEST PRIOR WORK:\n{bullets or 'none found'}\n\n"
        f"IDEA TERMS WITH LITTLE PRIOR WORK: {gaps}\n\n"
        "In 4-6 sentences, explain where this idea overlaps with existing "
        "work and where its novelty most plausibly lies. Be concrete and "
        "avoid hype. End with one sentence naming the most promising gap."
    )
    try:
        response = client.chat.completions.create(  # type: ignore[attr-defined]
            model=_CHAT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )
        content = response.choices[0].message.content
        return content.strip() if content else ""
    except Exception:
        return ""

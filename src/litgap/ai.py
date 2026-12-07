"""Optional AI backends for summarization, narrative, and embeddings.

litgap can run fully offline against a local `Ollama <https://ollama.com>`_
server (no API key, self-contained) or against the OpenAI API. Everything
here is best-effort: if no backend is reachable, callers fall back to the
dependency-free lexical engine.

The main use of a backend is to turn messy input (especially a code
repository) into a clean, research-style description that makes for a much
better literature search than raw keyword frequencies.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import httpx

from litgap.models import NoveltyReport, QueryProfile
from litgap.text import keywords as extract_keywords

_OPENAI_CHAT_MODEL = "gpt-4o-mini"
_OPENAI_EMBED_MODEL = "text-embedding-3-small"

DEFAULT_OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
# Models we prefer for summarization, best first. We pick the first one that
# is actually installed; a user can override with LITGAP_OLLAMA_MODEL.
_OLLAMA_PREFERENCE = (
    "qwen2.5:7b",
    "llama3.2:3b",
    "llama3.2:latest",
    "phi3:latest",
    "phi3",
    "gemma2:2b",
    "mistral:latest",
)


@dataclass
class IdeaSummary:
    """A model-generated, search-ready description of an idea."""

    text: str
    keywords: list[str] = field(default_factory=list)


@runtime_checkable
class AIProvider(Protocol):
    """A minimal text-generation (and optionally embedding) backend."""

    name: str

    def complete(self, prompt: str, system: str | None = None) -> str: ...

    def supports_embeddings(self) -> bool: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OpenAIProvider:
    """Cloud backend using the OpenAI API (requires ``OPENAI_API_KEY``)."""

    name = "openai"

    def __init__(self) -> None:
        from openai import OpenAI

        self._client = OpenAI()

    def complete(self, prompt: str, system: str | None = None) -> str:
        messages: list[Any] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        resp = self._client.chat.completions.create(
            model=_OPENAI_CHAT_MODEL, messages=messages, temperature=0.3
        )
        content = resp.choices[0].message.content
        return content.strip() if content else ""

    def supports_embeddings(self) -> bool:
        return True

    def embed(self, texts: list[str]) -> list[list[float]]:
        trimmed = [t[:8000] for t in texts]
        resp = self._client.embeddings.create(model=_OPENAI_EMBED_MODEL, input=trimmed)
        return [item.embedding for item in resp.data]


class OllamaProvider:
    """Local backend using an Ollama server. Fully self-contained."""

    name = "ollama"

    def __init__(
        self,
        model: str,
        host: str = DEFAULT_OLLAMA_HOST,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self._client = client

    @property
    def display_name(self) -> str:
        return f"ollama:{self.model}"

    def complete(self, prompt: str, system: str | None = None) -> str:
        payload: dict[str, object] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.2},
        }
        if system:
            payload["system"] = system
        owns = self._client is None
        client = self._client or httpx.Client(timeout=180.0)
        try:
            resp = client.post(f"{self.host}/api/generate", json=payload)
            resp.raise_for_status()
            data = resp.json()
            return str(data.get("response", "")).strip()
        finally:
            if owns:
                client.close()

    def supports_embeddings(self) -> bool:
        return False

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("the Ollama backend does not provide embeddings")


def _try_openai() -> AIProvider | None:
    if not os.environ.get("OPENAI_API_KEY"):
        return None
    try:
        return OpenAIProvider()
    except Exception:
        return None


def _installed_ollama_models(
    host: str, client: httpx.Client | None = None
) -> list[str]:
    owns = client is None
    client = client or httpx.Client(timeout=5.0)
    try:
        resp = client.get(f"{host.rstrip('/')}/api/tags")
        resp.raise_for_status()
        data = resp.json()
        models = data.get("models", [])
        return [str(m.get("name", "")) for m in models if isinstance(m, dict)]
    except (httpx.HTTPError, ValueError):
        return []
    finally:
        if owns:
            client.close()


def _pick_ollama_model(installed: list[str]) -> str | None:
    override = os.environ.get("LITGAP_OLLAMA_MODEL")
    if override:
        return override
    installed_set = set(installed)
    for preferred in _OLLAMA_PREFERENCE:
        if preferred in installed_set:
            return preferred
    return installed[0] if installed else None


def _try_ollama(
    model: str | None, host: str, client: httpx.Client | None = None
) -> AIProvider | None:
    installed = _installed_ollama_models(host, client=client)
    if not installed and model is None:
        return None
    chosen = model or _pick_ollama_model(installed)
    if chosen is None:
        return None
    return OllamaProvider(chosen, host=host, client=client)


def get_provider(
    choice: str = "auto",
    model: str | None = None,
    host: str = DEFAULT_OLLAMA_HOST,
) -> AIProvider | None:
    """Select an AI backend.

    ``choice`` is one of ``"auto"``, ``"ollama"``, ``"openai"``, ``"off"``.
    ``auto`` prefers a local Ollama server (self-contained, free) and falls
    back to OpenAI if a key is set.
    """
    choice = choice.lower()
    if choice == "off":
        return None
    if choice == "openai":
        return _try_openai()
    if choice == "ollama":
        return _try_ollama(model, host)
    # auto: local first, then cloud.
    return _try_ollama(model, host) or _try_openai()


def provider_label(provider: AIProvider) -> str:
    """A human-readable label for a provider, including the Ollama model."""
    if isinstance(provider, OllamaProvider):
        return provider.display_name
    return provider.name


_SUMMARY_SYSTEM = (
    "You are a research librarian. You read project material and distill the "
    "core research idea so it can be matched against the scientific "
    "literature. You are precise and never invent details."
)


def _extract_json(raw: str) -> dict[str, object] | None:
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        parsed = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def summarize_idea(provider: AIProvider, raw_text: str) -> IdeaSummary | None:
    """Use the backend to turn raw material into a search-ready description.

    Returns ``None`` on any failure so the caller can fall back cleanly.
    """
    prompt = (
        "Below is material describing a project or research idea (it may be a "
        "README, code docstrings, or notes).\n\n"
        "Write a concise, self-contained description of the underlying "
        "research idea or experiment: what problem it tackles, the method or "
        "approach, and the domain. Then list the key technical terms.\n\n"
        "Respond with ONLY a JSON object of the form:\n"
        '{"summary": "<2-3 sentence description>", '
        '"keywords": ["term", "term", ...]}\n\n'
        "MATERIAL:\n" + raw_text[:6000]
    )
    try:
        raw = provider.complete(prompt, system=_SUMMARY_SYSTEM)
    except Exception:
        return None
    if not raw:
        return None

    parsed = _extract_json(raw)
    if parsed is not None:
        summary = parsed.get("summary")
        kw = parsed.get("keywords")
        summary_text = summary.strip() if isinstance(summary, str) else ""
        keywords: list[str] = []
        if isinstance(kw, list):
            keywords = [str(k).strip().lower() for k in kw if str(k).strip()]
        if summary_text:
            return IdeaSummary(
                text=summary_text,
                keywords=keywords or extract_keywords(summary_text),
            )

    # The model ignored the JSON instruction; fall back to using its prose,
    # stripped of any code fences, as the summary.
    cleaned = re.sub(r"```[a-zA-Z]*", "", raw).replace("```", "").strip()
    if cleaned:
        return IdeaSummary(text=cleaned, keywords=extract_keywords(cleaned))
    return None


def summarize_profile(provider: AIProvider, profile: QueryProfile) -> QueryProfile:
    """Return a new profile whose text/keywords come from an AI summary.

    If summarization fails, the original profile is returned unchanged.
    """
    summary = summarize_idea(provider, profile.text)
    if summary is None:
        return profile
    return QueryProfile(
        text=summary.text,
        title=profile.title,
        source=profile.source,
        keywords=summary.keywords or profile.keywords,
    )


def write_narrative(
    provider: AIProvider, profile: QueryProfile, report: NoveltyReport
) -> str:
    """Ask the backend to summarize novelty and gaps. "" on any failure."""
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
        return provider.complete(prompt)
    except Exception:
        return ""

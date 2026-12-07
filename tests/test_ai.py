import json

import httpx

from litgap import ai, profile
from litgap.ai import OllamaProvider


def _client(handler: object) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))  # type: ignore[arg-type]


def test_ollama_complete_parses_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/generate"
        body = json.loads(request.content)
        assert body["model"] == "llama3.2:3b"
        assert body["stream"] is False
        return httpx.Response(200, json={"response": "hello world"})

    provider = OllamaProvider("llama3.2:3b", client=_client(handler))
    assert provider.complete("hi") == "hello world"
    assert provider.supports_embeddings() is False
    assert provider.display_name == "ollama:llama3.2:3b"


def test_summarize_idea_parses_json() -> None:
    payload = {
        "response": json.dumps(
            {
                "summary": "A method for X using Y.",
                "keywords": ["Alpha", "Beta"],
            }
        )
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    provider = OllamaProvider("m", client=_client(handler))
    summary = ai.summarize_idea(provider, "messy readme text")
    assert summary is not None
    assert summary.text == "A method for X using Y."
    assert summary.keywords == ["alpha", "beta"]


def test_summarize_idea_handles_non_json_prose() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"response": "```\nJust prose about diffusion models.\n```"}
        )

    provider = OllamaProvider("m", client=_client(handler))
    summary = ai.summarize_idea(provider, "text")
    assert summary is not None
    assert "diffusion" in summary.text
    assert "```" not in summary.text


def test_summarize_profile_replaces_text() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "response": json.dumps(
                    {"summary": "clean idea", "keywords": ["one", "two"]}
                )
            },
        )

    provider = OllamaProvider("m", client=_client(handler))
    base = profile.from_text("noisy import run objects code stuff")
    enriched = ai.summarize_profile(provider, base)
    assert enriched.text == "clean idea"
    assert enriched.keywords == ["one", "two"]
    assert enriched.title == base.title


def test_get_provider_off_returns_none() -> None:
    assert ai.get_provider("off") is None


def test_try_ollama_picks_preferred_installed_model() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"models": [{"name": "gemma2:2b"}, {"name": "llama3.2:3b"}]},
        )

    client = _client(handler)
    provider = ai._try_ollama(None, ai.DEFAULT_OLLAMA_HOST, client=client)
    assert isinstance(provider, OllamaProvider)
    # llama3.2:3b outranks gemma2:2b in the preference list.
    assert provider.model == "llama3.2:3b"


def test_try_ollama_returns_none_when_server_down() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    client = _client(handler)
    assert ai._try_ollama(None, ai.DEFAULT_OLLAMA_HOST, client=client) is None

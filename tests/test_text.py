from litgap.text import content_tokens, keywords, tokenize


def test_tokenize_lowercases_and_splits() -> None:
    assert tokenize("Hello, World! GPT-4") == ["hello", "world", "gpt-4"]


def test_content_tokens_drop_stopwords_and_short() -> None:
    tokens = content_tokens("the transformer is a model for protein folding")
    assert "the" not in tokens
    assert "is" not in tokens
    assert "transformer" in tokens
    assert "protein" in tokens


def test_keywords_ranks_by_frequency() -> None:
    text = "graph graph graph neural neural network"
    result = keywords(text, limit=2)
    assert result[0] == "graph"
    assert "neural" in result

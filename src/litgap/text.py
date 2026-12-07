"""Lightweight, dependency-free text processing helpers.

These power both the query-profile keyword extraction and the lexical
similarity scorer, so litgap needs no heavy NLP dependencies.
"""

from __future__ import annotations

import re
from collections import Counter

# A compact English stopword list. Deliberately small: it only needs to
# remove the words that would otherwise dominate keyword counts.
STOPWORDS: frozenset[str] = frozenset(
    """
    a an and are as at be been being but by for from has have had he her his
    i if in into is it its itself me more most my no nor not of off on once
    only or other our out over own same she should so some such than that the
    their them then there these they this those through to too under until up
    very was we were what when where which while who whom why will with you
    your about above after again against all also am any because before below
    between both did do does doing down during each few further here how
    using used use via per within without based towards toward new approach
    method methods model models using use paper work study using results
    predict predicts predicted prediction propose proposed proposes present
    presents presented show shows shown demonstrate demonstrates provide
    provides import imports run runs running code file files object objects
    """.split()
)

_TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9+\-]{1,}")


def tokenize(text: str) -> list[str]:
    """Lowercase a string and split it into alphanumeric word tokens."""
    return [match.group(0).lower() for match in _TOKEN_RE.finditer(text)]


def content_tokens(text: str) -> list[str]:
    """Tokenize and drop stopwords and very short tokens."""
    return [tok for tok in tokenize(text) if tok not in STOPWORDS and len(tok) > 2]


def keywords(text: str, limit: int = 12) -> list[str]:
    """Extract the most frequent content words from a piece of text."""
    counts = Counter(content_tokens(text))
    return [word for word, _ in counts.most_common(limit)]

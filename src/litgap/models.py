"""Shared data models used across litgap."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class QueryProfile:
    """A normalized description of the research idea being evaluated.

    ``text`` is the free-form description used for retrieval and scoring.
    ``title`` is a short label shown in the report. ``source`` records where
    the profile came from (``"text"``, a file path, or a repo path).
    """

    text: str
    title: str = "your idea"
    source: str = "text"
    keywords: list[str] = field(default_factory=list)

    def search_query(self) -> str:
        """Build a compact query string for keyword-based search APIs."""
        if self.keywords:
            return " ".join(self.keywords)
        # Fall back to the first ~30 words of the description.
        return " ".join(self.text.split()[:30])


@dataclass
class Paper:
    """A single piece of prior work returned by a source."""

    paper_id: str
    title: str
    abstract: str = ""
    year: int | None = None
    citation_count: int = 0
    url: str = ""
    authors: list[str] = field(default_factory=list)
    concepts: list[str] = field(default_factory=list)
    source: str = ""
    tldr: str = ""
    # Populated during scoring.
    similarity: float = 0.0

    def display_authors(self, limit: int = 3) -> str:
        """Return a short, human-readable author string."""
        if not self.authors:
            return "unknown authors"
        shown = self.authors[:limit]
        suffix = " et al." if len(self.authors) > limit else ""
        return ", ".join(shown) + suffix


@dataclass
class GapTopic:
    """A topic adjacent to the idea that has little prior work (a gap)."""

    name: str
    paper_count: int
    in_query: bool


@dataclass
class NoveltyReport:
    """The full result of a novelty assessment."""

    profile: QueryProfile
    novelty_score: float
    prior_art: list[Paper]
    gaps: list[GapTopic]
    covered_topics: list[GapTopic] = field(default_factory=list)
    narrative: str = ""
    engine: str = "lexical"

    def verdict(self) -> str:
        """Map the numeric novelty score to a short qualitative label."""
        if self.novelty_score >= 75:
            return "likely novel"
        if self.novelty_score >= 45:
            return "partially novel"
        return "heavily explored"

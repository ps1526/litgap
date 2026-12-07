"""Generate SVG screenshots of litgap output for the docs.

Uses canned data so the images are deterministic and need no network.
Run with: uv run python scripts/make_screenshots.py
"""

from __future__ import annotations

from pathlib import Path

from rich.console import Console
from rich.terminal_theme import MONOKAI

from litgap import profile, report, score
from litgap.models import Paper

OUT = Path(__file__).resolve().parent.parent / "docs" / "images"


def _sample_papers() -> list[Paper]:
    return [
        Paper(
            paper_id="1",
            title="Machine learning approaches for predicting protein "
            "secondary structure from amino acid sequences",
            abstract="transformer attention amino acid sequence protein "
            "secondary structure prediction deep learning",
            year=2025,
            citation_count=0,
            url="https://openalex.org/W1",
            authors=["Ilya Melnikov", "Stepan Ponomarev"],
            source="openalex",
        ),
        Paper(
            paper_id="2",
            title="TransConv: convolution-infused transformer for protein "
            "secondary structure prediction",
            abstract="transformer convolution protein secondary structure "
            "prediction attention sequence",
            year=2025,
            citation_count=13,
            url="https://openalex.org/W2",
            authors=["Sayantan Das", "Subhayu Ghosh", "Nanda Dulal Jana"],
            source="openalex",
        ),
        Paper(
            paper_id="3",
            title="Single-sequence protein structure prediction using "
            "supervised transformer protein language models",
            abstract="transformer protein language model single sequence "
            "structure prediction",
            year=2022,
            citation_count=163,
            url="https://openalex.org/W3",
            authors=["Wenkai Wang", "Zhenling Peng", "Jianyi Yang"],
            source="semantic_scholar",
        ),
        Paper(
            paper_id="4",
            title="AttSec: protein secondary structure prediction by "
            "capturing local patterns from attention map",
            abstract="attention map protein secondary structure local "
            "patterns prediction",
            year=2023,
            citation_count=19,
            url="https://openalex.org/W4",
            authors=["You Jin Kim", "Junseok Kwon"],
            source="openalex",
        ),
    ]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    text = (
        "a transformer model that predicts protein secondary structure "
        "from amino acid sequence using attention over evolutionary profiles"
    )
    prof = profile.from_text(text, title="protein-structure-transformer")
    result = score.analyze(prof, _sample_papers())

    console = Console(record=True, width=86)
    report.render(result, console)
    console.save_svg(str(OUT / "check.svg"), title="litgap check", theme=MONOKAI)
    print(f"wrote {OUT / 'check.svg'}")


if __name__ == "__main__":
    main()

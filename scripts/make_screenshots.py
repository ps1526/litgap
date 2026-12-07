"""Generate SVG screenshots of litgap output for the docs.

Uses canned data so the images are deterministic and need no network.
Run with: uv run python scripts/make_screenshots.py
"""

from __future__ import annotations

from pathlib import Path

from rich.console import Console
from rich.panel import Panel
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


def _repo_papers() -> list[Paper]:
    return [
        Paper(
            paper_id="r1",
            title="RFdiffusion: generating novel protein backbones with "
            "denoising diffusion models",
            abstract="diffusion model protein backbone generation structure "
            "denoising de novo design",
            year=2023,
            citation_count=640,
            url="https://openalex.org/WR1",
            authors=["Joseph Watson", "David Juergens"],
            source="openalex",
        ),
        Paper(
            paper_id="r2",
            title="Diffusion probabilistic modeling of protein backbones in "
            "3D for the motif-scaffolding problem",
            abstract="diffusion probabilistic protein backbone 3D scaffolding "
            "generation",
            year=2022,
            citation_count=210,
            url="https://openalex.org/WR2",
            authors=["Brian Trippe", "Jason Yim"],
            source="semantic_scholar",
        ),
        Paper(
            paper_id="r3",
            title="Protein structure generation via folding diffusion",
            abstract="folding diffusion protein structure generation angles",
            year=2024,
            citation_count=95,
            url="https://openalex.org/WR3",
            authors=["Kevin Wu", "Kevin Yang"],
            source="openalex",
        ),
    ]


def _render_check(console: Console) -> None:
    text = (
        "a transformer model that predicts protein secondary structure "
        "from amino acid sequence using attention over evolutionary profiles"
    )
    prof = profile.from_text(text, title="protein-structure-transformer")
    result = score.analyze(prof, _sample_papers())
    report.render(result, console)


def _render_repo_ai(console: Console) -> None:
    summary = (
        "A method for de novo protein backbone design that conditions a "
        "denoising diffusion model on binding-site geometry, aiming to "
        "generate scaffolds for a target functional motif. The approach "
        "combines SE(3)-equivariant networks with classifier-free guidance."
    )
    prof = profile.from_text(summary, title="diffusion-scaffold-design")
    result = score.analyze(prof, _repo_papers())
    result.engine = "lexical + ollama:llama3.2:3b summary"
    result.narrative = (
        "This idea sits squarely within the active area of diffusion-based "
        "protein backbone generation, closely mirroring RFdiffusion and "
        "motif-scaffolding diffusion models. The core generative machinery "
        "is well explored, so novelty is unlikely to come from the diffusion "
        "model itself. The most plausible contribution is the explicit "
        "conditioning on binding-site geometry via classifier-free guidance, "
        "which the closest prior work addresses only indirectly. The most "
        "promising gap is geometry-conditioned guidance for functional motif "
        "scaffolding."
    )
    console.print(
        Panel(
            summary,
            title="Idea understood by ollama:llama3.2:3b",
            border_style="magenta",
        )
    )
    report.render(result, console)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    console = Console(record=True, width=86)
    _render_check(console)
    console.save_svg(str(OUT / "check.svg"), title="litgap check", theme=MONOKAI)
    print(f"wrote {OUT / 'check.svg'}")

    console = Console(record=True, width=86)
    _render_repo_ai(console)
    console.save_svg(
        str(OUT / "repo-ai.svg"),
        title="litgap check --repo --ai ollama",
        theme=MONOKAI,
    )
    print(f"wrote {OUT / 'repo-ai.svg'}")


if __name__ == "__main__":
    main()

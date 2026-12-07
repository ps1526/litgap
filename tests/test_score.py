from litgap import profile, score
from litgap.models import Paper


def _papers() -> list[Paper]:
    return [
        Paper(
            paper_id="1",
            title="Deep learning for protein secondary structure prediction",
            abstract="We use transformers and attention on amino acid sequences.",
        ),
        Paper(
            paper_id="2",
            title="A study of medieval trade routes",
            abstract="Economic history of spice commerce across continents.",
        ),
    ]


def test_closer_paper_ranks_first() -> None:
    p = profile.from_text(
        "transformer attention over amino acid sequences for protein structure"
    )
    report = score.analyze(p, _papers())
    assert report.prior_art[0].paper_id == "1"
    assert report.prior_art[0].similarity > report.prior_art[1].similarity


def test_no_papers_is_fully_novel() -> None:
    p = profile.from_text("an entirely unexplored idea")
    report = score.analyze(p, [])
    assert report.novelty_score == 100.0
    assert report.prior_art == []


def test_strong_overlap_lowers_novelty() -> None:
    text = "transformer attention amino acid protein secondary structure"
    p = profile.from_text(text)
    identical = [Paper(paper_id="x", title=text, abstract=text)]
    report = score.analyze(p, identical)
    assert report.novelty_score < 40


def test_gap_detection_flags_rare_terms() -> None:
    p = profile.from_text("quantum entanglement in photosynthesis chlorophyll")
    papers = [
        Paper(paper_id="1", title="photosynthesis in plants", abstract="chlorophyll"),
        Paper(paper_id="2", title="photosynthesis light", abstract="chlorophyll leaf"),
    ]
    report = score.analyze(p, papers)
    gap_names = {g.name for g in report.gaps}
    assert "quantum" in gap_names or "entanglement" in gap_names

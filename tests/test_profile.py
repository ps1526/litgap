from pathlib import Path

import pytest

from litgap import profile


def test_from_text_extracts_keywords() -> None:
    p = profile.from_text("reinforcement learning for robotic grasping")
    assert "reinforcement" in p.keywords
    assert p.source == "text"


def test_from_text_rejects_empty() -> None:
    with pytest.raises(ValueError):
        profile.from_text("   ")


def test_from_file(tmp_path: Path) -> None:
    f = tmp_path / "idea.md"
    f.write_text("# Fancy Idea\n\nA study of diffusion models for audio.")
    p = profile.from_file(f)
    assert p.title == "Fancy Idea"
    assert "diffusion" in p.keywords


def test_from_repo_reads_readme_config_and_docstrings(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("# Grasp\n\nRobotic grasping with RL.")
    (tmp_path / "pyproject.toml").write_text(
        '[project]\ndescription = "manipulation planning toolkit"\n'
    )
    (tmp_path / "mod.py").write_text('"""Compute grasp quality metrics."""\n')
    p = profile.from_repo(tmp_path)
    assert "grasping" in p.text.lower()
    assert "manipulation" in p.text.lower()
    assert "quality" in p.text.lower()


def test_from_repo_requires_directory(tmp_path: Path) -> None:
    missing = tmp_path / "nope"
    with pytest.raises(ValueError):
        profile.from_repo(missing)

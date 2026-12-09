"""Build a :class:`QueryProfile` from raw text, a file, or a code repository.

Repository mode is the interesting one: it reads the README, Python module
docstrings, and project config so you can ask "is what this repo does novel?"
without writing an abstract by hand.
"""

from __future__ import annotations

import ast
import sys
import warnings
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

from litgap.models import QueryProfile
from litgap.text import keywords

# File names that usually hold a human description of a project.
_README_NAMES = ("README.md", "README.rst", "README.txt", "README")
# Directories we never want to crawl for docstrings.
_SKIP_DIRS = frozenset(
    {".git", ".venv", "venv", "node_modules", "__pycache__", "build", "dist"}
)
_MAX_PY_FILES = 40


def from_text(
    text: str, title: str = "your idea", source: str = "text"
) -> QueryProfile:
    """Create a profile directly from a free-form description."""
    text = text.strip()
    if not text:
        raise ValueError("idea text is empty")
    return QueryProfile(text=text, title=title, source=source, keywords=keywords(text))


def from_file(path: str | Path) -> QueryProfile:
    """Create a profile from a text/markdown file."""
    p = Path(path)
    content = p.read_text(encoding="utf-8", errors="ignore")
    title = _first_heading(content) or p.stem
    return from_text(content, title=title, source=str(p))


def from_repo(path: str | Path) -> QueryProfile:
    """Create a profile by extracting a description from a code repository."""
    root = Path(path)
    if not root.is_dir():
        raise ValueError(f"not a directory: {root}")

    parts: list[str] = []

    readme = _find_readme(root)
    if readme is not None:
        parts.append(readme.read_text(encoding="utf-8", errors="ignore"))

    description = _project_description(root)
    if description:
        parts.append(description)

    docstrings = _collect_docstrings(root)
    if docstrings:
        parts.append("\n".join(docstrings))

    text = "\n\n".join(p.strip() for p in parts if p.strip())
    if not text:
        raise ValueError(
            f"could not extract any description from {root} "
            "(no README, project config description, or docstrings found)"
        )

    title = root.resolve().name
    return QueryProfile(
        text=text, title=title, source=str(root), keywords=keywords(text)
    )


def _find_readme(root: Path) -> Path | None:
    for name in _README_NAMES:
        candidate = root / name
        if candidate.is_file():
            return candidate
    return None


def _project_description(root: Path) -> str:
    """Pull a one-line description from pyproject.toml or package.json."""
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        try:
            data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
            desc = data.get("project", {}).get("description", "")
            if isinstance(desc, str) and desc:
                return desc
        except (tomllib.TOMLDecodeError, OSError):
            pass

    package_json = root / "package.json"
    if package_json.is_file():
        import json

        try:
            data = json.loads(package_json.read_text(encoding="utf-8"))
            desc = data.get("description", "")
            if isinstance(desc, str) and desc:
                return desc
        except (json.JSONDecodeError, OSError):
            pass
    return ""


def _collect_docstrings(root: Path) -> list[str]:
    """Collect module/class/function docstrings from Python files."""
    collected: list[str] = []
    count = 0
    for py in sorted(root.rglob("*.py")):
        if any(part in _SKIP_DIRS for part in py.parts):
            continue
        if count >= _MAX_PY_FILES:
            break
        count += 1
        try:
            # Other projects' source may contain things like unescaped regex
            # strings that emit SyntaxWarning at parse time; silence them so
            # they don't pollute litgap's output.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(py.read_text(encoding="utf-8", errors="ignore"))
        except (SyntaxError, OSError):
            continue
        module_doc = ast.get_docstring(tree)
        if module_doc:
            collected.append(module_doc)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                doc = ast.get_docstring(node)
                if doc:
                    collected.append(doc)
    return collected


def _first_heading(markdown: str) -> str | None:
    for line in markdown.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip()
        if stripped:
            return stripped[:80]
    return None

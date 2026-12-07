# litgap

litgap is a command-line tool that assesses how novel a research idea is by
searching free academic databases for prior work, ranking the closest related
papers, and surfacing adjacent topics that look under-explored. It helps you
figure out where your experiment overlaps with what already exists and where
the real novelty might lie, straight from your terminal.

Full documentation and screenshots: <https://ps1526.github.io/litgap>

## Installation

```bash
uv add "git+https://github.com/ps1526/litgap.git"
```

## Usage

Describe an idea as text:

```bash
litgap check --text "a transformer that predicts protein folding from sequence"
```

Read the idea from a file (for example an abstract or a notes file):

```bash
litgap check --file idea.md
```

Point it at a code repository and let litgap extract the idea from the
README, docstrings, and config files:

```bash
litgap check --repo ./my-experiment
```

Each `check` prints a novelty score (0-100), the closest prior work you would
need to cite or differentiate from, and a list of literature gaps. Useful
flags:

- `--limit N` controls how many papers are retrieved (default 25).
- `--year-from YEAR` restricts prior work to a given year onward.
- `--json` prints the full report as JSON for scripting.
- `--no-cache` bypasses the local cache for a fresh query.

Quickly look up related papers without the full analysis:

```bash
litgap search "graph neural networks for molecular property prediction"
```

Manage the local cache of fetched papers:

```bash
litgap cache info
litgap cache clear
```

### Optional: AI-assisted analysis

litgap works with no configuration using lexical similarity. When an AI backend
is available it additionally summarizes messy file/repo input into a clean
search query and writes a short novelty narrative. Pick the backend with
`--ai auto|ollama|openai|off` (default `auto`).

Fully self-contained with a local [Ollama](https://ollama.com) server (no API
key, nothing leaves your machine):

```bash
# with Ollama running and a small model pulled, e.g. `ollama pull llama3.2:3b`
litgap check --repo ./my-experiment --ai ollama
```

Or use the OpenAI API (also enables embedding-based semantic similarity):

```bash
uv add "litgap[llm] @ git+https://github.com/ps1526/litgap.git"
export OPENAI_API_KEY=sk-...
litgap check --repo ./my-experiment --ai openai
```

## Development

```bash
uv sync --extra llm
uv run pytest
uv run mypy src/
uv run ruff check
uv run ruff format --check
```

# litgap

**litgap** is a command-line tool that tells you how *novel* a research idea is.
You describe an idea or point it at a code repository, and it searches free
academic databases for prior work, ranks the closest related papers, scores how
much your idea overlaps with what already exists, and highlights the parts of
your idea that nobody seems to have worked on yet.

- **Repository:** [github.com/ps1526/litgap](https://github.com/ps1526/litgap)

## The problem it solves

Before starting an experiment or writing a paper, you have to answer a hard
question: *has someone already done this, and if not, where exactly is my
contribution?* Doing that by hand means dozens of searches across Google
Scholar, arXiv, and Semantic Scholar, then reading abstracts and keeping a
mental map of what is covered and what is missing. It is slow, and it is easy to
convince yourself an idea is novel when it is not (or to miss that the *truly*
novel piece is a detail you were treating as an afterthought).

litgap automates the first pass. In a few seconds it gives you:

1. a **novelty score** (0-100) with a plain-language verdict,
2. the **closest prior work** you would need to cite or differentiate from, and
3. a list of **literature gaps** - terms central to your idea that barely appear
   in the related work it found.

It is meant as a research companion you run repeatedly as an idea takes shape,
not a one-off.

## How it works

```mermaid
flowchart LR
  input["--text / --file / --repo"] --> prof[Query profile]
  prof --> retrieve["OpenAlex + Semantic Scholar (+ arXiv)"]
  retrieve --> cache[(SQLite cache)]
  cache --> score["TF-IDF similarity + gap analysis"]
  score --> out[Novelty score, prior art, gaps]
  prof -.->|optional LLM key| llm["embeddings + narrative"]
  llm -.-> out
```

litgap retrieves candidates from **OpenAlex** and **Semantic Scholar** (and
optionally **arXiv**), deduplicates them, and scores each paper against your idea
using a dependency-free TF-IDF cosine similarity. The novelty score is driven by
how close the single best match is. The gap analysis checks which of your idea's
key terms show up in the retrieved literature and flags the ones that do not.

Everything above works with **no API key** and **no AI model** at all.

## Self-contained AI with Ollama

The hardest input to search well is a **code repository**: extracting raw
keywords from a README and docstrings produces noisy queries that often match
nothing. litgap fixes this by asking a small language model to first read the
repo and distill it into a clean, research-style description, which it then
searches with.

Crucially, this works **fully offline and self-contained** through a local
[Ollama](https://ollama.com) server - no API key, nothing leaves your machine.
litgap auto-detects a running Ollama server and picks an installed model (it
prefers small, fast models like `llama3.2:3b` or `qwen2.5`). It will also write
a short novelty narrative locally.

```bash
# fully local: summarize the repo and assess it, no API key needed
litgap check --repo ./my-experiment --ai ollama
```

![litgap repo mode with local Ollama](images/repo-ai.svg)

The magenta panel shows exactly what the model understood your repo to be - the
query litgap actually searched with. You can pick the model with `--ai-model`
(for example `--ai-model qwen2.5:7b`), or set `LITGAP_OLLAMA_MODEL`.

litgap can also use the OpenAI API instead (`--ai openai`, needs the `llm`
extra and `OPENAI_API_KEY`), which additionally enables embedding-based
semantic similarity. The default `--ai auto` prefers local Ollama and falls
back to OpenAI if a key is set. Pass `--ai off` to disable AI entirely.

## Installation

litgap is a Python tool managed with [uv](https://docs.astral.sh/uv/):

```bash
uv add "git+https://github.com/ps1526/litgap.git"
```

For the optional LLM-powered analysis:

```bash
uv add "litgap[llm] @ git+https://github.com/ps1526/litgap.git"
export OPENAI_API_KEY=sk-...
```

## Usage

Assess an idea given as text:

```bash
litgap check --text "a transformer model that predicts protein secondary \
structure from amino acid sequence using attention over evolutionary profiles"
```

This produces a report like the following (novelty score, the closest existing
papers, the gaps, and the well-explored themes):

![litgap check output](images/check.svg)

Notice that litgap flags **evolutionary** and **profiles** as gaps: the broad
idea (transformers for protein secondary structure) is well explored, but the
specific twist of attending over evolutionary profiles is where the novelty
most plausibly lies.

### Other inputs

Read the idea from a file (an abstract, a notes file, a draft):

```bash
litgap check --file idea.md
```

Point litgap at a code repository and let it extract the idea from the README,
Python docstrings, and project config (with a local model summarizing it, if
one is available):

```bash
litgap check --repo ./my-experiment
```

### Useful flags

| Flag | Meaning |
| --- | --- |
| `--limit N` | Papers to retrieve per source (default 25). |
| `--year-from YEAR` | Only consider work from `YEAR` onward. |
| `--arxiv` | Also search arXiv preprints. |
| `--ai BACKEND` | AI backend: `auto` (default), `ollama`, `openai`, or `off`. |
| `--ai-model NAME` | Override the Ollama model (e.g. `qwen2.5:7b`). |
| `--no-summarize` | Skip AI summarization of file/repo input. |
| `--json` | Emit the full report as JSON for scripting. |
| `--no-cache` | Bypass the local cache for a fresh query. |

### Quick related-paper lookup

```bash
litgap search "graph neural networks for molecular property prediction"
```

### Managing the cache

litgap caches API responses under `~/.cache/litgap/` so repeat runs are fast and
gentle on the public APIs.

```bash
litgap cache info
litgap cache clear
```

## Data sources

- [OpenAlex](https://openalex.org) - keyless, broad coverage, topic concepts.
- [Semantic Scholar](https://www.semanticscholar.org) - relevance search and
  TL;DR summaries.
- [arXiv](https://arxiv.org) - recent preprints (optional).

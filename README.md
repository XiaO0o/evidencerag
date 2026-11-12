# EvidenceRAG

Question answering over English scientific papers, with citations that can be checked against the source text and a retrieval pipeline whose quality is measured.

**Goal.** A user picks one paper from a fixed corpus and asks a question about it. The system retrieves the relevant paragraphs from that paper, generates an answer grounded in them, cites the paragraphs it used, and says so when the evidence is insufficient. Retrieval and answers are evaluated against the human annotations in [QASPER](https://arxiv.org/abs/2105.03011).

> **Status: work in progress, week 1 of 8.** Only the rows marked *Implemented* below exist in this repository. There are no evaluation results yet; numbers will be added here only once they can be traced to a recorded experiment.

## Status

| Area | Status | Milestone |
| --- | --- | --- |
| Project skeleton: package layout, lint, tests, CI | Implemented | Week 1 |
| QASPER v0.3 download with SHA-256 verification, data source notes | Implemented | Week 1 |
| Dataset statistics (`docs/qasper_stats.md`) and their interpretation in the data notes | Implemented | Week 1 |
| Paper processing: stable paragraph IDs, corpus stored apart from annotations | Implemented | Week 1 |
| BM25 baseline retrieval over a single paper (not yet evaluated) | Implemented | Week 1 |
| Evidence mapping, fixed dev set, retrieval evaluation (Hit@5, Evidence Recall@5) | Planned | Week 2 |
| Dense retrieval, rank fusion, reranking, comparison experiments | Planned | Week 3 |
| Answers with citations, insufficient-evidence handling, API | Planned | Week 4 |
| PostgreSQL/pgvector storage, query logging, error handling | Planned | Week 5 |
| Web UI, Docker startup | Planned | Week 6 |
| Held-out evaluation, manual citation review, error analysis | Planned | Week 7 |

Not planned for the first version: arbitrary PDF upload, OCR, cross-paper synthesis, multi-agent workflows, model fine-tuning.

## Development setup

Requires Python 3.14 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Run the same checks as CI:

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest
```

The `python -m` prefix makes sure the tools installed in `.venv` are used. Without it, a shell that already knows a global `ruff` or `pytest` (for example from Anaconda) can keep running that one, and `pytest` then fails with `ModuleNotFoundError: No module named 'evidencerag'`.

## Data

Download QASPER v0.3 from the official source and verify it:

```bash
python scripts/download_qasper.py
```

Source, version, license and checksums are recorded in [docs/data_notes.md](docs/data_notes.md).

Recompute the dataset statistics in [docs/qasper_stats.md](docs/qasper_stats.md):

```bash
python scripts/qasper_stats.py
```

Build the retrievable corpus and, separately, the annotations (written to `data/processed/`):

```bash
python scripts/process_qasper.py
```

## Search

Search one paper with the BM25 baseline:

```bash
python scripts/search.py 1909.00694 "What is the seed lexicon?"
```

Design decisions and known limitations are in [docs/retrieval_notes.md](docs/retrieval_notes.md). Retrieval quality has not been measured yet.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/evidencerag/` | Library code, importable as `evidencerag` |
| `scripts/` | Command-line entry points that call the library |
| `tests/` | pytest tests |
| `docs/data_notes.md` | Where the data comes from, what it looks like, and what the statistics imply |
| `docs/qasper_stats.md` | Generated statistics tables |
| `docs/qasper_processing.md` | Generated counts of the processed corpus and annotations |
| `docs/retrieval_notes.md` | Retrieval design decisions, verification and limitations |
| `docs/weekly/` | Weekly log: what was done, what was found, what is next |
| `data/` | Local data files; git-ignored, never committed |
| `.github/workflows/ci.yml` | Lint and tests on every pull request and every push to `main` |

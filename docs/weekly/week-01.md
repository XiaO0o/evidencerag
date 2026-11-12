# Week 1

## Done

- Set up the project skeleton: `src/` package layout, `pyproject.toml`, ruff and pytest configuration, GitHub Actions CI.
- Went through the full workflow once: Issue #1, task branch, five commits, PR #2, green CI, merge.
- Pinned the data source: QASPER v0.3 official archives, downloaded and verified by SHA-256 (`scripts/download_qasper.py`, `docs/data_notes.md`).
- Read two training papers in full against their arXiv versions and recorded the observations in `docs/data_notes.md`.
- Wrote the statistics script; all published split sizes reproduce and no paper is shared between splits (`docs/qasper_stats.md`).
- Wrote initial positions on figure/table evidence and on merging annotators, with reasons and rejected alternatives (`docs/data_notes.md`).
- Fixed the evaluation rules before any retrieval result exists: text-evidence-only scoring with excluded questions reported, best-of-annotators, a three-way unanswerable rule, and the roles of train, dev and test.
- Processed train and dev into a corpus with stable paragraph IDs and separate annotation files (`scripts/process_qasper.py`, `docs/qasper_processing.md`).
- Implemented BM25 retrieval over a single paper with a command-line search script; checked against an independent implementation (`docs/retrieval_notes.md`).

## Findings

- A passing command is only evidence if it ran the intended tool. The first `ruff format --check .` reported success, but it was Anaconda's older ruff (it counted 2 files; the project's ruff counts 4).
- Paragraph text is not a usable identifier: one paper has 16 empty paragraphs out of 72, left behind where equations and tables were removed.
- Two papers, two different treatments of math (`$...$` LaTeX versus `INLINEFORM` placeholders) and of section hierarchy (kept with ` ::: ` versus flattened). Anything learned from one paper has to be counted over the whole dataset before relying on it.
- A third of the questions in one paper need a table to answer, and the data holds only table captions.
- Every text evidence entry that matches no paragraph is a section name (147 in train, 129 in dev). The first version of the script filed them under "not found"; looking at what they were turned an unexplained 4-5% into a clean rule.
- Train and dev are annotated very differently: 96.8% of train questions have one answer, 74.0% of dev questions have two or three.
- Where two annotators both give text evidence, they pick exactly the same paragraphs only about half the time, and in a quarter of dev questions they share none. This rules out merging their evidence by union or intersection.
- Two independent pieces of code agree: the processing script and the statistics script both find 2,098 scorable questions in train and 888 in dev, and no evidence entry is left unclassified.
- First look at BM25 output on two known questions: the annotated paragraph was ranked 4th for one and missing from the top 5 for the other, where one-line paragraphs and the abstract ranked above it. Two examples prove nothing about quality, but they show what to measure.

## Blockers

- `pytest` failed with `ModuleNotFoundError: No module named 'evidencerag'` right after `pip install -e ".[dev]"`. Cause: zsh had remembered Anaconda's global `pytest` (9.0.3) before the one in `.venv` (9.2.0) existed, so the test ran under an interpreter where the package was not installed. The version number and the `/opt/anaconda3/` path in the output gave it away. Fixed locally with `rehash`; the README now uses `python -m ruff` and `python -m pytest` so the problem cannot occur.

## Next

- Week 2: evidence mapping is done; build the retrieval evaluation (Hit@5, Evidence Recall@5) on train under the fixed rules and get the first BM25 numbers.

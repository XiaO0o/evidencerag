# Week 1

## Done

- Set up the project skeleton: `src/` package layout, `pyproject.toml`, ruff and pytest configuration, GitHub Actions CI.
- Went through the full workflow once: Issue #1, task branch, five commits, PR #2, green CI, merge.
- Pinned the data source: QASPER v0.3 official archives, downloaded and verified by SHA-256 (`scripts/download_qasper.py`, `docs/data_notes.md`).
- Read two training papers in full against their arXiv versions and recorded the observations in `docs/data_notes.md`.

## Findings

- A passing command is only evidence if it ran the intended tool. The first `ruff format --check .` reported success, but it was Anaconda's older ruff (it counted 2 files; the project's ruff counts 4).
- Paragraph text is not a usable identifier: one paper has 16 empty paragraphs out of 72, left behind where equations and tables were removed.
- Two papers, two different treatments of math (`$...$` LaTeX versus `INLINEFORM` placeholders) and of section hierarchy (kept with ` ::: ` versus flattened). Anything learned from one paper has to be counted over the whole dataset before relying on it.
- A third of the questions in one paper need a table to answer, and the data holds only table captions.

## Blockers

- `pytest` failed with `ModuleNotFoundError: No module named 'evidencerag'` right after `pip install -e ".[dev]"`. Cause: zsh had remembered Anaconda's global `pytest` (9.0.3) before the one in `.venv` (9.2.0) existed, so the test ran under an interpreter where the package was not installed. The version number and the `/opt/anaconda3/` path in the output gave it away. Fixed locally with `rehash`; the README now uses `python -m ruff` and `python -m pytest` so the problem cannot occur.

## Next

- Compute dataset statistics and add them to `docs/data_notes.md`.

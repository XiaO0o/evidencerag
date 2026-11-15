# Experiments

One folder per experiment, named `<date it was set up>_<short name>`.

| File | Written by | Contents |
| --- | --- | --- |
| `config.json` | hand | What to run: split, retrieval method with every parameter, cut-offs, bootstrap settings |
| `results.json` | `scripts/evaluate_retrieval.py` | Metrics with intervals and counts. Depends only on code, data and config |
| `run.json` | `scripts/evaluate_retrieval.py` | Git commit, data checksums, start time, speed |

All experiments are summarised in [docs/results.md](../docs/results.md).

## Rules

1. **Commit the code before running.** `run.json` stores the git commit; with uncommitted code changes the record points at code that is not what ran, and is marked as such.
2. **A recorded experiment is never overwritten.** To try something else, make a new folder with a new `config.json`.
3. **Every number shown elsewhere comes from here.** README and notes quote `results.json`; nothing is typed in from a terminal.
4. **Only train and dev.** The test split is used once, at the end.

## Commands

Run and record:

```bash
python scripts/evaluate_retrieval.py experiments/2026-11-15_bm25-baseline
```

Re-run a recorded experiment and check that the numbers are the same (writes nothing):

```bash
python scripts/evaluate_retrieval.py experiments/2026-11-15_bm25-baseline --verify
```

Rebuild the summary table:

```bash
python scripts/summarise_results.py
```

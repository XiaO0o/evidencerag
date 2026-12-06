# Experiments

One folder per experiment, named `<date it was set up>_<short name>`.

| File | Written by | Contents |
| --- | --- | --- |
| `config.json` | hand | What to run: split, retrieval method with every parameter, cut-offs, bootstrap settings. Optionally `compare_with`, a recorded experiment to compare with on the same questions, and `prediction`, written before the run. On dev, `confirms`: the recorded train experiment it repeats unchanged |
| `results.json` | `scripts/evaluate_retrieval.py` | Metrics with intervals and counts. Depends only on code, data and config |
| `run.json` | `scripts/evaluate_retrieval.py` | Git commit, data checksums, start time, speed |
| `error_analysis.json`, `error_analysis.md` | `scripts/analyse_errors.py` | Optional. Where the misses are ranked, how they differ from hits, which misses were sampled for reading |
| `disagreements.json`, `disagreements.md` | `scripts/sample_disagreements.py` | Optional. Where two methods disagree, a fixed sample of those questions, and the counts of any labels in `disagreement_labels.json` |
| `disagreement_labels.json` | hand | Optional. Why the method that missed did so, for each sampled disagreement |
| `outcomes.json`, `outcomes.md` | `scripts/fusion_outcomes.py` | Optional, in a fusion experiment or a reranking of one. How many questions it gets in each outcome group of the fused components |
| `error_labels.json` | hand | Optional. A category and a note for each sampled miss, with who labelled them and whether the author reviewed them |
| `rank_changes.json`, `rank_changes.md` | `scripts/track_ranks.py` | Optional, in an experiment with labels. Where the evidence is ranked in each later experiment, and how the labelled misses moved |

All experiments are summarised in [docs/results.md](../docs/results.md).

## Rules

1. **Commit the code before running.** `run.json` stores the git commit; with uncommitted code changes the record points at code that is not what ran, and is marked as such.
2. **A recorded experiment is never overwritten.** To try something else, make a new folder with a new `config.json`.
3. **Every number shown elsewhere comes from here.** README and notes quote `results.json`; nothing is typed in from a terminal.
4. **Only train and dev.** The test split is used once, at the end.
5. **Write the prediction before the run.** Put it in `config.json` and commit the config before running, so the history shows it came first.
6. **Dev only repeats train.** A dev experiment names in `confirms` the recorded train experiment it repeats. The runner refuses it if any setting differs or if its `compare_with` does not mirror the train one.

## Commands

Run and record:

```bash
python scripts/evaluate_retrieval.py experiments/2026-11-15_bm25-baseline
```

For a dense retrieval experiment, embed the split's paragraphs first (stored under `data/embeddings/`, not committed):

```bash
python scripts/build_embeddings.py experiments/2026-11-17_dense-qwen3
```

Re-run a recorded experiment and check that the numbers are the same (writes nothing):

```bash
python scripts/evaluate_retrieval.py experiments/2026-11-15_bm25-baseline --verify
```

Rebuild the summary table:

```bash
python scripts/summarise_results.py
```

Analyse the misses of a recorded experiment (stops if it does not reproduce the recorded number of misses):

```bash
python scripts/analyse_errors.py experiments/2026-11-15_bm25-baseline
```

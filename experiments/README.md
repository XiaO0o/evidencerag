# Experiments

One folder per experiment, named `<date it was set up>_<short name>`.

| File | Written by | Contents |
| --- | --- | --- |
| `config.json` | hand | What to run: split, retrieval method with every parameter, cut-offs, bootstrap settings. Optionally `compare_with`, a recorded experiment to compare with on the same questions, and `prediction`, written before the run. On dev, `confirms`: the recorded train experiment it repeats unchanged. An answer experiment names instead its contexts (a recorded retrieval experiment and how many of its first paragraphs, `k`, optionally with `"annotated_first": true` to move every annotated evidence paragraph to the top of the ranking) and its answerer. It may name a `sample` of papers from `samples/`. One whose answerer calls the Claude API sets `budget_usd`, the most it may spend |
| `results.json` | `scripts/evaluate_retrieval.py`, `scripts/evaluate_answers.py` | Metrics with intervals and counts; for generated answers also the kinds of reply, tokens and cost. Depends only on code, data, config and, for generated answers, the stored responses |
| `run.json` | `scripts/evaluate_retrieval.py`, `scripts/evaluate_answers.py` | Git commit, data checksums, start time, speed; for generated answers, the batches the responses came from |
| `official_check.json` | `scripts/check_official_scores.py` | Optional, in an answer experiment. The official QASPER evaluator's numbers for the same predictions, next to ours, and whether they agree |
| `comparison_by_group.json` | `scripts/compare_answer_groups.py` | Optional, in an answer experiment with `compare_with`. The paired comparison within the groups of the compared run's questions, and what each group adds to the difference |
| `error_analysis.json`, `error_analysis.md` | `scripts/analyse_errors.py` | Optional. Where the misses are ranked, how they differ from hits, which misses were sampled for reading |
| `disagreements.json`, `disagreements.md` | `scripts/sample_disagreements.py` | Optional. Where two methods disagree, a fixed sample of those questions, and the counts of any labels in `disagreement_labels.json` |
| `disagreement_labels.json` | hand | Optional. Why the method that missed did so, for each sampled disagreement |
| `outcomes.json`, `outcomes.md` | `scripts/fusion_outcomes.py` | Optional, in a fusion experiment or a reranking of one. How many questions it gets in each outcome group of the fused components |
| `answer_errors.json`, `answer_errors.md` | `scripts/sample_answer_errors.py` | Optional, in an answer experiment. How its misses split, a fixed sample of them for reading, and the counts of any labels in `answer_error_labels.json` |
| `answer_error_labels.json` | hand | Optional. A category and a note for each sampled miss of an answer experiment, with who labelled them and whether the author reviewed them |
| `error_labels.json` | hand | Optional. A category and a note for each sampled miss, with who labelled them and whether the author reviewed them |
| `rank_changes.json`, `rank_changes.md` | `scripts/track_ranks.py` | Optional, in an experiment with labels. Where the evidence is ranked in each later experiment, and how the labelled misses moved |

All experiments are summarised in [docs/results.md](../docs/results.md).

`samples/` holds fixed samples of papers, drawn once by `scripts/draw_sample.py` and never replaced. Answer settings are compared on a sample before one run on the whole split.

The responses of the Claude API are stored with their requests under `data/responses/`, and the batches sent under `data/batches/`. Both quote paper text and are not committed. Scoring reads only the stored responses, so it is free and gives the same answers every time.

## Rules

1. **Commit the code before running.** `run.json` stores the git commit; with uncommitted code changes the record points at code that is not what ran, and is marked as such.
2. **A recorded experiment is never overwritten.** To try something else, make a new folder with a new `config.json`.
3. **Every number shown elsewhere comes from here.** README and notes quote `results.json`; nothing is typed in from a terminal.
4. **Only train and dev.** The test split is used once, at the end.
5. **Write the prediction before the run.** Put it in `config.json` and commit the config before running, so the history shows it came first.
6. **Dev only repeats train.** A dev experiment names in `confirms` the recorded train experiment it repeats. The runner refuses it if any setting differs or if its `compare_with` does not mirror the train one. Answer experiments run on train only, until a fixed answer configuration is confirmed on dev.
7. **A paid run is estimated, and confirmed by the author, before anything is sent.** `scripts/generate_answers.py` estimates the cost and sends nothing without `--yes`, or if the estimate and what the experiment has already spent exceed its `budget_usd`.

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

Answer experiments read contexts: the first paragraphs a recorded retrieval experiment ranks for every question of its split, built once and checked against that experiment's recorded rankings (stored under `data/contexts/`, not committed):

```bash
python scripts/build_contexts.py experiments/2026-12-05_rerank-qwen3
```

Run and record an answer experiment, re-run it to check, and score its predictions with the official QASPER evaluator (per-question predictions go to `data/experiments/<id>/`, not committed):

```bash
python scripts/evaluate_answers.py experiments/2026-12-05_answers-refuse
python scripts/evaluate_answers.py experiments/2026-12-05_answers-refuse --verify
python scripts/check_official_scores.py experiments/2026-12-05_answers-refuse
```

Draw a fixed sample of papers once (committed under `experiments/samples/`):

```bash
python scripts/draw_sample.py --split train --papers 100 --seed 0 --name train-100-papers
```

An answer experiment whose answerer is Claude needs its responses first. Without `--yes` the script only estimates the cost. `--pilot 20 --direct` sends 20 questions one at a time; otherwise the requests go as one batch at half price, usually done within an hour. If the script is stopped while it waits, running it again collects the batch. It needs the Anthropic SDK (`python -m pip install -e ".[claude]"`) and credentials from `ant auth login`:

```bash
python scripts/generate_answers.py experiments/2026-12-06_answers-opus-v1-sample
python scripts/generate_answers.py experiments/2026-12-06_answers-opus-v1-sample --pilot 20 --direct --yes
python scripts/generate_answers.py experiments/2026-12-06_answers-opus-v1-sample --yes
```

It is then run, verified and checked like any answer experiment, from the stored responses. For an experiment on a sample, the official evaluator is given only the sample's papers.

Pair a recorded answer experiment with the run it is compared with, within the groups of that run's questions (stops if either run's stored predictions do not give its record):

```bash
python scripts/compare_answer_groups.py experiments/2026-12-06_answers-opus-v1-k10-sample
```

Draw misses of a recorded answer experiment for reading, and count their labels once `answer_error_labels.json` exists (stops if the stored predictions do not give the recorded results; the sample with paper text goes to `data/experiments/<id>/`, not committed):

```bash
python scripts/sample_answer_errors.py experiments/2026-12-06_answers-opus-v1-sample
```

Analyse the misses of a recorded experiment (stops if it does not reproduce the recorded number of misses):

```bash
python scripts/analyse_errors.py experiments/2026-11-15_bm25-baseline
```

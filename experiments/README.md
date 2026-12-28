# Experiments

One folder per experiment, named `<date it was set up>_<short name>`.

| File | Written by | Contents |
| --- | --- | --- |
| `config.json` | hand | What to run: split, retrieval method with every parameter, cut-offs, bootstrap settings. Optionally `compare_with`, a recorded experiment to compare with on the same questions, and `prediction`, written before the run. On dev, `confirms`: the recorded train experiment it repeats unchanged; on test, the recorded dev experiment it repeats unchanged. An answer experiment names instead its contexts (a recorded retrieval experiment and how many of its first paragraphs, `k`, optionally with `"annotated_first": true` to move every annotated evidence paragraph to the top of the ranking) and its answerer. It may name a `sample` of papers from `samples/`. One whose answerer calls the Claude API sets `budget_usd`, the most it may spend. The experiment of the LangChain agent names a sample, the file with the agent's `answers`, and in `compare_with` several answer experiments |
| `results.json` | `scripts/evaluate_retrieval.py`, `scripts/evaluate_answers.py` | Metrics with intervals and counts; for generated answers also the kinds of reply, tokens and cost. A dev answer experiment with `compare_with` also records each metric's outcome on dev (`outcome_on_dev`): confirmed, reversed or not resolved. Depends only on code, data, config and, for generated answers, the stored responses. For the agent, `scripts/compare_agent.py` writes it, with the paired comparisons |
| `run.json` | `scripts/evaluate_retrieval.py`, `scripts/evaluate_answers.py` | Git commit, data checksums, start time, speed; for generated answers, the batches the responses came from |
| `official_check.json` | `scripts/check_official_scores.py` | Optional, in an answer experiment. The official QASPER evaluator's numbers for the same predictions, next to ours, and whether they agree |
| `comparison_by_group.json` | `scripts/compare_answer_groups.py` | Optional, in an answer experiment with `compare_with`. The paired comparison within the groups of the compared run's questions, and what each group adds to the difference |
| `ask_check.json` | `scripts/check_ask.py` | Optional, in an answer experiment whose answerer is Claude. 20 of its questions asked through `POST /ask` with the Claude API off: whether each reply gives the recorded paragraphs, request, answer, citations and outcome, at no cost, and whether its row in the query log says what the reply said. IDs, outcomes and times only, the IDs of the log rows, the database the papers came from, and the devices and platform that ran the retriever's models. With `--device`, such as the CPU of a container, it is named for the device: `ask_check_cpu.json` |
| `contexts_comparison.json` | `scripts/compare_contexts.py` | Optional, in the answer experiment the API serves. Retrieval from the database for the train questions of a fixed sample, by default the 291 of `samples/train-100-papers.json`, against the stored contexts: how many get the first k paragraphs in the same order, the same paragraphs in another order, or other paragraphs, each question that differs with the first rank that differs, and the retrieval times. IDs and counts only, and the devices and platform that ran the models. With `--device`, it is named for the device: `contexts_comparison_cpu.json` |
| `db_check.json` | `scripts/check_db.py` | Optional, in the answer experiment the API serves. The database against the files it was loaded from (every paragraph and vector), and the recorded rankings of the retrieval experiments within the setting ranked again from the database. Each difference is listed with its explanation. IDs, scores and counts only |
| `ask_live_check.json` | `scripts/check_ask.py --live --yes` | Optional and paid, in an answer experiment whose answerer is Claude. Two new questions asked twice through `POST /ask`: the first time sent to the Claude API (outcome, cited and given paragraph IDs, tokens, cost), the second answered from storage at no cost. No answers |
| `error_analysis.json`, `error_analysis.md` | `scripts/analyse_errors.py` | Optional. Where the misses are ranked, how they differ from hits, which misses were sampled for reading |
| `disagreements.json`, `disagreements.md` | `scripts/sample_disagreements.py` | Optional. Where two methods disagree, a fixed sample of those questions, and the counts of any labels in `disagreement_labels.json` |
| `disagreement_labels.json` | hand | Optional. Why the method that missed did so, for each sampled disagreement |
| `outcomes.json`, `outcomes.md` | `scripts/fusion_outcomes.py` | Optional, in a fusion experiment or a reranking of one. How many questions it gets in each outcome group of the fused components |
| `answer_errors.json`, `answer_errors.md` | `scripts/sample_answer_errors.py` | Optional, in an answer experiment. How its misses split, a fixed sample of them for reading, and the counts of any labels in `answer_error_labels.json` |
| `answer_error_labels.json` | hand | Optional. A category and a note for each sampled miss of an answer experiment, with who labelled them and whether the author reviewed them. A label the author changed keeps Claude's category in `claude_category` |
| `citation_review.json`, `citation_review.md` | `scripts/sample_citations.py` | Optional, in an answer experiment whose answerer is Claude. A fixed sample of its answered questions for the author to judge, what each label means, and the counts of the labels in `citation_labels.json` against the metrics. IDs and scores only |
| `citation_labels.json` | the author, through `scripts/sample_citations.py --labels-from` | Optional. For each sampled answer, a label for each citation (S, P or N) and one for the answer (R, P or W), with an optional note |
| `error_labels.json` | hand | Optional. A category and a note for each sampled miss, with who labelled them and whether the author reviewed them |
| `labels.json` | the author in LangSmith, through `scripts/label_answers.py` | In the folder of a judge, which is no experiment and has no `config.json`. For 20 sampled answers of the agent, whether each is correct, with the rule and how they were drawn. IDs and labels only |
| `<judge>.json` | `scripts/judge_answers.py --labels` | In the folder of a judge. How often this version of it says the same as `labels.json`, on which answers they differ, what it is told, the Git commit and what its judgments cost |
| `judged.json` | `scripts/judge_answers.py --experiment` | Optional, in an experiment of the agent. The same answers compared once more, by how many are correct in the eyes of a judge: the share of each flow, the paired differences with their intervals, what the judge is told, the Git commit and what the judgments cost |
| `rank_changes.json`, `rank_changes.md` | `scripts/track_ranks.py` | Optional, in an experiment with labels. Where the evidence is ranked in each later experiment, and how the labelled misses moved |

All experiments are summarised in [docs/results.md](../docs/results.md).

`samples/` holds fixed samples of papers, drawn once by `scripts/draw_sample.py` and never replaced. Answer settings are compared on a sample before one run on the whole split. `train-31-open-papers.json` was drawn in another way, which its `method` says: its papers are under CC BY or CC0, and the LangChain agent is compared with the fixed flow on them.

The responses of the Claude API are stored with their requests under `data/responses/`, and the batches sent under `data/batches/`. Both quote paper text and are not committed. Scoring reads only the stored responses, so it is free and gives the same answers every time. The API's responses to new questions are stored apart, under `data/responses-ask/`, and are not committed either.

The API reads the papers and paragraph vectors of train and dev from PostgreSQL, loaded from the processed corpus and `data/embeddings/` by `scripts/load_db.py`. The experiments still read the files, and the database is checked against them (`db_check.json`). The API also logs every question it is asked in the same database, in the `queries` table, which is not committed either; the checks of the API write rows there too, and `ask_check.json` gives the IDs of its own. For the web page, the database also holds the papers' titles and the QASPER questions of train, without their answers or evidence; the annotations stay in the files. In Docker, the same database runs in a container, loaded from this computer's `data/` by the `load` service ([docs/usage.md](../docs/usage.md#docker)).

## Rules

1. **Commit the code before running.** `run.json` stores the git commit; with uncommitted code changes the record points at code that is not what ran, and is marked as such. The checks and the database loads store it too. In a Docker image, which holds no `.git`, they store the commit the image was built from.
2. **A recorded experiment is never overwritten.** To try something else, make a new folder with a new `config.json`.
3. **Every number shown elsewhere comes from here.** README and notes quote `results.json`; nothing is typed in from a terminal.
4. **Test is used once.** A test experiment names in `confirms` the recorded dev confirmation it repeats, unchanged, and the runners refuse it if another recorded test experiment repeats the same one. Test was used on 2026-12-17, for the final run of the configuration confirmed on dev, and nothing is chosen because of it.
5. **Write the prediction before the run.** Put it in `config.json` and commit the config before running, so the history shows it came first.
6. **Dev only repeats train.** A dev experiment names in `confirms` the recorded train experiment it repeats. The runner refuses it if any setting differs or if its `compare_with` does not mirror the train one. A dev answer experiment repeats an answer experiment run on all of train, not on a sample, and reads its contexts from the dev retrieval experiment that confirms the train one's. `scripts/generate_answers.py` refuses it before any estimate if anything differs.
7. **A paid run is estimated, and confirmed by the author, before anything is sent.** `scripts/generate_answers.py` estimates the cost and sends nothing without `--yes`, or if the estimate and what the experiment has already spent exceed its `budget_usd`. The live check of the API, `scripts/check_ask.py --live`, shows what it would send and sends nothing without `--yes`, within a budget of $0.10.

## Commands

Run and record:

```bash
python scripts/evaluate_retrieval.py experiments/2026-11-15_bm25-baseline
```

For a dense retrieval experiment, embed the split's paragraphs first (stored under `data/embeddings/`, not committed). An experiment whose retriever holds one dense component, such as a reranked fusion, works too:

```bash
python scripts/build_embeddings.py experiments/2026-11-17_dense-qwen3
```

The final run on test processed test first, once, then embedded it with the dense component of the test retrieval experiment:

```bash
python scripts/process_qasper.py --include-test
python scripts/build_embeddings.py experiments/2026-12-17_test-rerank-qwen3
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

Load the papers and paragraph vectors the API reads into PostgreSQL, from the processed corpus and the embedding store of the experiment's retriever, then check the database against those files and against the recorded rankings (no Claude API; about a minute and a half). Run again on a database loaded before, the load adds what the schema has gained since, such as the query log, the papers' titles and the questions of train, and changes no load. Install the extras first, `python -m pip install -e ".[api,db,dense,claude]"`:

```bash
python scripts/load_db.py experiments/2026-12-11_answers-opus-v1-k10
python scripts/check_db.py experiments/2026-12-11_answers-opus-v1-k10
```

Check `POST /ask` against a recorded answer experiment whose answerer is Claude, with the papers from the database. Offline, 20 of its questions must get exactly the recorded answers, at no cost, and one row each in the query log that says what the reply said. `--live` shows the paid check of two new questions, and `--live --yes` sends it:

```bash
python scripts/check_ask.py experiments/2026-12-11_answers-opus-v1-k10
python scripts/check_ask.py experiments/2026-12-11_answers-opus-v1-k10 --live
python scripts/check_ask.py experiments/2026-12-11_answers-opus-v1-k10 --live --yes
```

Compare retrieval from the database with the stored contexts, for the train questions of the fixed sample (no Claude API, no query log). `--device cpu` runs the retriever's models on the CPU, against the same recorded paragraph vectors, and names the record for it; `check_ask.py` takes `--device` too. In Docker, both run in a container of the image, with the API stopped ([docs/usage.md](../docs/usage.md#docker)):

```bash
python scripts/compare_contexts.py experiments/2026-12-11_answers-opus-v1-k10
python scripts/compare_contexts.py experiments/2026-12-11_answers-opus-v1-k10 --device cpu
```

Draw misses of a recorded answer experiment for reading, and count their labels once `answer_error_labels.json` exists (stops if the stored predictions do not give the recorded results; the sample with paper text goes to `data/experiments/<id>/`, not committed):

```bash
python scripts/sample_answer_errors.py experiments/2026-12-06_answers-opus-v1-sample
```

Draw answered questions of a recorded answer experiment for the author to judge, then count the author's labels from the filled-in lines. The reading file, which quotes paper text, and the lines to fill in go to `data/experiments/<id>/`, not committed; the lines are written once and never overwritten:

```bash
python scripts/sample_citations.py experiments/2026-12-17_test-answers-opus-v1-k10
python scripts/sample_citations.py experiments/2026-12-17_test-answers-opus-v1-k10 --labels-from data/experiments/2026-12-17_test-answers-opus-v1-k10/citation_labels.txt
```

Analyse the misses of a recorded experiment (stops if it does not reproduce the recorded number of misses):

```bash
python scripts/analyse_errors.py experiments/2026-11-15_bm25-baseline
```

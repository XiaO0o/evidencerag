# EvidenceRAG

Question answering over English scientific papers, with citations that can be checked against the source text and a retrieval pipeline whose quality is measured.

**Goal.** A user picks one paper from a fixed corpus and asks a question about it. The system retrieves the relevant paragraphs from that paper, generates an answer grounded in them, cites the paragraphs it used, and says so when the evidence is insufficient. Retrieval and answers are evaluated against the human annotations in [QASPER](https://arxiv.org/abs/2105.03011).

> **Status: work in progress, week 4 of 8.** Only the rows marked *Implemented* below exist in this repository. The results so far are retrieval results on the training and dev splits, and two answer floors that need no model, on the training split. Every number on this page comes from a recorded experiment in [`experiments/`](experiments/).

## Status

| Area | Status | Milestone |
| --- | --- | --- |
| Project skeleton: package layout, lint, tests, CI | Implemented | Week 1 |
| QASPER v0.3 download with SHA-256 verification, data source notes | Implemented | Week 1 |
| Dataset statistics (`docs/qasper_stats.md`) and their interpretation in the data notes | Implemented | Week 1 |
| Paper processing: stable paragraph IDs, corpus stored apart from annotations | Implemented | Week 1 |
| BM25 baseline retrieval over a single paper | Implemented | Week 1 |
| Evidence mapping, fixed evaluation rules and split roles, retrieval evaluation (Hit@5, Evidence Recall@5) with recorded experiments | Implemented | Week 2 |
| Retrieval error analysis: automatic statistics for all misses, 40 hand-labelled misses (labelled by an AI assistant, reviewed by the author) | Implemented | Week 2 |
| BM25 variants chosen from the error analysis: stemming, section headings, abstract out of the ranking; paired comparison with a keep rule fixed before the runs | Implemented | Week 2 |
| Dense retrieval (Qwen3-Embedding-0.6B, stored paragraph vectors) compared in pairs with BM25; reading of 40 disagreements | Implemented | Week 3 |
| Rank fusion (RRF) of BM25 and dense retrieval, with counts of which questions it keeps | Implemented | Week 3 |
| Reranking of the first 20 fused results (Qwen3-Reranker-0.6B), with counts of which questions it keeps | Implemented | Week 3 |
| Retrieval ranking confirmed once on dev, each run checked to repeat its train configuration | Implemented | Week 3 |
| Answer scoring with the official QASPER metrics, checked against the official evaluator; contexts stored from the reranked retrieval; two floors that need no model | Implemented | Week 4 |
| Answers with citations, insufficient-evidence handling, API | Planned | Week 4 |
| PostgreSQL/pgvector storage, query logging, error handling | Planned | Week 5 |
| Web UI, Docker startup | Planned | Week 6 |
| Held-out evaluation, manual citation review, error analysis | Planned | Week 7 |

Not planned for the first version: arbitrary PDF upload, OCR, cross-paper synthesis, multi-agent workflows, model fine-tuning.

## Results so far

### Retrieval

Methods were compared and chosen on the training split, then run once on dev, unchanged, to confirm the ranking.

| Method | Hit@5, train | Hit@5, dev | Evidence Recall@5, train | Evidence Recall@5, dev |
| --- | --- | --- | --- | --- |
| Reranking: the first 20 results of the row below, reordered by Qwen3-Reranker-0.6B | 74.8% [72.7, 76.8] | 77.7% [74.5, 80.6] | 64.9% [62.8, 66.9] | 68.7% [65.7, 71.8] |
| Fusion of the two rows below (reciprocal rank fusion, k = 60) | 67.3% [65.3, 69.7] | 73.1% [70.0, 76.1] | 57.5% [55.3, 59.6] | 63.9% [60.8, 67.0] |
| Dense retrieval, Qwen3-Embedding-0.6B, abstract left out of the ranking | 62.2% [60.2, 64.5] | 67.9% [64.7, 71.0] | 52.5% [50.6, 54.7] | 58.5% [55.4, 61.7] |
| BM25 with stemming and section headings, abstract left out of the ranking | 58.5% [56.4, 60.8] | 62.2% [58.6, 65.8] | 48.4% [46.4, 50.6] | 53.6% [50.4, 57.2] |
| BM25, default parameters (baseline) | 48.9% [46.8, 51.1] | 55.9% [52.0, 59.3] | 39.7% [37.7, 41.8] | 46.6% [43.3, 49.8] |
| Random order (chance level) | 18.4% [16.7, 20.1] | 21.8% [19.1, 24.5] | 12.5% [11.2, 13.8] | 15.3% [13.2, 17.6] |

- **Hit@5**: at least one annotated evidence paragraph is among the five returned. **Evidence Recall@5**: share of the annotated evidence paragraphs among the five returned. Brackets are 95% bootstrap intervals over papers.
- 2,098 of the 2,593 training questions and 888 of the 1,005 dev questions are scored. The others have no text evidence to retrieve (unanswerable, evidence only in figures or tables, or no evidence given) and are counted by reason in [docs/results.md](docs/results.md).
- These numbers are for comparing retrieval methods, not the project's final quality figures, which will be measured once on the held-out test split. Do not compare the train and dev columns with each other: most train questions have one annotator, most dev questions two or three, and a hit counts for any of them.
- About a third of the 9.7-point gain over the baseline comes from leaving the abstract out of the ranking. The abstract is never annotated as evidence, so that part reflects the metric rather than better retrieval; the answer step will receive the abstract separately. Discussion: [docs/retrieval_notes.md](docs/retrieval_notes.md#bm25-variants-planned-2026-11-17-before-any-run).
- Dense retrieval beats the combined BM25 by 3.7 points of Hit@5 [+1.3, +6.1] on the same questions. The two disagree on almost a third of the questions, and in 10 of 20 sampled questions that only BM25 gets (5 of them borderline), dense retrieval had returned a paragraph that answers but was not marked. Discussion: [docs/retrieval_notes.md](docs/retrieval_notes.md#dense-retrieval-planned-2026-11-17-before-the-run).
- Fusing the two rankings adds 5.1 points [+3.4, +6.8] over dense retrieval alone, without tuning: it keeps about two thirds of the questions only one of them gets, and almost all that both get. Discussion: [docs/retrieval_notes.md](docs/retrieval_notes.md#rank-fusion-planned-2026-11-21-before-the-run).
- Reranking the first 20 fused results adds 7.4 points [+5.6, +9.2] over fusion, the largest single step so far, at about 1 s per question instead of 22 ms. Most of the gain is evidence moved up from ranks 6 to 20, including 178 of the 504 questions both components missed (fusion: 41). It did not visibly fix the failure it was chosen for: of 10 questions where dense retrieval had returned on-topic paragraphs that do not answer (labelled by the AI assistant, not yet reviewed by the author), it gets 5 (fusion: 7). Discussion: [docs/retrieval_notes.md](docs/retrieval_notes.md#reranking-planned-2026-12-05-before-the-run).
- On dev, run once with every setting fixed on train, the ranking carries over: the six methods come in the same order, and each of the four steps (combined BM25 over the baseline, dense retrieval over the combined BM25, fusion over dense retrieval, reranking over fusion) is confirmed, with Hit@5 differences of +4.6 to +6.3 points. Discussion: [docs/retrieval_notes.md](docs/retrieval_notes.md#confirmation-on-dev-planned-2026-12-05-before-the-runs).
- Records: [`experiments/2026-12-05_rerank-qwen3`](experiments/2026-12-05_rerank-qwen3/), [`experiments/2026-11-21_fusion-rrf`](experiments/2026-11-21_fusion-rrf/), [`experiments/2026-11-17_dense-qwen3`](experiments/2026-11-17_dense-qwen3/), [`experiments/2026-11-17_bm25-combined`](experiments/2026-11-17_bm25-combined/), [`experiments/2026-11-15_bm25-baseline`](experiments/2026-11-15_bm25-baseline/), [`experiments/2026-11-15_random-baseline`](experiments/2026-11-15_random-baseline/), one folder for each single change, and one `experiments/2026-12-05_dev-*` folder for each dev confirmation. All tables: [docs/results.md](docs/results.md). Discussion: [docs/retrieval_notes.md](docs/retrieval_notes.md).
- Why BM25 misses: [docs/error_analysis.md](docs/error_analysis.md). For 30.8% of the misses the question shares no content word with any evidence paragraph. In a hand-labelled sample, some misses look like incomplete annotation rather than retrieval failure; those labels were made by an AI assistant and reviewed by the author.

### Answers without a model

No answers are generated yet. Two answerers that need no model show what the answer metrics give for nothing. Both were run on all 2,593 training questions, unanswerable ones included:

| Answerer | Answer-F1 | Evidence-F1 |
| --- | --- | --- |
| Declines every question | 10.7% [9.5, 12.1] | 19.5% [17.7, 21.2] |
| Answers with the first paragraph of the reranked retrieval, and cites it | 8.9% [8.4, 9.5] | 23.3% [21.8, 25.0] |

- **Answer-F1** is the official QASPER token F1 between answer and reference after normalisation. **Evidence-F1** is the F1 between the cited and the annotated evidence paragraphs. Both take the best annotator. On both runs, our scoring gives the same numbers as the official evaluator, by answer type too.
- Neither metric starts at zero. Declining scores Answer-F1 where an annotator said unanswerable, and citing nothing scores Evidence-F1 where an annotator gave no text evidence.
- The first paragraph cites annotated evidence for about a third of the questions that have text evidence, yet it scores only 3.8 points of Evidence-F1 more than citing nothing, because it gives up every question where citing nothing was right.
- A whole paragraph is a poor answer even when it holds the answer: at 82.7 words on average, it scores less Answer-F1 than declining.
- Records: [`experiments/2026-12-05_answers-refuse`](experiments/2026-12-05_answers-refuse/), [`experiments/2026-12-05_answers-top-paragraph`](experiments/2026-12-05_answers-top-paragraph/). Discussion: [docs/answer_notes.md](docs/answer_notes.md).

## Development setup

Requires Python 3.14 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Dense retrieval and reranking also need PyTorch and a neural model, kept out of the default install so that CI and the keyword methods stay light:

```bash
python -m pip install -e ".[dev,dense]"
```

Generated answers come from the Claude API. Sending requests needs the Anthropic SDK and a Claude Console account; sign in with the `ant` command-line tool (`brew install anthropics/tap/ant` on macOS), or set an `ANTHROPIC_API_KEY` environment variable. No key is stored in the repository. Scoring reads stored responses, so the tests and CI run without either:

```bash
python -m pip install -e ".[dev,claude]"
ant auth login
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

Design decisions and known limitations are in [docs/retrieval_notes.md](docs/retrieval_notes.md).

## Evaluation

Each experiment is a folder in [`experiments/`](experiments/) with a `config.json`. Run one and record its results:

```bash
python scripts/evaluate_retrieval.py experiments/2026-11-15_bm25-baseline
```

For dense retrieval, embed the paragraphs of each split once before its first run (the model is downloaded on first use):

```bash
python scripts/build_embeddings.py experiments/2026-11-17_dense-qwen3
python scripts/build_embeddings.py experiments/2026-12-05_dev-dense-qwen3
```

A recorded experiment is not overwritten. To check that it can be reproduced, re-run it and compare with the record:

```bash
python scripts/evaluate_retrieval.py experiments/2026-11-15_bm25-baseline --verify
```

A dev experiment only repeats a recorded train experiment, unchanged: its config names that experiment in `confirms`, and the run is refused if anything else differs ([experiments/README.md](experiments/README.md)).

Answer experiments read stored contexts: the first 20 paragraphs that the reranked retrieval ranks for every question. They are built once, checked against the recorded rankings, and written to `data/contexts/`:

```bash
python scripts/build_contexts.py experiments/2026-12-05_rerank-qwen3
```

Run and record an answer experiment, re-run it to check, and score its predictions with the official QASPER evaluator:

```bash
python scripts/evaluate_answers.py experiments/2026-12-05_answers-refuse
python scripts/evaluate_answers.py experiments/2026-12-05_answers-refuse --verify
python scripts/check_official_scores.py experiments/2026-12-05_answers-refuse
```

An answer experiment whose answerer is Claude needs its responses first. `scripts/generate_answers.py` is the only script that calls the API. It estimates the cost, sends nothing without `--yes` or beyond the config's `budget_usd`, and stores every response under `data/responses/` (not committed). The experiment is then scored from the stored responses, at no cost:

```bash
python scripts/generate_answers.py experiments/2026-12-06_answers-opus-v1-sample
python scripts/generate_answers.py experiments/2026-12-06_answers-opus-v1-sample --yes
python scripts/evaluate_answers.py experiments/2026-12-06_answers-opus-v1-sample
```

Answer settings are compared on a fixed sample of 100 train papers, drawn once and committed in [`experiments/samples/`](experiments/samples/):

```bash
python scripts/draw_sample.py --split train --papers 100 --seed 0 --name train-100-papers
```

Rebuild the summary of all experiments in [docs/results.md](docs/results.md):

```bash
python scripts/summarise_results.py
```

Analyse where a recorded experiment fails (automatic statistics, a fixed random sample of misses, and the counts of any hand labels in `error_labels.json`):

```bash
python scripts/analyse_errors.py experiments/2026-11-15_bm25-baseline
```

Draw a fixed sample of an answer experiment's misses for reading, and count the hand labels in `answer_error_labels.json`:

```bash
python scripts/sample_answer_errors.py experiments/2026-12-06_answers-opus-v1-sample
```

Follow where the evidence is ranked, and what happens to the hand-labelled misses, across later experiments:

```bash
python scripts/track_ranks.py experiments/2026-11-15_bm25-baseline experiments/2026-11-17_bm25-stem experiments/2026-11-17_bm25-no-abstract experiments/2026-11-17_bm25-section-names experiments/2026-11-17_bm25-combined experiments/2026-11-17_dense-qwen3 experiments/2026-11-21_fusion-rrf experiments/2026-12-05_rerank-qwen3
```

Draw the questions where dense retrieval and BM25 disagree, for reading (the sample with paper text goes to `data/`, not committed):

```bash
python scripts/sample_disagreements.py experiments/2026-11-17_dense-qwen3 experiments/2026-11-17_bm25-combined
```

For a fusion run, or a reranking of one, count how many questions it gets among those the fused components agree and disagree on:

```bash
python scripts/fusion_outcomes.py experiments/2026-11-21_fusion-rrf experiments/2026-11-17_dense-qwen3 experiments/2026-11-17_bm25-combined
python scripts/fusion_outcomes.py experiments/2026-12-05_rerank-qwen3 experiments/2026-11-17_dense-qwen3 experiments/2026-11-17_bm25-combined
```

## Repository layout

| Path | Contents |
| --- | --- |
| `src/evidencerag/` | Library code, importable as `evidencerag` |
| `scripts/` | Command-line entry points that call the library |
| `tests/` | pytest tests |
| `docs/data_notes.md` | Where the data comes from, what it looks like, and what the statistics imply |
| `docs/qasper_stats.md` | Generated statistics tables |
| `docs/qasper_processing.md` | Generated counts of the processed corpus and annotations |
| `docs/retrieval_notes.md` | Retrieval and evaluation design decisions, verification, findings and limitations |
| `docs/error_analysis.md` | Why the BM25 baseline misses, and what to try next |
| `docs/answer_notes.md` | Answer scoring and answer design decisions, checks, findings and limitations |
| `docs/results.md` | Generated summary of all recorded experiments |
| `experiments/` | One folder per experiment: configuration, results, code and data versions. `experiments/samples/` holds fixed samples of papers |
| `docs/weekly/` | Weekly log: what was done, what was found, what is next |
| `data/` | Local data files; git-ignored, never committed |
| `.github/workflows/ci.yml` | Lint and tests on every pull request and every push to `main` |

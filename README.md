# EvidenceRAG

Question answering over English scientific papers, with citations that can be checked against the source text and a retrieval pipeline whose quality is measured.

**Goal.** A user picks one paper from a fixed corpus and asks a question about it. The system retrieves the relevant paragraphs from that paper, generates an answer grounded in them, cites the paragraphs it used, and says so when the evidence is insufficient. Retrieval and answers are evaluated against the human annotations in [QASPER](https://arxiv.org/abs/2105.03011).

> **Status: work in progress, week 7 of 8.** Only the rows marked *Implemented* below exist in this repository. Retrieval and answers were compared on the training split and confirmed on dev. Answers come from Claude Opus 5.5 with citations and refusals, compared with two floors that need no model; a second prompt was tried and not adopted. The chosen configuration was then run once on the held-out test split, for the [final figures](#final-figures-on-the-held-out-test-split), and the author judged a random sample of its citations and answers against the papers. A local API, `POST /ask`, answers with the chosen setting, reading the papers and their paragraph vectors from PostgreSQL with pgvector, and logs every question there. A web page on the same server asks it about one paper. `docker compose up` starts the database, the API and the page in containers, offline by default. Every number on this page comes from a recorded experiment in [`experiments/`](experiments/).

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
| Answers by Claude Opus 5.5 with paragraph citations and insufficient-evidence refusals: stored responses, a cost estimate and a budget before every paid run, settings chosen on a fixed sample of 100 papers, one recorded run on all of train | Implemented | Week 4 |
| API: `POST /ask` on this computer, answering with the setting read from the records of the full train run; checked offline against 20 recorded answers and live on two new questions | Implemented | Week 4 |
| PostgreSQL with pgvector: the papers, paragraphs and vectors of train and dev, which the API reads and pgvector scores; checked against the files and the recorded rankings | Implemented | Week 5 |
| Query log in PostgreSQL: a row for every question, with its status, outcome, cost and times; errors with a JSON reason, a 503 while the database does not answer, and `GET /health`; checked against the replies and through a database outage | Implemented | Week 5 |
| Web page: find a paper by title or ID, ask about it or pick one of its QASPER questions, and read the answer with the paragraphs it cites; light or dark, in English or French; walked through in a browser on the real server | Implemented | Week 6 |
| Docker: `docker compose up` starts PostgreSQL, loads it and serves the API and the page on this computer, offline by default, with the models on the CPU; checked in a container against the recorded answers and the stored contexts | Implemented | Week 6 |
| Answer setting confirmed once on dev, unchanged, with both floors; each dev run checked to repeat its train configuration | Implemented | Week 7 |
| A second prompt, written from a reading of 30 train misses, run on all of train and once on dev, and judged by rules fixed before the runs: not adopted, as its Evidence-F1 fell on dev | Implemented | Week 7 |
| Held-out evaluation: the chosen configuration run once on test, with both floors, each run checked to repeat its dev confirmation and to be the only one; scored with the official evaluator | Implemented | Week 7 |
| Review by hand of the final run: the author judged the citations and answers of 40 test questions against the papers, and reviewed Claude's labels of 30 test misses | Implemented | Week 7 |

Not planned for the first version: arbitrary PDF upload, OCR, cross-paper synthesis, multi-agent workflows, model fine-tuning.

## Results so far

### Final figures, on the held-out test split

The configuration chosen on train and confirmed on dev, run once on the 1,451 test questions, which influenced no decision: the reranked fusion of BM25 and dense retrieval, then Claude Opus 5.5 answering from its first ten paragraphs with prompt v1. Every prediction was committed before test was processed.

| Measure | Test |
| --- | --- |
| Retrieval: Hit@5 | 82.4% [80.2, 84.5] |
| Retrieval: Evidence Recall@5 | 74.1% [71.7, 76.4] |
| Answers: Answer-F1 | 60.6% [58.8, 62.4] |
| Answers: Evidence-F1 | 65.3% [63.2, 67.4] |
| Answers: declined | 11.8% |

- **Against the floors on test.** Declining every question scores 16.7% Answer-F1 and 29.2% Evidence-F1; answering with the first retrieved paragraph and citing it scores 12.3% and 36.8%. Claude is above the first paragraph by 48.3 points of Answer-F1 [+46.3, +50.4] and 28.5 of Evidence-F1 [+26.0, +31.2].
- **Refusals follow the evidence.** Claude declines 3.9% [2.8, 5.1] of the answerable questions whose evidence it was given, 26.0% [16.2, 35.6] of those whose evidence was not among the ten paragraphs, and 69.6% [60.5, 78.8] of the 79 that every annotator called unanswerable.
- **Reviewed by hand.** The author judged 40 answered test questions, drawn at random from the 1,280 Claude answered, against the papers. 63 of their 64 citations support the answer at least in part, 31 of them fully, and 32 of the 40 answers are right (80% [68, 92]), 7 partly right and 1 wrong. The metrics understate both: 8 of the 31 fully supporting citations were marked by no annotator, and 11 of the 32 right answers score Answer-F1 below 0.5. Of 30 misses, labelled by Claude and reviewed by the author, 14 lack the evidence among the ten paragraphs, 9 are right but score low for added detail or other words, 6 have questionable references, and 1 is a wrong yes/no. One judge and small samples: [discussion](docs/answer_notes.md#review-by-hand-of-the-final-run-planned-2026-12-17-before-the-reading).
- **Not comparable with the train and dev figures below.** Test questions have the most annotators of the three splits, and every score takes the best annotator, so every method scores highest on test, the floors included.
- **Scored like the official evaluator**, which gives the same numbers on every test run, by answer type too. The answer run cost $10.76.
- Records: [`experiments/2026-12-17_test-rerank-qwen3`](experiments/2026-12-17_test-rerank-qwen3/), [`experiments/2026-12-17_test-answers-opus-v1-k10`](experiments/2026-12-17_test-answers-opus-v1-k10/), [`experiments/2026-12-17_test-answers-refuse`](experiments/2026-12-17_test-answers-refuse/) and [`experiments/2026-12-17_test-answers-top-paragraph`](experiments/2026-12-17_test-answers-top-paragraph/). Discussion: [retrieval](docs/retrieval_notes.md#final-run-on-test-planned-2026-12-17-before-the-run) and [answers](docs/answer_notes.md#final-run-on-test-planned-2026-12-17-before-the-runs).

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
- These numbers are for comparing retrieval methods; the final figures, from one run on test, are [above](#final-figures-on-the-held-out-test-split). Do not compare the train and dev columns with each other: most train questions have one annotator, most dev questions two or three, and a hit counts for any of them.
- About a third of the 9.7-point gain over the baseline comes from leaving the abstract out of the ranking. The abstract is never annotated as evidence, so that part reflects the metric rather than better retrieval; the answer step will receive the abstract separately. Discussion: [docs/retrieval_notes.md](docs/retrieval_notes.md#bm25-variants-planned-2026-11-17-before-any-run).
- Dense retrieval beats the combined BM25 by 3.7 points of Hit@5 [+1.3, +6.1] on the same questions. The two disagree on almost a third of the questions, and in 10 of 20 sampled questions that only BM25 gets (5 of them borderline), dense retrieval had returned a paragraph that answers but was not marked. Discussion: [docs/retrieval_notes.md](docs/retrieval_notes.md#dense-retrieval-planned-2026-11-17-before-the-run).
- Fusing the two rankings adds 5.1 points [+3.4, +6.8] over dense retrieval alone, without tuning: it keeps about two thirds of the questions only one of them gets, and almost all that both get. Discussion: [docs/retrieval_notes.md](docs/retrieval_notes.md#rank-fusion-planned-2026-11-21-before-the-run).
- Reranking the first 20 fused results adds 7.4 points [+5.6, +9.2] over fusion, the largest single step so far, at about 1 s per question instead of 22 ms. Most of the gain is evidence moved up from ranks 6 to 20, including 178 of the 504 questions both components missed (fusion: 41). It did not visibly fix the failure it was chosen for: of 10 questions where dense retrieval had returned on-topic paragraphs that do not answer (labelled by the AI assistant, not yet reviewed by the author), it gets 5 (fusion: 7). Discussion: [docs/retrieval_notes.md](docs/retrieval_notes.md#reranking-planned-2026-12-05-before-the-run).
- On dev, run once with every setting fixed on train, the ranking carries over: the six methods come in the same order, and each of the four steps (combined BM25 over the baseline, dense retrieval over the combined BM25, fusion over dense retrieval, reranking over fusion) is confirmed, with Hit@5 differences of +4.6 to +6.3 points. Discussion: [docs/retrieval_notes.md](docs/retrieval_notes.md#confirmation-on-dev-planned-2026-12-05-before-the-runs).
- Records: [`experiments/2026-12-05_rerank-qwen3`](experiments/2026-12-05_rerank-qwen3/), [`experiments/2026-11-21_fusion-rrf`](experiments/2026-11-21_fusion-rrf/), [`experiments/2026-11-17_dense-qwen3`](experiments/2026-11-17_dense-qwen3/), [`experiments/2026-11-17_bm25-combined`](experiments/2026-11-17_bm25-combined/), [`experiments/2026-11-15_bm25-baseline`](experiments/2026-11-15_bm25-baseline/), [`experiments/2026-11-15_random-baseline`](experiments/2026-11-15_random-baseline/), one folder for each single change, and one `experiments/2026-12-05_dev-*` folder for each dev confirmation. All tables: [docs/results.md](docs/results.md). Discussion: [docs/retrieval_notes.md](docs/retrieval_notes.md).
- Why BM25 misses: [docs/error_analysis.md](docs/error_analysis.md). For 30.8% of the misses the question shares no content word with any evidence paragraph. In a hand-labelled sample, some misses look like incomplete annotation rather than retrieval failure; those labels were made by an AI assistant and reviewed by the author.

### Answers

Claude Opus 5.5 answers from the first ten paragraphs of the reranked retrieval, with the paper's abstract as background. It cites the paragraphs its answer rests on, or declines when none of them states what is needed. Two answerers that need no model show what the metrics give for nothing. Each was run on all 2,593 training questions, unanswerable ones included, where the settings were chosen; then once on the 1,005 dev questions, unchanged:

| Answerer | Answer-F1, train | Answer-F1, dev | Evidence-F1, train | Evidence-F1, dev | Declined, train | Declined, dev |
| --- | --- | --- | --- | --- | --- | --- |
| Claude Opus 5.5: answers from ten paragraphs and cites them, or declines | 50.7% [49.2, 52.2] | 54.0% [51.5, 56.5] | 52.5% [50.9, 54.2] | 59.8% [57.1, 62.7] | 11.9% | 11.1% |
| The same with prompt v2: tried, not adopted | 53.6% [52.0, 55.2] | 59.6% [57.1, 62.1] | 52.5% [50.9, 54.3] | 58.7% [56.0, 61.4] | 12.4% | 11.8% |
| Declines every question | 10.7% [9.5, 12.1] | 13.5% [11.4, 15.7] | 19.5% [17.7, 21.2] | 24.0% [20.9, 27.1] | 100% | 100% |
| Answers with the first paragraph of the reranked retrieval, and cites it | 8.9% [8.4, 9.5] | 10.8% [10.0, 11.7] | 23.3% [21.8, 25.0] | 28.7% [25.8, 31.9] | 0.1% | 0% |

- **Answer-F1** is the official QASPER token F1 between answer and reference after normalisation. **Evidence-F1** is the F1 between the cited and the annotated evidence paragraphs. Both take the best annotator. On every run, our scoring gives the same numbers as the official evaluator, by answer type too.
- **Neither metric starts at zero.** Declining scores Answer-F1 where an annotator said unanswerable, and citing nothing scores Evidence-F1 where an annotator gave no text evidence. A whole paragraph is a poor answer even when it holds the answer: at 82.7 words on average, it scores less Answer-F1 than declining.
- **Do not compare the train and dev columns with each other.** Most dev questions have two or more annotators, most train questions one, and the best annotator counts, so every answerer scores higher on dev, the floors included. Compare the rows within a column.
- **Claude against the first paragraph**, on the same questions: 41.8 points more Answer-F1 [+40.2, +43.5] and 29.2 points more Evidence-F1 [+27.3, +31.0] on train. On dev, 43.2 [+40.6, +45.8] and 31.1 [+28.2, +34.1]: both confirmed by the rule of the retrieval runs, since both intervals lie above zero. Every prediction written before the dev runs held.
- **Refusals follow the evidence**, on both splits. Claude declines:
  - 2.9% of the answerable questions whose evidence it was given (dev: 3.9% [2.6, 5.3]);
  - 16.7% of those whose evidence was not among the ten paragraphs (dev: 15.8% [8.5, 24.0]);
  - 52.8% [46.9, 59.0] of the 271 unanswerable ones (dev: 61.7% [48.4, 74.5] of 60).

  So it still answers almost half of the unanswerable training questions, each of which was judged by one annotator.
- **By answer type**, Answer-F1 is 81.7% on yes/no questions, 50.9% on extractive ones and 29.1% on abstractive ones (dev: 83.1%, 54.1% and 35.3%). Answer-F1 counts shared words, so a right answer in other words scores low. In a reading of 30 misses of the first Claude run, that was the largest category; those labels were made by an AI assistant and are not yet reviewed by the author.
- **How the setting was chosen.** Settings were compared on a fixed sample of 100 training papers (291 questions), each run with its prediction committed before it:
  - Ten paragraphs instead of five add 4.8 points of Answer-F1 [+2.1, +7.6], mostly through fewer refusals. The same requests sent twice scored within 0.2 points of each other.
  - Sonnet 5.5 and Haiku 5.5 score 7.6 [−10.4, −5.0] and 9.4 [−12.8, −6.1] points less Answer-F1 than Opus 5.5, mostly on yes/no questions. Opus was kept by a rule fixed before those runs.
  - A perfect ranking of the ten paragraphs, with every annotated evidence paragraph first, would add 3.3 points of Answer-F1 [+1.5, +5.2] and 6.9 of Evidence-F1 [+4.2, +10.0]. Most of the missing points therefore lie beyond retrieval.
- **A second prompt, tried and not adopted.** Prompt v2 was written from a reading of 30 misses of the train run. It asks for only the words that answer, with no remarks on what the paragraphs do not give, and, outside yes/no questions, for a refusal when no paragraph states the answer.
  - On train, against prompt v1 on the same questions, it added 2.8 points of Answer-F1 [+2.0, +3.7], and Evidence-F1 did not change (+0.0 [−0.7, +0.7]). The rule fixed before the run therefore chose it.
  - On dev, it added 5.6 points of Answer-F1 [+4.2, +7.0], but lost 1.2 of Evidence-F1 [−2.3, −0.0], a reversal by the rule of the dev runs. By the rule fixed before the train run, the run on test therefore uses prompt v1.
  - Its answers are shorter, 10.2 words on average on train against 15.0, which is where the gain came from. The stricter rule for refusing changed little: 322 refusals on train against 308.
- **Cost.** The run on all of train cost $19.64 at batch prices, about $0.0076 a question, and the dev run $7.62, at the same rate. Responses are stored, so scoring, re-checking and the official evaluator cost nothing.
- Every setting was chosen on train. Dev influenced no choice and confirmed the setting once; the final figures, from one run on test, are [above](#final-figures-on-the-held-out-test-split).
- Records: [`experiments/2026-12-11_answers-opus-v1-k10`](experiments/2026-12-11_answers-opus-v1-k10/), [`experiments/2026-12-05_answers-refuse`](experiments/2026-12-05_answers-refuse/), [`experiments/2026-12-05_answers-top-paragraph`](experiments/2026-12-05_answers-top-paragraph/), one `experiments/2026-12-*_answers-*-sample` folder for each run on the sample, one `experiments/2026-12-16_dev-answers-*` folder for each dev run, and [`experiments/2026-12-16_answers-opus-v2-k10`](experiments/2026-12-16_answers-opus-v2-k10/) for prompt v2 on train. All tables: [docs/results.md](docs/results.md). Discussion: [docs/answer_notes.md](docs/answer_notes.md), with the dev runs and prompt v2 in their own sections, [confirmation on dev](docs/answer_notes.md#confirmation-on-dev-planned-2026-12-16-before-the-runs) and [prompt v2](docs/answer_notes.md#prompt-v2-planned-2026-12-16-before-the-runs).

## Development setup

Requires Python 3.14 or newer. The `api` extra (FastAPI and uvicorn) and the `db` extra (the PostgreSQL client and pgvector's adapter) are part of the development install, because their tests need them; CI installs the same:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,api,db]"
```

The API reads from PostgreSQL 18 with the pgvector extension. On macOS, with Homebrew:

```bash
brew install postgresql@18 pgvector
brew services start postgresql@18
/opt/homebrew/opt/postgresql@18/bin/createdb evidencerag
/opt/homebrew/opt/postgresql@18/bin/createdb evidencerag_test
```

`postgresql@18` is keg-only, so its commands are called by their full path. `brew services` keeps the server running, and starts it again at login. The local server trusts connections from this computer, so no password is set or stored. `evidencerag` is what the API reads; `evidencerag_test` is for the database tests, which drop and make again its tables.

Dense retrieval and reranking also need PyTorch and a neural model, kept out of the default install so that CI and the keyword methods stay light:

```bash
python -m pip install -e ".[dev,api,db,dense]"
```

Generated answers come from the Claude API. Sending requests needs the Anthropic SDK and a Claude Console account; sign in with the `ant` command-line tool (`brew install anthropics/tap/ant` on macOS), or set an `ANTHROPIC_API_KEY` environment variable. No key is stored in the repository. Scoring reads stored responses, so the tests and CI run without either:

```bash
python -m pip install -e ".[dev,api,db,claude]"
ant auth login
```

Run the same checks as CI. The database tests run when `EVIDENCERAG_TEST_DATABASE_URL` names a database whose name ends in `_test`, and are skipped without it. CI sets it, and there a missing database fails the tests instead of skipping them:

```bash
python -m ruff check .
python -m ruff format --check .
EVIDENCERAG_TEST_DATABASE_URL=postgresql://localhost:5432/evidencerag_test python -m pytest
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

## API

`POST /ask` answers a question about one paper with the setting of the full train run, read from its records: the first ten paragraphs of the reranked retrieval, the abstract as background, and Claude Opus 5.5 with prompt v1. Serving also needs PyTorch, the Anthropic SDK, PostgreSQL and the credentials described in [Development setup](#development-setup).

The papers of train and dev and their paragraph vectors are loaded into PostgreSQL once, from the processed corpus and the stored embeddings, after checking that these agree. Loading the same files again changes nothing, and other files are not loaded over them. The same database keeps the log of questions, and the papers' titles and the QASPER questions of train, which the [web page](#web-page) shows. On a database loaded before, running `load_db.py` again adds what was added since and leaves the loads as they are; until then, the server does not start, and says so. The database is the local `evidencerag` unless `--database-url` or `DATABASE_URL` names another:

```bash
python -m pip install -e ".[api,db,dense,claude]"
python scripts/load_db.py experiments/2026-12-11_answers-opus-v1-k10
python scripts/serve.py experiments/2026-12-11_answers-opus-v1-k10
```

The server loads both Qwen3 models once, then listens on this computer only, at http://127.0.0.1:8000, without authentication. The models run where the experiments ran them, on the Mac's GPU (`mps`); `--device cpu` runs them on the CPU instead, against the same recorded paragraph vectors, as in [Docker](#docker). For each question it reads the paper's paragraphs from PostgreSQL, and pgvector scores their vectors against the question's. The documentation of the API is at http://127.0.0.1:8000/docs. Ask from another terminal:

```bash
curl -s http://127.0.0.1:8000/ask -H 'content-type: application/json' \
  -d '{"paper_id": "1909.00694", "question": "What is the seed lexicon?"}'
```

Every question is logged in the database. The last ten:

```bash
/opt/homebrew/opt/postgresql@18/bin/psql evidencerag -c "SELECT query_id, asked_at, status, paper_id, outcome, cost_usd, round(seconds::numeric, 2) AS seconds FROM queries ORDER BY query_id DESC LIMIT 10"
```

- **The reply** gives the answer (`null` when Claude declines), the `outcome`, the cited paragraphs with their IDs, section names and text, and the IDs of the ten paragraphs given. It also says whether the response was stored, what it cost, and how long retrieval and answering took.
- **Papers**: the 1,169 of train and dev, from PostgreSQL. The test split is not loaded.
- **Cost.** A stored response is reused at no cost: the answer experiments' responses are looked up first, then the API's own. A training question asked word for word, like the one above, gets its recorded answer. A new question is sent at standard prices, about $0.015 at the full train run's mean token counts, and its response is stored under `data/responses-ask/` (not committed). The server stops sending once it has spent `--budget-usd`, $1 by default; with `--offline` it never sends.
- **Errors**, each with a JSON reason, `{"detail": ...}`: 404 for an unknown paper; 422 for an empty question, one over 1,000 characters, or a malformed body; 500 for an unexpected error, whose traceback goes to the server's output; 502 when the Claude API fails or cannot be reached, each attempt waiting at most 60 s; 503 when the response is not stored and the server is offline or has spent its budget, or when the database does not answer within 5 s. Once the database is back, questions are answered again without restarting the server, though not always at once: after a question has found the database down, the connection pool tries again after about 1 s, then after twice as long each time, and until its next try questions get the 503. Online, the server does not start without credentials.
- **Health**: `GET /health` says whether the database answers, which splits it holds and whether the server is offline, with its budget and spending; 503 when the database does not answer.
- **The query log**: a row in the `queries` table for every `POST /ask`, whatever its status. It holds the paper ID and question as sent, the status, outcome and error, the request key, whether the response was stored, its cost, the paragraphs given and cited, the times, and the server's commit. Not the answer, which can quote the paper; the request key finds it among the stored responses. The questions asked stay in the local database. A row is written after its reply is sent, and one that cannot be written, for instance while the database is down, changes no reply: the server prints a warning instead.
- **Limits**: one question at a time, with about 1 s of retrieval each on the Mac's GPU, and 7 s on the CPU ([Docker](#docker)), even when the response is stored; no authentication and no streaming.
- **Checked against the records.** Asked offline, from the database, 20 training questions got exactly the recorded paragraphs, requests, answers, citations and outcomes, at no cost, and each has exactly one row in the query log that says what its reply said ([`ask_check.json`](experiments/2026-12-11_answers-opus-v1-k10/ask_check.json)). Two new questions, asked before the database, were sent once, for $0.0230 in all: one was answered with a citation and one declined, as expected. Asked again, both came from storage at no cost ([`ask_live_check.json`](experiments/2026-12-11_answers-opus-v1-k10/ask_live_check.json)). Design, checks and limitations: [docs/answer_notes.md](docs/answer_notes.md#serving-answers-post-ask-planned-2026-12-13-before-the-code).
- **The database against the files** ([`db_check.json`](experiments/2026-12-11_answers-opus-v1-k10/db_check.json)). Every loaded paragraph and vector equals the files. Ranked again from the database, without the reranker, the recorded rankings come back, apart from 4 of the 8,565 that use dense scores:
  - 2 of the 2,098 dense rankings of train;
  - 1 of the 2,098 fusion rankings of train;
  - the reranker's input for 1 of the 2,593 train questions, where the ten paragraphs given to Claude stay the same.

  pgvector adds the 1,024 products of a score in another order than numpy, so scores differ by up to 1.4 × 10⁻⁶ and near-ties can swap. For each of the 4, numpy, given the same question vector, gives the recorded ranking. Details: [docs/answer_notes.md](docs/answer_notes.md#serving-from-postgresql-with-pgvector-planned-2026-12-13-before-the-code).
- **A database outage**, on a scratch PostgreSQL stopped and started again under a running server: while it was stopped, questions and `GET /health` got 503 after the 5 s wait; once it was started again, questions were answered without restarting the server. Longer outages, [in Docker](#docker), showed that the first answers can come later. Design, checks and limitations of the log and the errors: [docs/answer_notes.md](docs/answer_notes.md#query-log-and-error-handling-planned-2026-12-14-before-the-code).

## Web page

The server of the [API](#api) also serves a web page, at http://127.0.0.1:8000. Find a paper, read its abstract, and ask a question about it, or pick one of its QASPER questions. To try it at no cost, start the server with `--offline`:

```bash
python scripts/serve.py experiments/2026-12-11_answers-opus-v1-k10 --offline
```

- **Finding a paper.** The search box looks through the titles and IDs of the 1,169 papers of train and dev: every word typed must be in the title or the ID, and the papers whose ID starts with what is typed, such as `1909.006`, come first. A paper opened has its own address, such as http://127.0.0.1:8000/#1909.00694.
- **Questions.** A train paper offers its QASPER questions, each asked with one click, exactly as QASPER writes it. Their responses are stored, so they cost nothing and get the recorded answers. Dev has no stored responses: a question about a dev paper is answered only while the server is online.
- **The reply**: the answer or the refusal; the cited paragraphs, with their section and ID; the ten paragraphs given to Claude, folded; whether the response was stored, its cost and the time. An error shows its reason, such as the 503 of a new question while the server is offline. A status line at the top says whether the server is online and, if so, what it has spent of its budget, or that the server or its database does not answer.
- **Light or dark, English or French**, with the buttons at the top. Until one is chosen, the page follows the system's appearance and the browser's language; the choice is kept in the browser. Paper text, questions, answers and the server's messages stay in English.
- **Nothing from elsewhere.** The page loads no script, style, font or image from another host, and shows paper and answer text as text, never as HTML. It works by keyboard and at a phone's width.

Two endpoints serve the page, and are not logged: `GET /papers` lists each paper's ID, title, split and number of questions, and `GET /papers/{paper_id}` gives a paper's title, split, abstract, paragraphs and questions, or 404 for a paper that is not loaded. Design, checks and limitations: [docs/answer_notes.md](docs/answer_notes.md#web-page-planned-2026-12-14-before-the-code).

## Docker

`docker compose up` starts PostgreSQL with pgvector, loads it, and serves the [API](#api) and the [web page](#web-page) at http://127.0.0.1:8000, offline, on this computer only. It needs [Docker Desktop](https://docs.docker.com/desktop/), and the files of `data/` built as in [Data](#data) and [Evaluation](#evaluation): the processed corpus, the paragraph vectors and the stored contexts, and the stored responses that an offline server answers from. In the repository's folder:

```bash
docker compose up
```

The first time, this builds the image: Python, PyTorch for the CPU, the libraries at the versions that built the vectors and contexts ([`docker/constraints.txt`](docker/constraints.txt)), and both models at their recorded revisions, so a started container downloads nothing. After the code or the records change, build it again with `docker compose up --build`. Stop with Ctrl+C, then remove the containers:

```bash
docker compose down
```

The database stays in a Docker volume, with the query log, and when started again the load changes nothing. `docker compose down -v` deletes it.

- **Three services.** `db` is PostgreSQL 18 with pgvector 1.0.0, from the image CI uses. Its port is not published, so only the other containers reach it, and no password is set or stored. `load` runs `scripts/load_db.py` once and exits. `api` runs `scripts/serve.py --offline --device cpu` once the load has succeeded, and is published on 127.0.0.1 only.
- **The data stays out of the image.** `data/` is mounted into the containers, read-only while offline. The image holds the code, the experiments' records and the models, but no data, `.venv` or `.git`, and runs as a user without root rights. It records the commit it was built from, which the query log and the records name.
- **The models run on the CPU.** A container cannot use the Mac's GPU, on which the experiments ran them, so `--device cpu` runs them on the CPU, against the same recorded paragraph vectors. Retrieval took 7.1 s a question on average in the offline check, against 1.0 s on the GPU. `GET /health`, the query log and the records say where the models ran.
- **Checked in a container**, at no cost ([`ask_check_cpu.json`](experiments/2026-12-11_answers-opus-v1-k10/ask_check_cpu.json), [`contexts_comparison_cpu.json`](experiments/2026-12-11_answers-opus-v1-k10/contexts_comparison_cpu.json)):
  - the 20 questions of the offline check got exactly the recorded paragraphs, requests, answers, citations and outcomes, as on the GPU;
  - of the 291 questions of the fixed sample, 290 got the stored first ten paragraphs, in the same order. The other one gets another paragraph at rank 10, where the reranker scores paragraphs almost equally and the CPU orders them differently. Its request is then not the stored one, so in Docker, offline, it gets a 503.

  The rule, fixed before the checks, was to stop and decide with the author if any of the 20, or more than 1% of the 291, differed.
- **Online**, new questions are sent to the Claude API within the server's budget, $1 by default, and their responses are stored under `data/responses-ask/`. The key comes only from `ANTHROPIC_API_KEY` in the shell that runs compose, and is never written to a file; the sign-in of `ant auth login` is not available in a container. Without the key, compose does not start:

  ```bash
  docker compose -f compose.yaml -f compose.online.yaml up
  ```
- **Memory.** The API holds both models in memory. Docker Desktop's default memory limit on this computer leaves room for it, but not for a second process with the models beside it, such as the checks below: stop the API first, or raise the limit in Docker Desktop's settings.
- **The first start.** If the repository is in a folder that macOS protects, such as Desktop, Documents or Downloads, macOS asks whether Docker may access it, and the load waits for the answer.
- **A database outage.** While the database is down, questions get a 503 after the 5 s wait, and after three failed health checks Docker marks the API unhealthy. Once the database is back, the API answers again without a restart, though not always at once, as described in the [API](#api)'s errors.

Run the checks in a container, with the API stopped and `experiments/` mounted, so that the records are written to this repository:

```bash
docker compose stop api
docker compose run --rm --no-deps -v "$PWD/experiments:/app/experiments" api python scripts/check_ask.py experiments/2026-12-11_answers-opus-v1-k10 --device cpu
docker compose run --rm --no-deps -v "$PWD/experiments:/app/experiments" api python scripts/compare_contexts.py experiments/2026-12-11_answers-opus-v1-k10 --device cpu
docker compose start api
```

The image's size, the times to build and start it and the memory used, measured by hand, and the design, checks and limitations: [docs/answer_notes.md](docs/answer_notes.md#docker-planned-2026-12-15-before-the-code).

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

A dev experiment only repeats a recorded train experiment, unchanged: its config names that experiment in `confirms`, and the run is refused if anything else differs ([experiments/README.md](experiments/README.md)). A test experiment, likewise, repeats a recorded dev confirmation, and is refused if another test experiment repeats the same one: test is used once. The test split is processed only for that run:

```bash
python scripts/process_qasper.py --include-test
```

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

An answer experiment whose answerer is Claude needs its responses first. `scripts/generate_answers.py` is the only script that sends the requests of answer experiments to the Claude API (`POST /ask` sends only those of new questions). It estimates the cost, sends nothing without `--yes` or beyond the config's `budget_usd`, and stores every response under `data/responses/` (not committed). The experiment is then scored from the stored responses, at no cost:

```bash
python scripts/generate_answers.py experiments/2026-12-06_answers-opus-v1-sample
python scripts/generate_answers.py experiments/2026-12-06_answers-opus-v1-sample --yes
python scripts/evaluate_answers.py experiments/2026-12-06_answers-opus-v1-sample
```

Pair an answer experiment with the run named in its config's `compare_with`, within groups of questions (evidence given, evidence not given, no text evidence, unanswerable, disputed):

```bash
python scripts/compare_answer_groups.py experiments/2026-12-11_answers-opus-v1-k10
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
| `src/evidencerag/web/` | The web page: HTML, CSS and plain JavaScript, served as they are, without a build step |
| `scripts/` | Command-line entry points that call the library |
| `tests/` | pytest tests |
| `Dockerfile`, `compose.yaml`, `compose.online.yaml` | The image and the services that `docker compose up` starts, offline; online with the second compose file |
| `docker/constraints.txt` | The versions of the libraries the image installs |
| `docs/data_notes.md` | Where the data comes from, what it looks like, and what the statistics imply |
| `docs/qasper_stats.md` | Generated statistics tables |
| `docs/qasper_processing.md` | Generated counts of the processed corpus and annotations |
| `docs/retrieval_notes.md` | Retrieval and evaluation design decisions, verification, findings and limitations |
| `docs/error_analysis.md` | Why the BM25 baseline misses, and what to try next |
| `docs/answer_notes.md` | Answer scoring and answer design decisions, checks, findings and limitations; serving them through the API, from PostgreSQL, with a query log, error handling and a web page |
| `docs/results.md` | Generated summary of all recorded experiments |
| `experiments/` | One folder per experiment: configuration, results, code and data versions. `experiments/samples/` holds fixed samples of papers |
| `docs/weekly/` | Weekly log: what was done, what was found, what is next |
| `data/` | Local data files; git-ignored, never committed |
| `.github/workflows/ci.yml` | Lint and tests on every pull request and every push to `main` |

# EvidenceRAG

[![CI](https://github.com/XiaO0o/evidencerag/actions/workflows/ci.yml/badge.svg)](https://github.com/XiaO0o/evidencerag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Question answering over English scientific papers, with citations that can be checked against the source text and a retrieval pipeline whose quality is measured.

A user picks one paper from a fixed corpus and asks a question about it. The system retrieves the relevant paragraphs from that paper, generates an answer grounded in them with Claude Opus 5.5, cites the paragraphs it used, and says so when the evidence is insufficient. Retrieval and answers are evaluated against the human annotations in [QASPER](https://arxiv.org/abs/2105.03011): every choice was made on the training split and confirmed on dev, before one final run on the held-out test split.

Built from November to December 2026. Every number on this page comes from a recorded experiment in [`experiments/`](experiments/). The results in full are in [docs/findings.md](docs/findings.md), and every command is in [docs/usage.md](docs/usage.md).

## Demo

https://github.com/user-attachments/assets/eb67b9da-a115-4133-a142-52e4d39cd2c8

The first question gets an answer and the paragraph it comes from. The second asks for something the paper doesn't say, so the system declines. Both examples were hand-picked; the results on the whole test set are below. More about the video is in [docs/demo.md](docs/demo.md).

Papers shown, both under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): [Offensive Language and Hate Speech Detection for Danish](https://arxiv.org/abs/1908.04531), by Gudbjartur Ingi Sigurbergsson and Leon Derczynski, and [Is there Gender bias and stereotype in Portuguese Word Embeddings?](https://arxiv.org/abs/1810.04528), by Brenda Salenave Santana, Vinicius Woloszyn and Leandro Krug Wives.

## Final figures, on the held-out test split

The configuration chosen on train and confirmed on dev, run once on the 1,451 test questions, which influenced no decision: the reranked fusion of BM25 and dense retrieval, then Claude Opus 5.5 answering from its first ten paragraphs. Every prediction was committed before test was processed.

| Measure | Test |
| --- | --- |
| Retrieval: Hit@5 | 82.4% [80.2, 84.5] |
| Retrieval: Evidence Recall@5 | 74.1% [71.7, 76.4] |
| Answers: Answer-F1 | 60.6% [58.8, 62.4] |
| Answers: Evidence-F1 | 65.3% [63.2, 67.4] |
| Answers: declined | 11.8% |

- **What they measure.** Hit@5: at least one annotated evidence paragraph is among the five retrieved. Evidence Recall@5: the share of the annotated evidence paragraphs among them. Answer-F1: the official QASPER token F1 between answer and reference. Evidence-F1: the F1 between the cited and the annotated evidence paragraphs. Both F1 scores take the best annotator. Brackets are 95% bootstrap intervals over papers.
- **Far above the floors.** Declining every question scores 16.7% Answer-F1, and answering with the first retrieved paragraph 12.3%. Claude is above the first paragraph by 48.3 points of Answer-F1 [+46.3, +50.4].
- **Refusals follow the evidence.** Claude declines 3.9% of the answerable questions whose evidence it was given, 26.0% of those whose evidence was not among its ten paragraphs, and 69.6% of the 79 that every annotator called unanswerable.
- **Better than the metrics say.** The author judged 40 answered test questions against the papers: 32 answers are right (80% [68, 92]), 7 partly right and 1 wrong, and 63 of their 64 citations support the answer at least in part. The metrics understate both: 11 of the 32 right answers score Answer-F1 below 0.5, since added detail or other words lower a score that counts shared words, and 8 of the 31 fully supporting citations were marked by no annotator. One judge and a small sample: [discussion](docs/answer_notes.md#review-by-hand-of-the-final-run-planned-2026-12-17-before-the-reading).
- All test figures, with their records: [docs/findings.md](docs/findings.md#final-figures-on-the-held-out-test-split).

## How it works

```mermaid
flowchart LR
    Q["Question about one paper"] --> B["BM25<br>stemming, section headings"]
    Q --> D["Dense retrieval<br>Qwen3-Embedding-0.6B"]
    B --> F["Reciprocal rank fusion"]
    D --> F
    F -->|first 20| R["Cross-encoder reranking<br>Qwen3-Reranker-0.6B"]
    R -->|first 10, with the abstract| C["Claude Opus 5.5"]
    C --> A["Answer that cites<br>paragraph IDs"]
    C --> N["Refusal when the<br>evidence is insufficient"]
```

- **Retrieval runs locally.** Each paper is split into paragraphs with stable IDs, and a question is asked about one paper. BM25 and dense retrieval rank its paragraphs, with the abstract left out of the ranking. Reciprocal rank fusion (k = 60) merges the two rankings, and a cross-encoder reorders the first 20.
- **Answering.** Claude Opus 5.5 receives the first ten paragraphs, with the abstract as background. It cites the paragraphs its answer rests on, or declines when none of them states what is needed. Its responses are stored, so scoring and re-checking cost nothing.
- **Serving.** A FastAPI server answers `POST /ask` and serves a web page to find a paper and ask about it, in English or French, light or dark. PostgreSQL with pgvector holds the papers, the paragraph vectors and a log of every question. A stored response is reused at no cost, and a new question is sent within a budget. `docker compose up` starts the database, the API and the page, offline by default.

## How it was evaluated

- **Each split had one role, fixed before any run.** Methods and settings were compared and chosen on train (2,593 questions). Dev (1,005) confirmed the choices once, unchanged. Test (1,451) was processed only for the final run, and a second run of the same configuration on it is refused.
- **Predictions before results.** Each run's prediction, and the rule that would decide between settings, were committed before the run.
- **The official metrics.** The answer scores match the official QASPER evaluator on every run, by answer type too.
- **Paired comparisons.** Methods are compared on the same questions, with 95% bootstrap intervals over papers.
- **Floors.** Two answerers that need no model, one declining every question and one answering with the first retrieved paragraph, show what the metrics give for nothing.
- **Read by hand.** Misses were read and labelled at each stage, and the author judged a random sample of the final answers against the papers. Labels made by Claude (AI assistant) say so, and say whether the author reviewed them.

## What was found

- **Each retrieval step paid off on train and held on dev.** Hit@5 on train went from 48.9% with default BM25 to 74.8% with the reranked fusion, and each of the four steps was confirmed on dev. [Retrieval notes](docs/retrieval_notes.md)
- **Part of a gain was the metric.** About a third of the 9.7-point gain of the combined BM25 changes over the baseline came from leaving the abstract out of the ranking. The abstract is never annotated as evidence, so that part reflects the metric rather than better retrieval. [Details](docs/retrieval_notes.md#bm25-variants-planned-2026-11-17-before-any-run)
- **Reranking was the largest single step**: 7.4 points of Hit@5 over fusion [+5.6, +9.2], at about 1 s a question instead of 22 ms. [Details](docs/retrieval_notes.md#reranking-planned-2026-12-05-before-the-run)
- **Most of the missing answer points lie beyond retrieval.** On a fixed sample of 100 training papers, a perfect ranking of the ten paragraphs would add only 3.3 points of Answer-F1 [+1.5, +5.2]. [Details](docs/findings.md#answers)
- **Sonnet and Haiku scored lower.** On the same sample, Sonnet 5.5 and Haiku 5.5 scored 7.6 and 9.4 points less Answer-F1 than Opus 5.5, mostly on yes/no questions. [Details](docs/findings.md#answers)
- **A rule fixed in advance rejected a better-looking prompt.** A second prompt raised Answer-F1 on train and on dev, but lowered Evidence-F1 on dev by 1.2 points [−2.3, −0.0], so the test run used the first prompt. [Details](docs/answer_notes.md#prompt-v2-planned-2026-12-16-before-the-runs)

## Running it

Retrieval, the database, the API and the web page run on one computer, and answers come from the Claude API. [docs/usage.md](docs/usage.md) gives every command.

- **Without a key**: download QASPER, with its SHA-256 sums checked; process it; run the retrieval experiments and the two floors, and check them against their records with `--verify`; run the tests.
- **Answers need the Claude API**: sign in with `ant auth login`, or set `ANTHROPIC_API_KEY`. A new question costs about $0.015, and the server stops sending at its budget, $1 by default.
- **Not in the repository**: the data, and the stored responses of the experiments, since answers can quote the papers. An offline server answers only the questions whose responses are stored on its computer.
- **Docker**: once the data files are built, `docker compose up` starts PostgreSQL with pgvector, loads it, and serves the API and the web page at http://127.0.0.1:8000, offline. With `compose.online.yaml`, new questions are sent with the key.

## Limitations

- **One paper at a time**, from QASPER's papers only. Not planned: arbitrary PDF upload, OCR, cross-paper synthesis, multi-agent workflows, model fine-tuning.
- **The metrics count shared words and annotated paragraphs**, so they understate right answers in other words and supporting paragraphs that no annotator marked. The review by hand measured both, with one judge and 40 questions.
- **Not every label was reviewed.** Of the five sets of labels Claude made while reading misses and disagreements, the author reviewed two; the others are marked as not reviewed. The French of the web page was written by an AI assistant and has not been reviewed by the author or by a French speaker.
- **Slow, and for one user.** About 1 s of retrieval a question on the Mac's GPU and 7 s on the CPU in Docker, one question at a time, with no authentication and no streaming.
- **Test is not served.** The API loads the papers of train and dev only.
- **Not run from a fresh clone on another computer.** Each step was run during the project, and CI runs the lint and the tests on every pull request and every push to `main`.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/evidencerag/` | Library code, importable as `evidencerag` |
| `src/evidencerag/web/` | The web page: HTML, CSS and plain JavaScript, served as they are, without a build step |
| `scripts/` | Command-line entry points that call the library |
| `agents/` | Instructions for the agent that writes a brief of a paper |
| `deploy/` | What LangChain's Agent Server needs to run the agent |
| `tests/` | pytest tests |
| `Dockerfile`, `compose.yaml`, `compose.online.yaml` | The image and the services that `docker compose up` starts, offline; online with the second compose file |
| `docker/constraints.txt` | The versions of the libraries the image installs |
| `docs/usage.md` | Every command: setup, data, search, the API, the web page, Docker and the experiments |
| `docs/findings.md` | The results in full: test, train and dev, and what was built week by week |
| `docs/demo.md` | The demo video: how its papers and questions were chosen, its captions, how it was made, and its credits |
| `docs/data_notes.md` | Where the data comes from, what it looks like, and what the statistics imply |
| `docs/qasper_stats.md` | Generated statistics tables |
| `docs/qasper_processing.md` | Generated counts of the processed corpus and annotations |
| `docs/retrieval_notes.md` | Retrieval and evaluation design decisions, verification, findings and limitations |
| `docs/error_analysis.md` | Why the BM25 baseline misses, and what to try next |
| `docs/answer_notes.md` | Answer scoring and answer design decisions, checks, findings and limitations; serving them through the API, from PostgreSQL, with a query log, error handling and a web page |
| `docs/agent_notes.md` | The agent built with LangChain: what its requests hold, how they were made cheaper, what was left out, a version on Deep Agents, the agent on a server, how it compares with the fixed flow, and how LangSmith watches its new traces |
| `docs/results.md` | Generated summary of all recorded experiments |
| `experiments/` | One folder per experiment: configuration, results, code and data versions. `experiments/samples/` holds fixed samples of papers |
| `docs/weekly/` | Weekly log: what was done, what was found, what is next |
| `data/` | Local data files; git-ignored, never committed |
| `.github/workflows/ci.yml` | Lint and tests on every pull request and every push to `main` |
| `LICENSE` | The MIT license, for the code |

## Built with

Python 3.14; BM25 written in the package, with Snowball stemming; PyTorch and sentence-transformers, with Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B; Claude Opus 5.5 through the Anthropic SDK; FastAPI and uvicorn; PostgreSQL 18 with pgvector and psycopg; a web page in plain HTML, CSS and JavaScript; Docker Compose; pytest, ruff and GitHub Actions.

## Data and license

The papers, questions and annotations are those of [QASPER](https://arxiv.org/abs/2105.03011) v0.3 (Dasigi et al., 2021), under CC BY 4.0 according to its [dataset card](https://huggingface.co/datasets/allenai/qasper). [`scripts/download_qasper.py`](scripts/download_qasper.py) downloads them from the official archives and checks them; they are not redistributed here. The code is under the [MIT license](LICENSE).

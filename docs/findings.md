# Findings

The results summarised in the [README](../README.md), in full: the final figures on the held-out test split, the comparisons of retrieval and answer methods on train and their confirmation on dev, and what was built week by week. Every number comes from a recorded experiment in [`experiments/`](../experiments/). [results.md](results.md) has the tables of all experiments, and the notes on [retrieval](retrieval_notes.md) and [answers](answer_notes.md) give the decisions, checks and limitations.

## Final figures, on the held-out test split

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
- **Reviewed by hand.** The author judged 40 answered test questions, drawn at random from the 1,280 Claude answered, against the papers. 63 of their 64 citations support the answer at least in part, 31 of them fully, and 32 of the 40 answers are right (80% [68, 92]), 7 partly right and 1 wrong. The metrics understate both: 8 of the 31 fully supporting citations were marked by no annotator, and 11 of the 32 right answers score Answer-F1 below 0.5. Of 30 misses, labelled by Claude and reviewed by the author, 14 lack the evidence among the ten paragraphs, 9 are right but score low for added detail or other words, 6 have questionable references, and 1 is a wrong yes/no. One judge and small samples: [discussion](answer_notes.md#review-by-hand-of-the-final-run-planned-2026-12-17-before-the-reading).
- **Not comparable with the train and dev figures below.** Test questions have the most annotators of the three splits, and every score takes the best annotator, so every method scores highest on test, the floors included.
- **Scored like the official evaluator**, which gives the same numbers on every test run, by answer type too. The answer run cost $10.76.
- Records: [`experiments/2026-12-17_test-rerank-qwen3`](../experiments/2026-12-17_test-rerank-qwen3/), [`experiments/2026-12-17_test-answers-opus-v1-k10`](../experiments/2026-12-17_test-answers-opus-v1-k10/), [`experiments/2026-12-17_test-answers-refuse`](../experiments/2026-12-17_test-answers-refuse/) and [`experiments/2026-12-17_test-answers-top-paragraph`](../experiments/2026-12-17_test-answers-top-paragraph/). Discussion: [retrieval](retrieval_notes.md#final-run-on-test-planned-2026-12-17-before-the-run) and [answers](answer_notes.md#final-run-on-test-planned-2026-12-17-before-the-runs).

## Retrieval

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
- 2,098 of the 2,593 training questions and 888 of the 1,005 dev questions are scored. The others have no text evidence to retrieve (unanswerable, evidence only in figures or tables, or no evidence given) and are counted by reason in [docs/results.md](results.md).
- These numbers are for comparing retrieval methods; the final figures, from one run on test, are [above](#final-figures-on-the-held-out-test-split). Do not compare the train and dev columns with each other: most train questions have one annotator, most dev questions two or three, and a hit counts for any of them.
- About a third of the 9.7-point gain over the baseline comes from leaving the abstract out of the ranking. The abstract is never annotated as evidence, so that part reflects the metric rather than better retrieval; the answer step will receive the abstract separately. Discussion: [docs/retrieval_notes.md](retrieval_notes.md#bm25-variants-planned-2026-11-17-before-any-run).
- Dense retrieval beats the combined BM25 by 3.7 points of Hit@5 [+1.3, +6.1] on the same questions. The two disagree on almost a third of the questions, and in 10 of 20 sampled questions that only BM25 gets (5 of them borderline), dense retrieval had returned a paragraph that answers but was not marked. Discussion: [docs/retrieval_notes.md](retrieval_notes.md#dense-retrieval-planned-2026-11-17-before-the-run).
- Fusing the two rankings adds 5.1 points [+3.4, +6.8] over dense retrieval alone, without tuning: it keeps about two thirds of the questions only one of them gets, and almost all that both get. Discussion: [docs/retrieval_notes.md](retrieval_notes.md#rank-fusion-planned-2026-11-21-before-the-run).
- Reranking the first 20 fused results adds 7.4 points [+5.6, +9.2] over fusion, the largest single step so far, at about 1 s per question instead of 22 ms. Most of the gain is evidence moved up from ranks 6 to 20, including 178 of the 504 questions both components missed (fusion: 41). It did not visibly fix the failure it was chosen for: of 10 questions where dense retrieval had returned on-topic paragraphs that do not answer (labelled by the AI assistant, not yet reviewed by the author), it gets 5 (fusion: 7). Discussion: [docs/retrieval_notes.md](retrieval_notes.md#reranking-planned-2026-12-05-before-the-run).
- On dev, run once with every setting fixed on train, the ranking carries over: the six methods come in the same order, and each of the four steps (combined BM25 over the baseline, dense retrieval over the combined BM25, fusion over dense retrieval, reranking over fusion) is confirmed, with Hit@5 differences of +4.6 to +6.3 points. Discussion: [docs/retrieval_notes.md](retrieval_notes.md#confirmation-on-dev-planned-2026-12-05-before-the-runs).
- Records: [`experiments/2026-12-05_rerank-qwen3`](../experiments/2026-12-05_rerank-qwen3/), [`experiments/2026-11-21_fusion-rrf`](../experiments/2026-11-21_fusion-rrf/), [`experiments/2026-11-17_dense-qwen3`](../experiments/2026-11-17_dense-qwen3/), [`experiments/2026-11-17_bm25-combined`](../experiments/2026-11-17_bm25-combined/), [`experiments/2026-11-15_bm25-baseline`](../experiments/2026-11-15_bm25-baseline/), [`experiments/2026-11-15_random-baseline`](../experiments/2026-11-15_random-baseline/), one folder for each single change, and one `experiments/2026-12-05_dev-*` folder for each dev confirmation. All tables: [docs/results.md](results.md). Discussion: [docs/retrieval_notes.md](retrieval_notes.md).
- Why BM25 misses: [docs/error_analysis.md](error_analysis.md). For 30.8% of the misses the question shares no content word with any evidence paragraph. In a hand-labelled sample, some misses look like incomplete annotation rather than retrieval failure; those labels were made by an AI assistant and reviewed by the author.

## Answers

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
- Records: [`experiments/2026-12-11_answers-opus-v1-k10`](../experiments/2026-12-11_answers-opus-v1-k10/), [`experiments/2026-12-05_answers-refuse`](../experiments/2026-12-05_answers-refuse/), [`experiments/2026-12-05_answers-top-paragraph`](../experiments/2026-12-05_answers-top-paragraph/), one `experiments/2026-12-*_answers-*-sample` folder for each run on the sample, one `experiments/2026-12-16_dev-answers-*` folder for each dev run, and [`experiments/2026-12-16_answers-opus-v2-k10`](../experiments/2026-12-16_answers-opus-v2-k10/) for prompt v2 on train. All tables: [docs/results.md](results.md). Discussion: [docs/answer_notes.md](answer_notes.md), with the dev runs and prompt v2 in their own sections, [confirmation on dev](answer_notes.md#confirmation-on-dev-planned-2026-12-16-before-the-runs) and [prompt v2](answer_notes.md#prompt-v2-planned-2026-12-16-before-the-runs).

## What was built, week by week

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

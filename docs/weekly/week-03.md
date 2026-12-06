# Week 3

## Done

- Dense retrieval with Qwen3-Embedding-0.6B: paragraph vectors computed once per split on the GPU and stored outside git, checked against the paragraph text and every setting that changes the numbers. Tests run without PyTorch.
- Recorded experiment compared in pairs with the combined BM25 of week 2; prediction and reading categories committed before the run.
- 40 questions where the two methods disagree read and labelled by Claude (AI assistant); not yet reviewed by me.
- Reciprocal rank fusion of the combined BM25 and dense retrieval, recorded and compared in pairs with dense retrieval; prediction committed before the run (run on 2026-12-04, after a break from 2026-11-22).
- Reranking of the first 20 fused results with Qwen3-Reranker-0.6B, recorded and compared in pairs with fusion; prediction committed before the run (run on 2026-12-05).
- Confirmation on dev: the six main configurations run once on dev, unchanged; the runner refuses a dev run that differs from its train experiment in any setting. Prediction committed before the runs.

## Findings

- Dense retrieval: Hit@5 62.2% [60.2, 64.5] against 58.5% for the combined BM25, a paired difference of +3.7 points [+1.3, +6.1]. Smaller than the 5 to 12 points predicted before the run.
- The two methods disagree on 654 of 2,098 questions: dense retrieval alone succeeds on 366, BM25 alone on 288. Always picking the right one would give 76.0%.
- Dense retrieval wins on wording mismatch and distractors, the two failure types found in the BM25 error analysis.
- Its losses are not about exact names or numbers, contrary to the prediction. Half are paragraphs on the right topic that do not answer; in the other half a returned paragraph answers but was not marked.
- GPU float32 gives the same vectors as the CPU, so using the GPU did not cost reproducibility; half precision would have.
- Fusion: Hit@5 67.3% [65.3, 69.7], +5.1 points [+3.4, +6.8] over dense retrieval, with no tuning. It keeps 66.7% of the dense-only and 67.0% of the BM25-only questions, 99.5% of those both get, and rescues 8.1% of those both miss.
- All seven fusion predictions were right, after two runs whose size was misjudged: predicting from measured disagreement is easier than predicting from expectations about a method.
- Reranking: Hit@5 74.8% [72.7, 76.8], +7.4 points [+5.6, +9.2] over fusion, and Recall@5 +7.4 too. The largest single step so far, at about 1 s per question against 22 ms.
- Most of the gain is evidence moved up from ranks 6 to 20: 178 of the 504 questions both components missed now hit (fusion: 41). The reranker sides with dense retrieval: it keeps 81.4% of the dense-only questions but 69.1% of the BM25-only ones.
- Two of six reranking predictions were wrong, both about where it helps: Hit@1 rose less than Hit@5 (+4.7 against +7.4), and of the 10 labelled "similar but not answering" questions it gets 5, fewer than fusion's 7.
- On dev the ranking carries over: the six methods come in the same order, and all four steps are confirmed (Hit@5 +6.3, +5.7, +5.2 and +4.6 points). The reranked fusion reaches 77.7% [74.5, 80.6] on dev.
- Four of six dev predictions right. Wrong: dense retrieval against the combined BM25 was confirmed, not unresolved as predicted, and the reranked fusion landed 0.3 points under the predicted 78% to 86%.

## Blockers

- None.

## Next

- Review the 40 disagreement labels (`experiments/2026-11-17_dense-qwen3/disagreement_labels.json`).
- Week 4: answers with citations and insufficient-evidence handling, behind an API.

# Week 3

## Done

- Dense retrieval with Qwen3-Embedding-0.6B: paragraph vectors computed once per split on the GPU and stored outside git, checked against the paragraph text and every setting that changes the numbers. Tests run without PyTorch.
- Recorded experiment compared in pairs with the combined BM25 of week 2; prediction and reading categories committed before the run.
- 40 questions where the two methods disagree read and labelled by Claude (AI assistant); not yet reviewed by me.
- Reciprocal rank fusion of the combined BM25 and dense retrieval, recorded and compared in pairs with dense retrieval; prediction committed before the run (run on 2026-12-04, after a break from 2026-11-22).

## Findings

- Dense retrieval: Hit@5 62.2% [60.2, 64.5] against 58.5% for the combined BM25, a paired difference of +3.7 points [+1.3, +6.1]. Smaller than the 5 to 12 points predicted before the run.
- The two methods disagree on 654 of 2,098 questions: dense retrieval alone succeeds on 366, BM25 alone on 288. Always picking the right one would give 76.0%.
- Dense retrieval wins on wording mismatch and distractors, the two failure types found in the BM25 error analysis.
- Its losses are not about exact names or numbers, contrary to the prediction. Half are paragraphs on the right topic that do not answer; in the other half a returned paragraph answers but was not marked.
- GPU float32 gives the same vectors as the CPU, so using the GPU did not cost reproducibility; half precision would have.
- Fusion: Hit@5 67.3% [65.3, 69.7], +5.1 points [+3.4, +6.8] over dense retrieval, with no tuning. It keeps 66.7% of the dense-only and 67.0% of the BM25-only questions, 99.5% of those both get, and rescues 8.1% of those both miss.
- All seven fusion predictions were right, after two runs whose size was misjudged: predicting from measured disagreement is easier than predicting from expectations about a method.

## Blockers

- None.

## Next

- Review the 40 disagreement labels (`experiments/2026-11-17_dense-qwen3/disagreement_labels.json`).
- Reranking of the fused top results; then choose the retrieval method on train and confirm it once on dev.

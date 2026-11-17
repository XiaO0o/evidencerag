# Week 2

## Done

- Retrieval evaluation: Hit@k and Evidence Recall@k under the rules fixed in week 1, bootstrap intervals over papers, one recorded folder per experiment in `experiments/`, generated summary in `docs/results.md`.
- First recorded results on train: the BM25 baseline and a random-order baseline.
- Evidence mapping and the roles of train, dev and test were already done in week 1.
- Error analysis of the BM25 misses: automatic statistics for all 1,073 misses, and 40 misses (20 near, 20 far) read and labelled. The labels were made by Claude (AI assistant); I reviewed all 40 and changed none (`docs/error_analysis.md`).
- Three BM25 variants chosen from the error analysis, each recorded and compared with the baseline on the same questions, then their combination. The keep rule and a prediction for each run were committed before the run.
- Paired comparison in the evaluation script, and a script that follows the labelled misses through later experiments.

## Findings

- BM25 with default parameters: Hit@5 48.9% [46.8, 51.1] and Recall@5 39.7% [37.7, 41.8] on 2,098 train questions. Chance level is 18.4% and 12.5%.
- Hit@5 rises with the number of evidence paragraphs (46.5% for one, 63.5% for six or more) while Recall@5 falls (46.3% to 12.9%). Hit alone would have hidden that questions needing several paragraphs are served worst.
- The abstract is among the top five for 57.8% of questions and ranked first for 20.4%, and it is never evidence. Leaving it out of the ranking adds 3.2 points of Hit@5.
- For 19% of questions the first evidence paragraph is at ranks 6 to 10: within reach of reranking.
- The two ways of combining annotators that were weighed against each other turned out to be the same thing: Hit@k is 1 exactly when the best Recall@k is above 0.
- Checking the evaluation against cases with a known answer (exact chance level, a retriever given the evidence) was cheap and is what makes the first number believable.
- 30.8% of the misses share no content word with any of their evidence paragraphs, against 2.1% of the hits. That part is out of reach for any keyword method.
- 400 of the 1,073 misses have evidence at ranks 6 to 10, within reach of a reranker; the other 673 need a better first-stage retriever.
- The abstract and very short lines appear in the top five as often for hits as for misses, so they are not what causes the misses, contrary to what the two hand-picked examples in week 1 suggested.
- In the labelled sample, 14 of 40 misses may not be retrieval failures: a returned paragraph answers the question, or the marked evidence does not. If that holds, Hit@5 on train is pessimistic by more than ten points, and method comparisons need a second look at misses.
- Stemming, section headings and leaving the abstract out of the ranking each met the keep rule. Together: Hit@5 58.5% [56.4, 60.8] against 48.9%, a paired difference of +9.7 points [+7.8, +11.4]. This is the BM25 method for week 3.
- About a third of that gain is the abstract leaving the ranking. It is never evidence, so the metric can only reward its removal; the gain reflects the metric, not better retrieval.
- Net gains hide movement: stemming gained 195 questions and lost 116 for its +3.8 points.
- Six of nine written predictions were right. The two effects that could only be guessed were both underestimated; the one calculated in advance was right.
- With all three changes, 14 of the 40 labelled misses reach the top five. What remains of wording mismatch is mostly different words for the same thing, which keyword matching cannot fix.

## Blockers

- None.

## Next

- Week 3: dense retrieval, compared with the combined BM25 on train in the same paired way. Before concluding, read some of its misses, since a method that finds differently worded answers is more exposed to incomplete annotation.

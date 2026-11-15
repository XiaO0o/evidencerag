# Week 2

## Done

- Retrieval evaluation: Hit@k and Evidence Recall@k under the rules fixed in week 1, bootstrap intervals over papers, one recorded folder per experiment in `experiments/`, generated summary in `docs/results.md`.
- First recorded results on train: the BM25 baseline and a random-order baseline.
- Evidence mapping and the roles of train, dev and test were already done in week 1.

## Findings

- BM25 with default parameters: Hit@5 48.9% [46.8, 51.1] and Recall@5 39.7% [37.7, 41.8] on 2,098 train questions. Chance level is 18.4% and 12.5%.
- Hit@5 rises with the number of evidence paragraphs (46.5% for one, 63.5% for six or more) while Recall@5 falls (46.3% to 12.9%). Hit alone would have hidden that questions needing several paragraphs are served worst.
- The abstract is among the top five for 57.8% of questions and ranked first for 20.4%, and it is never evidence. Its cost in the metrics is not recorded yet.
- For 19% of questions the first evidence paragraph is at ranks 6 to 10: within reach of reranking.
- The two ways of combining annotators that were weighed against each other turned out to be the same thing: Hit@k is 1 exactly when the best Recall@k is above 0.
- Checking the evaluation against cases with a known answer (exact chance level, a retriever given the evidence) was cheap and is what makes the first number believable.

## Blockers

- None.

## Next

- Read failure cases: questions where no evidence is in the top five.
- Record experiments for BM25 variants on train, starting with the abstract left out of the ranking.

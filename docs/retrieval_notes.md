# Retrieval notes

## BM25 baseline (decided 2026-11-12)

Code: `src/evidencerag/bm25.py` (scoring) and `src/evidencerag/retrieval.py` (search over one paper). Try it with `python scripts/search.py <paper_id> "<question>"`.

The baseline is evaluated in [Retrieval evaluation](#retrieval-evaluation-decided-2026-11-15) below. The two examples at the end of this section were written before any evaluation existed and are kept as they were.

### Decisions

| Decision | Choice | Reason |
| --- | --- | --- |
| Implementation | Written in this repository, about 40 lines | Every term of the formula can be explained and tested; no runtime dependency |
| Scope of the index | One index per paper, built at query time | The product searches one chosen paper. A term's rarity should be measured in that paper: "sentiment" is rare in the whole corpus but in every paragraph of a sentiment paper |
| Tokenizer | Lower-case, keep runs of ASCII letters and digits | The simplest defensible choice. Stop-word removal and stemming are left as options to be compared once there is an evaluation |
| Parameters | `k1 = 1.5`, `b = 0.75` | Common defaults. Tuning needs an evaluation and is done on train only |
| IDF form | `ln(1 + (N - n + 0.5) / (n + 0.5))` | Never negative, so a term found in most paragraphs cannot lower a score |
| Query terms | Each distinct term counts once | Repeating a word in the question should not change the ranking |
| Zero scores | Paragraphs sharing no term with the question are not returned | Returning them would present arbitrary paragraphs as results. The list can be shorter than five, or empty |
| Ties | Order of the paper | Deterministic output |
| Abstract | Searched like any other unit | It is part of the corpus; how often it takes a top-5 place is to be measured |

### Verification

- Unit tests compare scores with values worked out by hand (`tests/test_bm25.py`).
- Checked once against an independent implementation, `bm25s` 0.3.16 with `method="lucene"`, on 100 randomly chosen train papers and their 291 questions: the same top-1 unit and the same top-5 order for all 291, scores equal to within 1.3e-7 after accounting for the constant factor `k1 + 1` that `bm25s` leaves out. This comparison is not part of the test suite, to avoid adding numpy and scipy as dependencies for one check.
- `rank_bm25` was not used as the reference: its IDF, `ln((N - n + 0.5) / (n + 0.5))`, is a different formula and goes negative for common terms.

### Known limitations

- A paper with very few units gives almost meaningless rarity statistics.
- Non-ASCII text is dropped by the tokenizer; a few papers quote other languages.
- Placeholders such as `BIBREF0` are indexed as ordinary tokens. They do not match questions but add to paragraph length.
- Short paragraphs benefit from length normalisation and can outrank longer, more informative ones (see the second example).
- Keyword matching cannot bridge different wording: a question about "size" does not match a paragraph that only gives numbers.

### Two examples, not an evaluation

Both questions come from the paper read by hand in the data notes, so the annotated evidence is known.

`What is the seed lexicon?` (paper `1909.00694`): the annotated paragraph `1909.00694:s04:p001` is ranked 4th of 5. The three units above it also contain "seed" and "lexicon"; the first is a long results paragraph that repeats both words.

`How big is the Japanese data?` (same paper): none of the annotated text evidence is in the top 5. Rank 2 is the abstract, and ranks 3 to 5 are one-line paragraphs that introduce an equation and happen to contain "data" and "is". The sizes are stated with words such as "million" and "pairs", which the question does not use, and partly in tables.

## Retrieval evaluation (decided 2026-11-15)

Code: `src/evidencerag/evaluation.py`. Experiments are run with `scripts/evaluate_retrieval.py` and recorded in [`experiments/`](../experiments/); all tables are in [results.md](results.md). Which questions are scored and how annotators are combined was fixed earlier in [data_notes.md](data_notes.md).

### What is measured

For one question, the system returns a ranked list of paragraphs and an annotator marked a set of evidence paragraphs.

| Metric | Meaning | Question it answers |
| --- | --- | --- |
| Hit@5 | 1 if at least one evidence paragraph is among the first five returned | Was anything useful found? |
| Evidence Recall@5 | Share of the evidence paragraphs that are among the first five returned | Was enough found to answer? |

Both are averaged over the scored questions. Hit@1, 3, 10 and Recall@1, 3, 10 are reported as supporting numbers.

### Decisions

| Decision | Choice | Reason |
| --- | --- | --- |
| Several annotators | Best value over annotators, for each metric | Different paragraphs can support a correct answer. Taking the best per metric and taking one best annotator for both metrics give the same numbers, because Hit@k is 1 exactly when the best Recall@k is above 0; a test checks this |
| Abstract | Counted as returned like any other unit; how often it is in the top five is reported | Including it in the corpus was a choice, so its cost belongs in the result |
| Intervals | Percentile bootstrap, 1,000 resamples of papers, fixed seed | Questions about one paper share its difficulty; resampling questions would give intervals that are too narrow |
| Records | One folder per experiment in `experiments/`, never overwritten; a generated summary | Every number can be traced to a config, a code commit and data checksums |
| Supporting numbers | Results by number of evidence paragraphs; other cut-offs; the best reachable recall | To see whether Hit hides incomplete retrieval, and how far down the evidence is |

### How the evaluation itself was checked

An evaluation with a bug produces confident wrong numbers, so it was tested against cases where the right answer is known.

- **Chance level.** For a random ranking the expected Hit@k can be computed exactly from the number of units in each paper and the number of evidence paragraphs. Exact values on train: 4.0%, 11.4%, 18.3%, 33.4% for k = 1, 3, 5, 10. The random-order experiment gives 4.1%, 11.2%, 18.4%, 33.7%, each inside its interval.
- **Perfect retrieval.** A retriever that is handed the evidence reaches Hit@k of 100% and a Recall@k equal to the best reachable recall at every cut-off.
- **Independent recount.** Hit@5 and Recall@5 recomputed from the per-question output with separate code equal the recorded values.
- **Counts.** 2,098 questions scored and 271 / 139 / 3 / 82 not scored, the numbers the statistics script and the processing script each found on their own.
- **Repeatability.** `--verify` re-runs an experiment and compares it with the record; both experiments come out identical.

The first three checks were run once by hand and are not part of the test suite. The unit tests cover the metric definitions, the annotator rule, the resampling by paper and the summary, on examples small enough to compute by hand.

### First results: BM25 baseline on train

Recorded in [`2026-11-15_bm25-baseline`](../experiments/2026-11-15_bm25-baseline/) and [`2026-11-15_random-baseline`](../experiments/2026-11-15_random-baseline/). 2,098 of 2,593 train questions are scored, from 823 papers.

| Method | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Recall@5 | Recall@10 |
| --- | --- | --- | --- | --- | --- | --- |
| BM25, default parameters | 13.7% | 35.6% | 48.9% [46.8, 51.1] | 67.9% | 39.7% [37.7, 41.8] | 58.0% |
| Random order | 4.1% | 11.2% | 18.4% [16.7, 20.1] | 33.7% | 12.5% [11.2, 13.8] | 24.6% |

What the numbers show:

1. **BM25 retrieves, and is far from enough.** It is well above chance and the intervals do not come close to overlapping. For about half of the questions, though, no evidence paragraph is among the five returned.
2. **A lot of evidence sits just below the cut-off.** Hit@10 is 67.9% against 48.9% at five: for 19% of the questions the first evidence paragraph is at ranks 6 to 10. That is what reranking can recover; evidence outside the top ten needs a different first-stage retriever.
3. **Hit hides incomplete retrieval.** By number of evidence paragraphs (1 / 2 / 3 to 5 / 6 or more; 1,438 / 366 / 231 / 63 questions), Hit@5 goes up, 46.5% / 50.5% / 56.7% / 63.5%, while Recall@5 goes down, 46.3% / 29.9% / 21.4% / 12.9%. More evidence means more chances to hit one paragraph and less chance to collect all of them. Questions needing several paragraphs look best on Hit and are served worst.
4. **The abstract takes a slot in most result lists.** It is among the top five for 57.8% of the questions and ranked first for 20.4%, and it is never annotated as evidence. What this costs in Hit@5 and Recall@5 has not been recorded as an experiment yet.
5. **The cut-off costs about one point of recall.** The best reachable Recall@5 is 98.9%, because some evidence sets have more than five paragraphs.
6. **Empty results are rare.** BM25 returns fewer than five units for 1.0% of the questions and none for 0.1% (3 questions).

What the numbers do not show:

- **Final quality.** They are from the training split, where 97% of the questions have one annotator. A paragraph that supports the answer but was not marked counts as a miss, so the absolute values understate retrieval quality. They are for comparing methods with each other.
- **Anything about dev or test.** Scores on dev will be higher for the same method, because the best of several annotators is taken. Results must always name the split.
- **Answer quality.** Nothing is generated yet.
- **A tuned system.** Parameters are defaults and the text is uncleaned.

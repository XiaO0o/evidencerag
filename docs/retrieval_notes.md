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
4. **The abstract takes a slot in most result lists.** It is among the top five for 57.8% of the questions and ranked first for 20.4%, and it is never annotated as evidence. What this costs was recorded on 2026-11-17: leaving it out adds 3.2 points of Hit@5 (see BM25 variants below).
5. **The cut-off costs about one point of recall.** The best reachable Recall@5 is 98.9%, because some evidence sets have more than five paragraphs.
6. **Empty results are rare.** BM25 returns fewer than five units for 1.0% of the questions and none for 0.1% (3 questions).

What the numbers do not show:

- **Final quality.** They are from the training split, where 97% of the questions have one annotator. A paragraph that supports the answer but was not marked counts as a miss, so the absolute values understate retrieval quality. They are for comparing methods with each other.
- **Anything about dev or test.** Scores on dev will be higher for the same method, because the best of several annotators is taken. Results must always name the split.
- **Answer quality.** Nothing is generated yet.
- **A tuned system.** Parameters are defaults and the text is uncleaned.

## BM25 variants (planned 2026-11-17, before any run)

The [error analysis](error_analysis.md) of the baseline points to three changes inside BM25. Each is run as its own experiment on train and compared with the baseline on the same questions. This section, the experiment configs and their predictions were committed before any of the three was run.

### Changes tested

| Experiment | Change | Aimed at |
| --- | --- | --- |
| [`2026-11-17_bm25-stem`](../experiments/2026-11-17_bm25-stem/) | Question and paragraph words reduced to their stem ("datasets" and "dataset" both become "dataset") | Wording mismatch where only the word form differs |
| [`2026-11-17_bm25-no-abstract`](../experiments/2026-11-17_bm25-no-abstract/) | The abstract is left out of the ranking and of the BM25 statistics | The result slot the abstract takes in most lists |
| [`2026-11-17_bm25-section-names`](../experiments/2026-11-17_bm25-section-names/) | Each unit's section heading is put in front of its text for scoring; results still show the unit's own text | Evidence whose heading uses the question's words |

### Decisions

1. **Stemmer: Snowball English** (also called Porter2), from the `snowballstemmer` package, versions 3.1.x. It is the standard algorithm for English retrieval and is pure Python. A plural-only rule written here would miss forms such as "outperforming"; NLTK would add a large dependency for one function. The version is pinned to one minor release and recorded in `run.json`, because a new release could stem some words differently.
2. **The abstract leaves the ranking but not the system.** The answer step (week 4) will always receive the abstract separately, so leaving it out of the five result slots loses nothing. Its effect on the metrics is mostly an artefact: the abstract is never annotated as evidence, so removing it can only raise Hit@k. The decision rests on the system design, not on the score, and the gain will be reported as such.
3. **Section names: the full heading path**, such as "Experiments ::: Datasets". Higher levels carry information too; within one paper, words shared by every paragraph of a section get a low weight anyway.
4. **One change per experiment, compared in pairs.** A variant's config names the baseline in `compare_with`. The evaluation script re-runs the baseline, checks that it reproduces its record, and stores in `results.json` the difference on every question, with a 95% interval from 1,000 resamples of papers (seed 0) that draw the same papers for both runs, and the number of questions whose Hit@5 was gained and lost. Separate intervals that overlap do not show that two methods are equal; the interval of the difference is the one that answers the question.
5. **Keep rule, fixed now:** a change is kept when the interval of its Hit@5 difference lies above zero and the interval of its Recall@5 difference does not lie entirely below zero. Implemented as `meets_keep_rule` in `src/evidencerag/evaluation.py`.
6. **Combination.** If more than one change is kept, they are combined and recorded as one more experiment, which must also meet the keep rule against the baseline; if it does not, the kept change with the larger Hit@5 difference is used. The result is the BM25 method compared with dense retrieval in week 3. If no change is kept, the baseline stays.
7. **Not in this round:** tuning k1 and b, removing stop words. Dev is not used; it is kept for confirming the final retrieval choice once (see [data_notes.md](data_notes.md)).

### Predictions, written before the runs

Also stored in each experiment's `config.json`.

- **Stemming:** small gain, Hit@5 up by 0.5 to 3 points. Some questions are lost to new distractors. Evidence that is never returned becomes rarer than the baseline's 96 questions. At least two of the four labelled word-form misses (sample questions 2, 31, 33, 38) reach the top five.
- **No abstract:** Hit@5 up by about 3.3 points with almost no question lost. This one was computed in advance by deleting the abstract from the baseline's full rankings: 69 misses become hits and no hit becomes a miss. The run will differ slightly because the abstract also leaves the term statistics.
- **Section names:** uncertain, within 1.5 points of the baseline either way, with many questions both gained and lost.

### Checks of the comparison itself

Run once by hand on copies of the recorded experiments, not part of the test suite:

- The baseline with every new option written out at its default, compared with the baseline: difference exactly zero, interval [0, 0], no question gained or lost. Its top ten results are identical to the recorded baseline run for all 2,098 questions.
- The random baseline compared with BM25: −30.5 points of Hit@5, equal to the difference of the two recorded results (18.4% and 48.9%), with an interval of [−33.3, −27.8]. Random order still beats BM25 on 180 questions while losing 819: a net difference hides a lot of movement in both directions.
- A baseline record changed by one point is detected, and the comparison refuses to run. So does a baseline with different cut-offs.

### Results (run 2026-11-17)

Each single change was run from commit `544f083`, the combination from `5fd1645`; each config and its prediction were committed before its run. All differences are paired, against the baseline, on the same 2,098 train questions.

| Experiment | Hit@5 | Recall@5 | Hit@5 difference | Recall@5 difference | Gained | Lost | Keep rule |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 48.9% [46.8, 51.1] | 39.7% [37.7, 41.8] | | | | | |
| Stemming | 52.6% [50.6, 55.0] | 43.0% [41.0, 45.2] | +3.8 [+2.2, +5.3] | +3.4 [+2.1, +4.7] | 195 | 116 | met |
| No abstract | 52.0% [49.9, 54.3] | 42.8% [40.7, 44.9] | +3.2 [+2.4, +4.0] | +3.1 [+2.4, +3.9] | 71 | 4 | met |
| Section names | 50.8% [48.6, 53.0] | 41.4% [39.4, 43.5] | +2.0 [+1.0, +3.0] | +1.8 [+1.0, +2.7] | 72 | 31 | met |
| **All three combined** | **58.5% [56.4, 60.8]** | **48.4% [46.4, 50.6]** | **+9.7 [+7.8, +11.4]** | **+8.7 [+7.1, +10.3]** | 300 | 97 | met |

Differences are in percentage points. Gained and lost count questions whose Hit@5 changed. Full tables: [results.md](results.md); evidence ranks and the labelled misses in each run: [`rank_changes.md`](../experiments/2026-11-15_bm25-baseline/rank_changes.md).

**Decision.** By rules 5 and 6, all three changes are kept and the combination, which also meets the keep rule, is the BM25 method for week 3: Snowball stemming, section headings in the scored text, the abstract left out of the ranking. The 2026-11-15 baseline stays recorded as the reference.

#### Predictions against results

| Prediction | Result | |
| --- | --- | --- |
| Stemming: Hit@5 up by 0.5 to 3 points | +3.8 | wrong, gain underestimated |
| Stemming: some questions lost | 116 lost | right |
| Stemming: evidence never returned for fewer than 96 questions | 45 | right |
| Stemming: at least two of the labelled word-form misses 2, 31, 33, 38 reach the top five | three (2, 31, 38); 33 reaches rank 6 | right |
| No abstract: about +3.3, almost no question lost | +3.2, 4 lost | right |
| Section names: within 1.5 points either way | +2.0 | wrong, gain underestimated |
| Combination: Hit@5 7 to 10 points up, about 56% to 59% | +9.7, 58.5% | right |
| Combination: more questions lost than any single run (over 116) | 97 | wrong |
| Combination: evidence never returned for fewer than 45 questions | 34 | right |

Six of nine right. The two changes whose effect could not be computed in advance were both underestimated. The no-abstract prediction was right because it was a calculation, not a guess.

#### What the numbers show

1. **Together the changes add almost ten points.** Hit@5 rises from 48.9% to 58.5% and Recall@5 from 39.7% to 48.4%. Hit@1 rises from 13.7% to 22.1% and Hit@10 from 67.9% to 76.5%, so the gain is not confined to the cut-off at five.
2. **About a third of the gain is the abstract, and that third measures the metric, not retrieval.** On its own, leaving out the abstract adds 3.2 points while gaining 71 questions and losing 4: it moves the rest of every list up by one place. The abstract is never annotated as evidence, so the metric can only reward its removal. The changes that alter what is retrieved, stemming and section headings, account for roughly the other six points; this split is approximate because the effects do not add exactly.
3. **Stemming does the most and moves the most.** Its net +3.8 points is 195 questions gained minus 116 lost. Merging word forms recovers evidence that shared no token with the question (never returned: 96 to 45) but also creates new matches with other paragraphs. Of the four labelled misses where only the word form differed, three now reach the top five; in question 38 the evidence goes from never returned to rank 3.
4. **Section headings help more than expected.** +2.0 points, 72 gained and 31 lost. A heading such as "Datasets" carries the words a question uses to point at a part of the paper.
5. **The combination loses fewer questions than stemming alone** (97 against 116), contrary to the prediction. A look at the per-question output suggests why: many of stemming's losses are evidence pushed just below the cut-off with the abstract above it, and leaving out the abstract gives some of them back. This has not been recorded as a separate measurement.
6. **The labelled misses moved as the error analysis expected, but only partly.** With the combination, 14 of the 40 labelled misses of the baseline reach the top five: 5 of 15 wording mismatches, 4 of 9 distractor cases, 4 of 14 questionable annotations and the one generic question. The wording mismatches that remain are mostly the other kind, different words for the same thing (question 28 is at rank 76), which only a method that matches meaning can reach.

#### What the numbers do not show

- **That BM25 is now good.** Four in ten train questions still have no evidence in the top five. The large remaining gap is the reason for dense retrieval in week 3.
- **Anything about dev or test.** As before, these are train numbers with one annotator for most questions, and the changes were chosen on train.
- **That every gain is real.** Three single changes were tested, so one could pass by chance; the lowest lower bound of the three Hit@5 intervals is +1.0 points, which makes that unlikely. Questions where a returned paragraph answers but was not marked are still counted as misses, as in the baseline.
- **Cost.** Stemming makes retrieval slower, 0.83 ms per question for the combination against 0.57 ms, which does not matter at this scale.

## Dense retrieval (planned 2026-11-17, before the run)

The combined BM25 still misses four in ten train questions, and what remains of wording mismatch in the labelled sample is mostly different words for the same thing. Dense retrieval compares meaning instead of words: an embedding model turns the question and each paragraph into vectors, and the paper's paragraphs are ranked by cosine similarity to the question. Paragraph vectors do not depend on the question, so they are computed once per split and stored under `data/embeddings/` (not committed); only the question is embedded when it is asked.

Experiment: [`2026-11-17_dense-qwen3`](../experiments/2026-11-17_dense-qwen3/), compared in pairs with [`2026-11-17_bm25-combined`](../experiments/2026-11-17_bm25-combined/).

### Decisions

1. **Model: [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)** (Apache 2.0, 0.6 billion parameters, 1,024-dimensional vectors), pinned to revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`. Chosen over `bge-small-en-v1.5` (33 million parameters) for strength, at the cost of speed. The model runs as published: no custom code from the model repository.
2. **Apple GPU (MPS), float32.** Measured once by hand on 512 random train paragraphs: 33 paragraphs per second on the GPU in float32, 74 in half precision, 7 on the CPU. GPU float32 vectors equal CPU float32 vectors (lowest cosine between the two 1.00000 on 128 paragraphs), so the record can be reproduced on a CPU, only more slowly; half precision would be twice as fast but gives slightly different vectors (lowest cosine 0.998 for bfloat16). Embedding the 47,770 train units takes about 25 minutes.
3. **Paragraph text only.** Section headings helped BM25; for dense retrieval they would be a separate variant, one change at a time.
4. **The abstract is left out of the ranking**, as for the combined BM25. Both methods fill the same five slots with body paragraphs, and the answer step will receive the abstract separately.
5. **Question instruction.** The model expects queries to start with a one-sentence task description, and its card reports 1% to 5% better results with a task-specific one. Written once, not tuned: "Given a question about a scientific paper, retrieve the paragraphs of that paper that answer the question". Paragraphs get no instruction.
6. **Length limit 1,024 tokens.** 6 train units are longer and are cut short; 84 exceed 512.
7. **Left padding.** The model takes the vector of the last token, so short texts in a batch are padded on the left, as its card asks. Checked: a text gets the same vector alone and in a batch with a long text.
8. **Stored vectors are checked.** Each stored vector carries a hash of its paragraph's text, and the store's folder name is derived from every setting that changes the numbers (model, revision, length limit, device, precision). A changed paragraph or setting is an error, not a silent reuse.
9. **Paired comparison with the combined BM25**, as for the BM25 variants: interval of the difference from 1,000 resamples of papers (seed 0), questions gained and lost.
10. **Reading after the run.** 20 questions that dense retrieval gets and BM25 misses, and 20 the other way round, drawn with seed 0, labelled by Claude (AI assistant) and reviewed by the author. Categories, fixed now:
    - BM25 misses, dense hits: wording mismatch, outscored by a distractor, other (as in the error analysis).
    - Dense misses, BM25 hits: *exact term* (the question hinges on a name, number, acronym or rare term that BM25 matches literally), *similar but not answering* (dense prefers paragraphs on the same topic that do not answer), *annotation questionable* (a returned paragraph answers but was not marked), *other*.

### Prediction, written before the run

Also stored in the experiment's `config.json`.

- Better than the combined BM25: Hit@5 5 to 12 points higher (about 63% to 70%), with the interval of the difference above zero, and Recall@5 up by a similar amount.
- Many questions move both ways: over 300 gained and over 150 lost, the losses mostly questions that hinge on an exact name, number or acronym.
- Of the 10 labelled wording-mismatch misses that the combined BM25 still misses (questions 1, 3, 9, 13, 21, 26, 27, 28, 33, 37), at least 5 reach the top five.

### Results (run 2026-11-17)

Paragraph vectors were built from commit `09f3932` in 22 minutes on the GPU (47,770 units, 6 truncated); the run was made from the same commit, and its config and prediction were committed before it. Record: [`2026-11-17_dense-qwen3`](../experiments/2026-11-17_dense-qwen3/).

| Method | Hit@1 | Hit@5 | Hit@10 | Recall@5 | ms per question |
| --- | --- | --- | --- | --- | --- |
| BM25, combined (week 2) | 22.1% | 58.5% [56.4, 60.8] | 76.5% | 48.4% [46.4, 50.6] | 0.83 |
| Dense, Qwen3-Embedding-0.6B | 27.1% | 62.2% [60.2, 64.5] | 79.6% | 52.5% [50.6, 54.7] | 20.9 |
| Paired difference, dense minus BM25 | +5.0 [+2.8, +7.0] | **+3.7 [+1.3, +6.1]** | +3.0 [+1.0, +5.1] | +4.1 [+1.9, +6.3] | |

Differences are in percentage points on the same 2,098 train questions. The time per question includes embedding the question on the GPU; paragraph vectors are read from the store.

**Where the two disagree.** Both put evidence in the top five for 940 questions and both miss 504. Dense retrieval alone succeeds on 366 and BM25 alone on 288, so the two methods disagree on 654 questions, almost a third. A method that always chose the right one of the two would reach 76.0% Hit@5. Details: [`disagreements.md`](../experiments/2026-11-17_dense-qwen3/disagreements.md).

#### Predictions against results

| Prediction | Result | |
| --- | --- | --- |
| Hit@5 5 to 12 points above the combined BM25, about 63% to 70% | +3.7, 62.2% | wrong, gain overestimated |
| Interval of the difference above zero | [+1.3, +6.1] | right |
| Recall@5 up by a similar amount | +4.1 | right |
| Over 300 questions gained and over 150 lost | 366 gained, 288 lost | right |
| The losses mostly questions that hinge on an exact name, number or acronym | none of 20 read | wrong |
| At least 5 of the 10 labelled wording-mismatch misses still missed by BM25 reach the top five | 6 (questions 1, 13, 21, 26, 33, 37) | right |

#### Reading the disagreements

40 questions, 20 from each side, drawn with seed 0 and labelled by Claude (AI assistant) with the categories fixed before the run; not yet reviewed by the author. Labels and a note per question: [`disagreement_labels.json`](../experiments/2026-11-17_dense-qwen3/disagreement_labels.json).

| Side (questions in it) | Why the other method missed | Labelled | Of which borderline |
| --- | --- | --- | --- |
| Dense hits, BM25 misses (366) | wording mismatch | 11 | 1 |
| | outscored by a distractor | 8 | 1 |
| | other | 1 | 0 |
| BM25 hits, dense misses (288) | exact term | 0 | 0 |
| | similar but not answering | 10 | 2 |
| | annotation questionable | 10 | 5 |

#### What the numbers show

1. **Dense retrieval is better than the combined BM25, by less than expected.** +3.7 points of Hit@5, with an interval clear of zero, and gains at every cut-off, larger in the first places (Hit@1 +5.0, Hit@3 +5.8) than at five or ten, so it also orders the first results better.
2. **It wins where the error analysis said keyword matching fails.** Of the 20 questions only dense retrieval gets, 11 are wording mismatches (a question about a "dataset" answered by a paragraph about a "corpus" or "the data", in questions 1, 9 and 19) and 8 are distractor cases. Among the 40 labelled misses of the week-2 baseline, dense retrieval brings 22 into the top five against 14 for the combined BM25, including 8 of the 9 distractor cases. Question 28, different words for the same metric, moves from rank 76 to 34 but is still missed.
3. **Its losses are not about exact terms.** None of the 20 questions that only BM25 gets hinged on a name, number or acronym, contrary to the prediction. Half are *similar but not answering*: dense retrieval returns paragraphs on the topic of the question (the method, the motivation, the experimental setup) instead of the one that answers it, for questions such as "What conclusions are drawn?" or "What classifier do they use?". Reading the question and a paragraph together, as a reranker does, is aimed at exactly this.
4. **Half of its losses may not be losses.** In the other 10, a paragraph in dense retrieval's top five answers the question but was not marked (5 clearly, 5 borderline); on the other side this happened once in 20. This is the bias anticipated in the error analysis: a method that finds answers worded differently from the marked paragraph is under-credited by single-annotator labels. The +3.7 points are therefore more likely to understate than overstate the difference. This is a direction from 20 questions and one unreviewed labeller, not a correction to apply.
5. **The two methods fail on different questions.** They disagree on a third of the questions, and the reasons differ: BM25 misses on wording, dense retrieval on topic-versus-answer. This is the case for combining their rankings, the next task.
6. **The cost is acceptable.** Embedding the train paragraphs takes 22 minutes once; a question then takes 21 ms against under 1 ms for BM25, on a laptop GPU.

#### What the numbers do not show

- **Anything about dev or test**, as before. Dense retrieval was not tuned on train either: one model, one instruction, written before the run.
- **That this model is the best choice.** Only one embedding model was run. A larger model, or section headings in the embedded text, would each be a separate experiment.
- **Reviewed reading results.** The 40 labels are one AI labeller's reading; 9 are borderline.

## Rank fusion (planned 2026-11-21, before the run)

Dense retrieval and the combined BM25 disagree on 654 of 2,098 train questions and fail for different reasons: BM25 on wording, dense retrieval on topic versus answer. Fusion combines their two rankings into one.

Experiment: [`2026-11-21_fusion-rrf`](../experiments/2026-11-21_fusion-rrf/), compared in pairs with [`2026-11-17_dense-qwen3`](../experiments/2026-11-17_dense-qwen3/), the stronger component.

### Decisions

1. **Reciprocal rank fusion with k = 60.** Each unit scores the sum, over the two rankings, of 1 / (60 + its rank). Only ranks are used, because BM25 scores and cosine similarities are on different scales and cannot be added. k = 60 is the value of the method's original paper (Cormack, Clarke and Büttcher, 2009) and a common default in search engines; nothing is tuned. A weighted sum of normalised scores, with the weight tuned on train, was not chosen: tuning and evaluating on the same split would flatter it.
2. **Components exactly as recorded.** The fusion config contains the full configs of `2026-11-17_bm25-combined` and `2026-11-17_dense-qwen3`, and a test checks that they are identical. Both leave the abstract out of the ranking.
3. **Whole papers are fused.** Papers have 53.8 units on average (median 46), so each component ranks every unit; a unit that BM25 does not return gets nothing from BM25.
4. **Keep rule against dense retrieval.** Fusion becomes the first stage for reranking if, against dense retrieval, the interval of its Hit@5 difference lies above zero and that of its Recall@5 difference does not lie entirely below zero. Otherwise dense retrieval stays. The question is whether fusion beats the best single method, so the comparison is with dense retrieval, not BM25.
5. **No new reading.** Instead, `scripts/fusion_outcomes.py` counts how many questions fusion gets in each of the four groups defined by its components (both hit, only dense, only BM25, neither), and in each labelled category of the 40 read disagreements; `scripts/track_ranks.py` follows the 40 labelled misses of the week-2 baseline.
6. **The 76.0% of choosing the right method for each question is not a ceiling.** Fusion cannot know which method to trust, but it can also bring in evidence that both rank sixth.

### Prediction, written before the run

Also stored in the experiment's `config.json`.

- Better than dense retrieval alone: Hit@5 2 to 6 points higher (about 64% to 68%), meeting the keep rule, and Recall@5 up as well.
- Fusion keeps over 95% of the questions both components get, 60% to 80% of the questions only dense retrieval gets and of those only BM25 gets, and rescues 5% to 15% of the questions both miss.

No result was approximated in advance: simulating fusion on the recorded top tens would be most of the experiment.

### Checks of the fusion itself

- Unit tests compute fused scores by hand, including the example of a paragraph ranked 3rd and 2nd beating one ranked 1st and 9th.
- Run once by hand on a copy of the records: dense retrieval fused with itself, compared with dense retrieval, gives a difference of exactly zero with no question gained or lost.

### Results (run 2026-12-04)

Run from commit `d4e5813`, after the config and prediction were committed in `59901cb`. Record: [`2026-11-21_fusion-rrf`](../experiments/2026-11-21_fusion-rrf/).

| Method | Hit@1 | Hit@5 | Hit@10 | Recall@5 | ms per question |
| --- | --- | --- | --- | --- | --- |
| BM25, combined | 22.1% | 58.5% [56.4, 60.8] | 76.5% | 48.4% [46.4, 50.6] | 0.83 |
| Dense, Qwen3-Embedding-0.6B | 27.1% | 62.2% [60.2, 64.5] | 79.6% | 52.5% [50.6, 54.7] | 20.9 |
| **Fusion of both (RRF, k = 60)** | 29.8% | **67.3% [65.3, 69.7]** | 83.5% | **57.5% [55.3, 59.6]** | 22.0 |
| Paired difference, fusion minus dense | +2.8 [+1.2, +4.7] | **+5.1 [+3.4, +6.8]** | +4.0 [+2.5, +5.3] | +4.9 [+3.3, +6.4] | |

**Decision.** Fusion meets the keep rule against dense retrieval, so it is the first stage for reranking.

**What fusion keeps.** From [`outcomes.md`](../experiments/2026-11-21_fusion-rrf/outcomes.md):

| Questions where | Questions | Fusion hits |
| --- | --- | --- |
| both components hit | 940 | 935 (99.5%) |
| only dense retrieval hits | 366 | 244 (66.7%) |
| only BM25 hits | 288 | 193 (67.0%) |
| both components miss | 504 | 41 (8.1%) |

Against dense retrieval, fusion gains the 193 BM25-only questions and the 41 rescued ones (234) and loses 122 dense-only questions and 5 that both components had (127).

#### Predictions against results

| Prediction | Result | |
| --- | --- | --- |
| Hit@5 2 to 6 points above dense retrieval, about 64% to 68% | +5.1, 67.3% | right |
| Meets the keep rule | Hit@5 interval [+3.4, +6.8], Recall@5 [+3.3, +6.4] | right |
| Recall@5 up as well | +4.9 | right |
| Keeps over 95% of the questions both components get | 99.5% | right |
| Keeps 60% to 80% of the questions only dense retrieval gets | 66.7% | right |
| Keeps 60% to 80% of the questions only BM25 gets | 67.0% | right |
| Rescues 5% to 15% of the questions both miss | 8.1% | right |

All seven right, after two runs whose sizes were misjudged. The difference is the information available: this time both components had been recorded and read, so the prediction rested on measured disagreement rather than on expectations about a method.

#### What the numbers show

1. **Combining two methods that fail differently pays off.** Fusion is 5.1 points above dense retrieval and 8.8 above the combined BM25, with no tuning. It closes about a third of the distance between dense retrieval (62.2%) and always choosing the right component for each question (76.0%).
2. **It keeps two thirds of each side's wins, evenly.** 66.7% of the dense-only questions and 67.0% of the BM25-only ones: neither component dominates the fused ranking. What it gives up on one side it takes on the other, and it almost never loses a question both components had (5 of 940).
3. **It also finds evidence neither component had in its top five.** 41 of the 504 questions both missed, the case where evidence ranks just outside the top five for both.
4. **By category of the read disagreements**, fusion keeps all 8 distractor cases and 8 of 11 wording mismatches that only dense retrieval got, and 7 of 10 "similar but not answering" cases that only BM25 got. Of the 40 labelled misses of the week-2 baseline, 24 now reach the top five (14 with the combined BM25, 22 with dense retrieval). Question 28, the clearest case of different words for the same thing, falls back from rank 34 under dense retrieval to 56: when BM25 ranks a paragraph near the bottom, fusion pulls it down.
5. **Cost**: 22 ms per question, the two components run one after the other.

#### What the numbers do not show

- **Anything about dev or test.** Nothing was tuned, but the method was chosen on train; it will be confirmed once on dev after reranking.
- **That k = 60 is best**, or that equal weight for the two components is: neither was varied.
- **That the gains are all real.** As before, a paragraph that answers but was not marked counts as a miss for every method.

## Reranking (planned 2026-12-05, before the run)

Half of dense retrieval's losses were paragraphs on the topic of the question that do not answer it. A reranker (cross-encoder) reads the question and a paragraph together and scores whether the paragraph answers; it cannot be computed in advance, so it reorders only the first results of the fusion.

Experiment: [`2026-12-05_rerank-qwen3`](../experiments/2026-12-05_rerank-qwen3/), compared in pairs with [`2026-11-21_fusion-rrf`](../experiments/2026-11-21_fusion-rrf/).

### Decisions

1. **Model: [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)** (Apache 2.0), pinned to revision `e61197ed45024b0ed8a2d74b80b4d909f1255473`, run through sentence-transformers without custom code. Same family as the embedding model, with the same task instruction, written once and not tuned.
2. **The first 20 fusion results are reranked.** Evidence is in them for 1,975 of 2,098 questions, so Hit@5 can reach at most 94.1% (83.5% with 10).
3. **Order by the reranker's score alone** within the first 20 (ties keep the fusion order); results below 20 keep the fusion order.
4. **Apple GPU, float32, 4 pairs per batch.** Checked once by hand: a relevant and an irrelevant paragraph score 7.9 and -5.4; GPU and CPU scores differ by at most 3e-5 on 20 paragraphs; a pair scored alone or in a batch differs by at most 4e-6. About 1 s per question, so a run takes about 35 minutes.
5. **Keep rule against fusion.** If met, the reranked fusion is the retrieval method confirmed once on dev; otherwise fusion stays.
6. **No new reading.** `fusion_outcomes.py` counts the reranked run's hits by outcome group of dense retrieval and BM25 and by labelled category of the read disagreements; `track_ranks.py` follows the week-2 labelled misses.

### Prediction, written before the run

Also stored in the experiment's `config.json`.

- Better than fusion: Hit@5 4 to 10 points higher (about 71% to 77%), meeting the keep rule, and Recall@5 up as well.
- The gain is largest in the first places: Hit@1 rises by more points than Hit@5.
- Over 100 questions lost against fusion.
- Of the 10 labelled "similar but not answering" disagreements, at least 8 reach the top five (fusion: 7).

### Results (run 2026-12-05)

Run from commit `7b9fa35`, after the config and prediction were committed in `145661e`. Record: [`2026-12-05_rerank-qwen3`](../experiments/2026-12-05_rerank-qwen3/).

| Method | Hit@1 | Hit@5 | Hit@10 | Recall@5 | ms per question |
| --- | --- | --- | --- | --- | --- |
| Fusion (RRF, k = 60) | 29.8% | 67.3% [65.3, 69.7] | 83.5% | 57.5% [55.3, 59.6] | 22.0 |
| **Fusion, first 20 reranked by Qwen3-Reranker-0.6B** | 34.5% | **74.8% [72.7, 76.8]** | 86.9% | **64.9% [62.8, 66.9]** | 999 |
| Paired difference, reranked minus fusion | +4.7 [+2.4, +6.8] | **+7.4 [+5.6, +9.2]** | +3.4 [+2.0, +4.8] | +7.4 [+5.6, +9.1] | |

Hit@3 rises by 7.2 points [+5.1, +9.5]. Against fusion, the reranked run gains 283 questions and loses 127.

**Decision.** Reranking meets the keep rule against fusion, so the reranked fusion is the retrieval method to confirm once on dev.

**Where the evidence moved.** Best rank of any evidence paragraph, from [`rank_changes.md`](../experiments/2026-11-15_bm25-baseline/rank_changes.md):

| Best evidence rank | Fusion | Reranked |
| --- | --- | --- |
| 1-5 | 1,413 | 1,569 |
| 6-10 | 339 | 254 |
| 11-20 | 223 | 152 |
| 21+ | 123 | 123 |

Reranking reorders only the first 20, so the 123 questions with evidence below rank 20 are untouched, as they should be. Of the 1,975 questions with evidence in the first 20, 1,569 (79.4%) now have it in the top five, against 1,413 (71.5%) with fusion.

**What reranking keeps.** By what the two components of fusion did, from [`outcomes.md`](../experiments/2026-12-05_rerank-qwen3/outcomes.md):

| Questions where | Questions | Fusion hits | Reranked hits |
| --- | --- | --- | --- |
| both components hit | 940 | 935 (99.5%) | 894 (95.1%) |
| only dense retrieval hits | 366 | 244 (66.7%) | 298 (81.4%) |
| only BM25 hits | 288 | 193 (67.0%) | 199 (69.1%) |
| both components miss | 504 | 41 (8.1%) | 178 (35.3%) |

Against fusion, the reranked run has 137 more hits among the questions both components miss, 54 more among the dense-only ones, 6 more among the BM25-only ones, and 41 fewer among those both components hit.

#### Predictions against results

| Prediction | Result | |
| --- | --- | --- |
| Hit@5 4 to 10 points above fusion, about 71% to 77% | +7.4, 74.8% | right |
| Meets the keep rule | Hit@5 interval [+5.6, +9.2], Recall@5 [+5.6, +9.1] | right |
| Recall@5 up as well | +7.4 | right |
| Hit@1 rises by more points than Hit@5 | +4.7 against +7.4 | wrong |
| Over 100 questions lost against fusion | 127 | right |
| At least 8 of the 10 labelled "similar but not answering" disagreements in the top five (fusion: 7) | 5 | wrong |

Four of six right. The size of the gain was predicted well; both wrong predictions are about where the reranker helps. It was expected to help most at the very top and on paragraphs that are on the topic but do not answer; it helps most by moving evidence from ranks 6 to 20 into the top five.

#### What the numbers show

1. **Reranking is the largest single step so far.** Hit@5 is 7.4 points above fusion, and Recall@5 as much. Since the week-2 baseline (48.9%), Hit@5 has risen to 74.8% on the same questions.
2. **The gain comes from evidence just below the top five.** Questions with their best evidence at ranks 6 to 20 fall from 562 to 406, and 178 of the 504 questions both components missed now hit (fusion: 41). In points, the gain is largest at Hit@3 and Hit@5 (+7.2, +7.4) and smaller at Hit@1 (+4.7) and Hit@10 (+3.4), where evidence at ranks 6 to 10 already counted.
3. **It sides with dense retrieval.** It keeps 81.4% of the dense-only questions but 69.1% of the BM25-only ones, and loses 46 of the 940 questions both components get (fusion: 5). Among the read disagreements, it gets 19 of the 20 that only dense retrieval got (fusion: 16) and 10 of the 20 that only BM25 got (fusion: 12).
4. **The failure it was chosen for is not visibly fixed.** Of the 10 "similar but not answering" cases it gets 5: it drops 21, 24 and 32, which fusion had, and adds 30. Ten questions, labelled by the AI assistant and not yet reviewed by the author, cannot show much either way, but they do not support the reason the reranker was chosen.
5. **Of the 40 labelled misses of the week-2 baseline**, 25 now reach the top five (fusion 24, dense retrieval 22, combined BM25 14).
6. **Cost**: about 1 s per question on the Apple GPU (mean 999 ms, 95th percentile 1,349 ms), 45 times fusion; a train run takes 35 minutes. In the answering system, that second comes before generation starts.

#### What the numbers do not show

- **Anything about dev or test.** Nothing was tuned, but the method was chosen on train; it is confirmed once on dev next.
- **That 20 is the right depth**, or that the reranker's score alone beats a combination with the fusion rank: neither was varied. A depth of 20 caps Hit@5 at 94.1%.
- **Why the "similar but not answering" cases were not fixed**: nothing was read for this run.
- **What a larger reranker would add**: only the 0.6B model was run.
- **That the gains are all real.** As before, a paragraph that answers but was not marked counts as a miss for every method.

## Confirmation on dev (planned 2026-12-05, before the runs)

Every method was chosen on train, and choosing the best of several runs makes train numbers optimistic. Dev influenced no decision. The six main configurations are run on it once, unchanged, to check whether the ranking found on train carries over, the job [data_notes.md](data_notes.md#3-which-split-is-used-for-what) gives to dev.

| Dev experiment | Repeats | Compared with |
| --- | --- | --- |
| [`2026-12-05_dev-random`](../experiments/2026-12-05_dev-random/) | `2026-11-15_random-baseline` | |
| [`2026-12-05_dev-bm25-baseline`](../experiments/2026-12-05_dev-bm25-baseline/) | `2026-11-15_bm25-baseline` | |
| [`2026-12-05_dev-bm25-combined`](../experiments/2026-12-05_dev-bm25-combined/) | `2026-11-17_bm25-combined` | `2026-12-05_dev-bm25-baseline` |
| [`2026-12-05_dev-dense-qwen3`](../experiments/2026-12-05_dev-dense-qwen3/) | `2026-11-17_dense-qwen3` | `2026-12-05_dev-bm25-combined` |
| [`2026-12-05_dev-fusion-rrf`](../experiments/2026-12-05_dev-fusion-rrf/) | `2026-11-21_fusion-rrf` | `2026-12-05_dev-dense-qwen3` |
| [`2026-12-05_dev-rerank-qwen3`](../experiments/2026-12-05_dev-rerank-qwen3/) | `2026-12-05_rerank-qwen3` | `2026-12-05_dev-fusion-rrf` |

### Decisions

1. **Six configurations, each compared with the previous step as on train.** The three single BM25 changes are not repeated: they were steps toward the combined BM25, and dev cannot resolve differences of 2 to 4 points one by one. Random and the BM25 baseline take seconds and give dev its own reference points, which it needs because dev and train scores cannot be compared.
2. **Unchanged by construction.** Each dev config names the train experiment it repeats in `confirms`. Before running, `evaluate_retrieval.py` refuses a dev config unless that train experiment is recorded, the retriever, cut-offs and bootstrap settings are identical, and `compare_with` names the dev run that repeats the train run's `compare_with`. A dev config without `confirms` is refused. A test applies the same check to every dev config in the repository.
3. **Outcome of each step, fixed now.** Confirmed when the 95% interval of the Hit@5 difference lies above zero, reversed when it lies below zero, not resolved when it includes zero. Dev has 888 scored questions against 2,098 on train, so its intervals are about 1.5 times as wide: not resolved does not mean reversed.
4. **Nothing is changed because of dev.** The reranked fusion stays the retrieval method whatever dev shows. A reversal is reported, and its cause is looked for on train, not fixed on dev. Falling back to fusion after a reversal was considered and rejected: it would be a choice made on dev scores, which data_notes rules out. Test stays untouched until the final evaluation.
5. **Dev scores are compared within dev only.** 74.0% of dev questions have two or three annotators and the best annotator counts, so every method scores higher on dev. Orderings and paired differences are compared with train; levels are not.
6. **Main metrics and paired comparisons only.** No outcome counts and no reading of dev questions, which are still needed for the refusal analysis and for reading failure cases later.

Dev paragraph vectors are built once, with the model and settings of the train vectors.

### Prediction, written before the runs

Also stored in each experiment's `config.json`.

- Every method's Hit@5 is higher on dev than on train.
- The order by Hit@5 is the same as on train: random, BM25 baseline, combined BM25, dense retrieval, fusion, reranked fusion.
- Reranking against fusion is confirmed, 3 to 9 points higher; the reranked fusion reaches about 78% to 86% Hit@5.
- Of the four paired steps, three are confirmed. Dense retrieval against the combined BM25, the smallest step on train (+3.7 [+1.3, +6.1]), is not resolved. This is the least certain prediction, close to even odds.

### Checks of the confirmation itself

- Unit tests change each setting of a dev config in turn and check that it is refused, and check the three outcomes at the edges of their intervals.
- Before the runs, the check was applied to the six configs, all accepted, and to four altered copies, all refused: another reranking depth, no `confirms`, a comparison with the wrong step, and the confirmation of an unrecorded run.

### Results (run 2026-12-05)

Run from commit `1d4286f`, after the configs and prediction were committed in `381664f`; every run was reproduced with `--verify`. Dev paragraph vectors: 13,547 units in 6.0 minutes, 2 truncated at 1,024 tokens. 888 of the 1,005 dev questions are scored, from 276 papers.

| Method | Hit@5 train | Hit@5 dev | Recall@5 dev | Step on train | Step on dev | Outcome on dev |
| --- | --- | --- | --- | --- | --- | --- |
| Random | 18.4% | 21.8% [19.1, 24.5] | 15.3% [13.2, 17.6] | | | |
| BM25 baseline | 48.9% | 55.9% [52.0, 59.3] | 46.6% [43.3, 49.8] | | | |
| BM25, combined | 58.5% | 62.2% [58.6, 65.8] | 53.6% [50.4, 57.2] | +9.7 [+7.8, +11.4] | +6.3 [+3.9, +8.9] | confirmed |
| Dense, Qwen3-Embedding-0.6B | 62.2% | 67.9% [64.7, 71.0] | 58.5% [55.4, 61.7] | +3.7 [+1.3, +6.1] | +5.7 [+1.9, +9.4] | confirmed |
| Fusion (RRF, k = 60) | 67.3% | 73.1% [70.0, 76.1] | 63.9% [60.8, 67.0] | +5.1 [+3.4, +6.8] | +5.2 [+2.6, +7.8] | confirmed |
| **Fusion, first 20 reranked** | 74.8% | **77.7% [74.5, 80.6]** | **68.7% [65.7, 71.8]** | +7.4 [+5.6, +9.2] | +4.6 [+2.0, +7.2] | confirmed |

A step is the paired Hit@5 difference with the row above, in points. On dev, the Recall@5 intervals of the four steps lie above zero as well (differences +7.0, +4.9, +5.4 and +4.8).

**Decision.** The ranking found on train carries over to dev, and nothing changes: the reranked fusion is the retrieval method of the answering system.

#### Predictions against results

| Prediction | Result | |
| --- | --- | --- |
| Every method's Hit@5 is higher on dev than on train | higher by 2.9 to 7.0 points | right |
| The same order by Hit@5 as on train | the same order | right |
| Reranking against fusion is confirmed | interval [+2.0, +7.2] | right |
| 3 to 9 points higher | +4.6 | right |
| The reranked fusion reaches about 78% to 86% | 77.7% | wrong, by 0.3 points |
| Three steps confirmed; dense retrieval against the combined BM25 not resolved | all four confirmed; that step +5.7 [+1.9, +9.4] | wrong |

Four of six right. Both misses are about sizes, not about the ranking: the step from the combined BM25 to dense retrieval was larger on dev than expected, and the reranked fusion landed just under the predicted range.

#### What the numbers show

1. **The ranking carries over.** The six methods come in the same order on dev as on train, and all four steps are confirmed on papers that influenced no decision, by Hit@5 and Recall@5 alike. From the BM25 baseline to the reranked fusion, Hit@5 rises by 25.9 points on train and 21.8 on dev.
2. **Step sizes move, within their intervals.** Two steps are smaller on dev (the BM25 changes +6.3 against +9.7, reranking +4.6 against +7.4), one is larger (dense retrieval +5.7 against +3.7) and one is the same (fusion +5.2 against +5.1). The train and dev intervals of each step overlap, so none of these shifts is shown to be real.
3. **Every method scores higher on dev**, by 2.9 to 7.0 points, as expected from the two or three annotators of most dev questions. The dev papers differ too, and the two causes are not separated.
4. **Dev intervals are 1.4 to 1.6 times as wide as those on train**, as expected from 888 questions against 2,098. The smallest train step was confirmed even so.
5. **Cost** is as on train: about 1 s per question for the reranked fusion (mean 996 ms on dev), against 21.5 ms for fusion.

#### What the numbers do not show

- **The final quality of the system.** These dev numbers influenced no choice, but they count the best of up to three annotators and cover retrieval only. The final figures come from one run on test, at the end.
- **Where in the top five reranking helps.** On train its gain was smaller at Hit@1 than at Hit@5 (+4.7 against +7.4); on dev it is larger (+6.5 [+2.8, +10.2] against +4.6). With intervals this wide, neither pattern is established.
- **Why the step sizes differ between the splits**: nothing was read on dev.
- **That the gains are all real.** As before, a paragraph that answers but was not marked counts as a miss for every method. Dev's extra annotators make this rarer, not impossible.

**Consequence for later work.** Dev has now been used once for retrieval. If retrieval changes later, a second dev confirmation would no longer be a fresh look, and its record would have to say so.

## Final run on test (planned 2026-12-17, before the run)

The held-out test split is used once, for the final figures of the configuration chosen on train and confirmed on dev ([data_notes.md](data_notes.md#3-which-split-is-used-for-what)). For retrieval that is the reranked fusion: [`2026-12-17_test-rerank-qwen3`](../experiments/2026-12-17_test-rerank-qwen3/) repeats [`2026-12-05_dev-rerank-qwen3`](../experiments/2026-12-05_dev-rerank-qwen3/) unchanged. The answers of the same run are in [answer_notes.md](answer_notes.md#final-run-on-test-planned-2026-12-17-before-the-runs). Plan and acceptance criteria: [issue #51](https://github.com/XiaO0o/evidencerag/issues/51).

### Decisions

1. **One run, of the chosen method only.** No other retrieval method runs on test, so the test run is compared with nothing: the ranking of methods was confirmed on dev, and test adds the final figures.
2. **The run is checked to be the final one.** A test config names in `confirms` the recorded dev experiment it repeats, which must itself confirm a train experiment. `evaluate_retrieval.py` refuses it if the retriever, cut-offs or bootstrap differ, if it is compared with anything but the test run of the dev experiment's baseline, or if another recorded test experiment repeats the same dev experiment (`evaluation.final_run_problems`).
3. **Test is processed only now**, with `scripts/process_qasper.py --include-test`, after the prediction was committed. Its paragraph vectors are built with the dense component's settings, read from the reranked config, so they go to the same store as those of train and dev.
4. **The prediction uses train, dev and three counts only**: 416 papers, 1,451 questions and 3,554 annotations, read in week 1 for the dataset statistics.

### Prediction, written before the run

Also stored in its `config.json`, committed in `4723451` before test was processed.

- Each metric takes the best annotator, and test has 2.45 annotations a question, against 1.76 on dev and 1.03 on train. On the 548 dev questions with two annotators' evidence, the second one lifts Hit@5 from 78.1% to 85.2%, and Recall@5 from 68.2% to 75.9% (measured by hand on the dev run's per-question output).
- Hit@5 between 77% and 85%, about 81%, and Recall@5 between 68% and 76%, about 72%, each with a 95% interval 4 to 6.5 points wide.
- Hit@1 between 37% and 47%, and Hit@10 between 88% and 95%.
- Between 1,250 and 1,380 of the 1,451 questions are scored.
- About 1 s per question.

### Results (run 2026-12-17)

Run from commit `4723451`. Processing test left the train and dev files byte for byte as they were (checked against their SHA-256 before and after). The 20,233 test units were embedded in 8.8 minutes. The run was reproduced with `--verify`, and the contexts built from it equal its recorded ranking over the first 10 ranks of all 1,309 scored questions.

| Metric | Test | Dev | Train |
| --- | --- | --- | --- |
| Hit@5 | 82.4% [80.2, 84.5] | 77.7% [74.5, 80.6] | 74.8% [72.7, 76.8] |
| Evidence Recall@5 | 74.1% [71.7, 76.4] | 68.7% [65.7, 71.8] | 64.9% [62.8, 66.9] |
| Hit@1 | 47.4% [44.2, 50.2] | 38.7% | 34.5% |
| Hit@10 | 92.2% [90.6, 93.7] | 89.9% | 86.9% |
| Scored questions | 1,309 of 1,451, from 408 papers | 888 of 1,005 | 2,098 of 2,593 |

Of the 142 test questions not scored, every annotator called 79 unanswerable, 42 have evidence only in figures or tables, 1 only section names, and 20 were answered without evidence. Retrieval took 974 ms a question on average.

#### Predictions against results

Six of seven right.

| Prediction | Result | |
| --- | --- | --- |
| Hit@5 between 77% and 85%, about 81% | 82.4% | right |
| Recall@5 between 68% and 76%, about 72% | 74.1% | right |
| Each interval 4 to 6.5 points wide | 4.3 and 4.7 points | right |
| Hit@1 between 37% and 47% | 47.4% | wrong, by 0.4 points |
| Hit@10 between 88% and 95% | 92.2% | right |
| Between 1,250 and 1,380 questions scored | 1,309 | right |
| About 1 s per question | 974 ms | right |

#### What the numbers show

1. **The final retrieval figures**: on questions that influenced no decision, the reranked fusion puts an annotated evidence paragraph among its first five for 82.4% of the scored test questions, and finds 74.1% of the annotated evidence there.
2. **Test scores highest of the three splits, as predicted**, by 4.7 points of Hit@5 over dev and 7.6 over train. Test has the most annotators a question, and the best one counts. Hit@1 rose more than the prediction allowed (47.4% against 38.7% on dev), so the extra annotators help most at the top of the ranking. The papers differ too, and the two causes are not separated.
3. **The cost is as on dev**, about 1 s a question.

#### What the numbers do not show

- **A comparison with other methods on test.** None ran there. The ranking of methods rests on train and dev.
- **How the test scores would compare with one annotator a question.** Not computed: the prediction used dev's lifts instead.
- **That every miss is a retrieval failure.** As on train and dev, a paragraph that answers but was not marked counts as a miss; test's extra annotators make this rarer, not impossible.

**Consequence.** Test has been used for retrieval, once. Any later change to retrieval can no longer be measured on fresh questions.

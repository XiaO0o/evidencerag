# Error analysis: BM25 baseline on train

Where and why the BM25 baseline fails to put annotated evidence in its top five, and what that implies for the next retrieval methods.

> **Status of the hand labels.** The 40 sampled failures were read and labelled by Claude (an AI assistant) on 2026-11-17 and reviewed by the project author the same day; the review changed no category. No agreement statistic between independent labellers has been computed. The automatic statistics do not depend on any labelling.

- Experiment analysed: [`2026-11-15_bm25-baseline`](../experiments/2026-11-15_bm25-baseline/), train split.
- Generated tables: [`error_analysis.md`](../experiments/2026-11-15_bm25-baseline/error_analysis.md) in the experiment folder. Labels with a note per question: [`error_labels.json`](../experiments/2026-11-15_bm25-baseline/error_labels.json).
- Regenerate with `python scripts/analyse_errors.py experiments/2026-11-15_bm25-baseline`. The script stops if it does not reproduce the recorded number of misses.

## 1. How the analysis was done

A **miss** is a scored question with no evidence paragraph among the five units returned: 1,073 of 2,098 train questions.

**Automatic part, all 2,098 questions.** For each question the paper was ranked in full and the following were recorded: the best rank of any evidence paragraph; whether the question shares a content word with an evidence paragraph (content word: any token outside a fixed list of function and question words); whether the abstract or units under 20 tokens are in the top five; evidence length; the first word of the question. Hits and misses are compared on each.

**Hand-labelled part, 40 misses.** Twenty near misses (evidence at rank 6 to 10) and twenty far misses (evidence below rank 10 or never returned), drawn at random with seed 0. For each, the question, every annotator's answer, the full evidence paragraphs and the top five units were read, and one category was given: the main reason no evidence reached the top five. A label the labeller was unsure of is marked borderline.

| Category | Definition |
| --- | --- |
| wording mismatch | The evidence answers the question but uses different words for its key terms, including different forms of the same word (plural, tense, derivation) |
| outscored by a distractor | The evidence shares key words with the question, but other paragraphs contain them more often or are shorter |
| slots taken by abstract or short lines | The evidence would be in the top five if the abstract or very short lines were not |
| question too generic | Nothing in the question distinguishes the answer paragraph from many others |
| needs several paragraphs | No single paragraph looks like an answer; it has to be put together |
| annotation questionable | The miss may not be a retrieval failure: a returned paragraph answers the question, or the marked evidence does not support the answer |
| other | None of the above, with the reason written in the note |

**One change to the categories, made later than agreed.** The plan was to adjust the categories once, after the first batch. The second half of "annotation questionable" (the marked evidence does not support the answer) was added while reading the far misses, at question 22, where the annotator's own answer says the content is missing. No earlier label was affected.

## 2. Where the evidence was ranked

| Best evidence rank | Questions | Share of scored questions |
| --- | --- | --- |
| 1 to 5 | 1,025 | 48.9% |
| 6 to 10 | 400 | 19.1% |
| 11 to 20 | 342 | 16.3% |
| 21 or lower | 235 | 11.2% |
| never returned (scores zero) | 96 | 4.6% |

Of the 1,073 misses, 400 are near misses that a reranker of the top ten could recover. The other 673 are out of a reranker's reach: improving them needs a different first-stage retriever.

## 3. Hits and misses compared

| | Hits | Misses |
| --- | --- | --- |
| Questions | 1,025 | 1,073 |
| Question shares a content word with an evidence paragraph | 97.9% | 69.2% |
| Abstract in the top 5 | 59.1% | 56.6% |
| At least one unit under 20 tokens in the top 5 | 11.8% | 11.4% |
| Evidence length in tokens, median | 81 | 77 |

- **The clearest difference is shared vocabulary.** 30.8% of misses have no content word in common with any of their evidence paragraphs, against 2.1% of hits. No keyword method can retrieve those paragraphs from the words of the question.
- **The abstract and short lines are not what separates misses from hits.** They appear in the top five about as often for both. The abstract does take a slot in most lists, but it does so whether or not the evidence makes it.
- **Evidence length and question type make little difference.** By first word, Hit@5 ranges from 47.3% to 50.5% for the four groups with more than 100 questions ("what", "how", "which", "do").

## 4. What the hand labels show

Counts are out of 20 per group. The estimated share weights the two groups by their size (400 near and 673 far misses); the interval reflects only which 40 questions happened to be drawn, not how much another labeller would disagree. For a category with no labels, the upper end is the share at which 20 questions would find none 5% of the time, weighted the same way, which errs on the wide side. The two categories found in one group only keep the resampled interval, which leaves out the other group's uncertainty, so their upper ends are too low.

| Category | Near | Far | Borderline | Estimated share of all misses [95% interval] | Questions |
| --- | --- | --- | --- | --- | --- |
| wording mismatch | 7 | 8 | 1 | 38.1% [23.1, 55.0] | 1, 2, 3, 9, 13, 14, 17, 21, 26, 27, 28, 31, 33, 37, 38 |
| annotation questionable | 5 | 9 | 3 | 37.5% [23.1, 53.2] | 4, 5, 7, 16, 18, 22, 24, 25, 30, 32, 34, 35, 36, 40 |
| outscored by a distractor | 7 | 2 | 0 | 19.3% [8.7, 32.5] | 6, 8, 10, 11, 12, 19, 20, 23, 39 |
| needs several paragraphs | 0 | 1 | 0 | 3.1% [0.0, 9.4] | 29 |
| question too generic | 1 | 0 | 0 | 1.9% [0.0, 5.6] | 15 |
| slots taken by abstract or short lines | 0 | 0 | 0 | 0.0% [0.0, 13.9] | |
| other | 0 | 0 | 0 | 0.0% [0.0, 13.9] | |

Question numbers refer to the order in `error_labels.json`, which also gives each question's ID and a note.

### Wording mismatch: the keyword ceiling

About as common as the automatic check suggests (30.8% of misses share no content word with the evidence). Two kinds:

- **Different words for the same thing.** Question 28 asks which evaluation metrics were used; the evidence speaks only of localization accuracy. Question 1 asks for the size of a dataset; the evidence gives a number of sentences.
- **Different forms of the same word.** Question 38 asks which datasets were used; the evidence says the dataset was utilized. "datasets" and "dataset" are different tokens, so the evidence scores zero and is never returned. Questions 2, 31 and 33 are similar, and word forms also play a part in distractor cases 10, 12 and 23.

The first kind needs a method that matches meaning rather than words: this is what dense retrieval in week 3 is for. The second kind may be partly fixed inside BM25 by reducing words to a common stem, which is cheap to test.

### Annotation questionable: the train numbers are pessimistic

In 14 of 40 misses (3 of them borderline) the miss may not be a retrieval failure. Typical cases:

- A returned paragraph answers the question and simply was not the one the single annotator marked. Question 24: the top result lists the changes to the annotation protocol, including the one in the annotated answer. Question 36: the abstract and another returned paragraph name the problem; the marked evidence is a 15-word sentence elsewhere.
- The marked paragraph points to a table that holds the answer, while a returned paragraph states the result in words (questions 5 and 34).
- The marked evidence does not support the answer at all (question 22).

If this proportion held for all misses, roughly a third of them would not be real failures. The 37.5% estimate corresponds to about 400 questions, or 19 points of Hit@5; even the lower end of its interval corresponds to about 12 points. The interval is wide and rests on 40 labelled questions, so this is a direction, not a correction to apply to the score. It has two consequences:

1. **Absolute numbers on train should not be quoted as quality.** This was already the rule; it now has a measured reason.
2. **Comparisons between methods can be biased.** A method that is better at finding answers phrased differently from the annotated paragraph would be under-credited more than BM25 is. When dense retrieval is compared with BM25, some of its misses should be read the same way before concluding which is better. Dev, with two or three annotators per question, is less exposed to this, which is one more reason to confirm the final ranking there.

### Outscored by a distractor: what reranking is for

Seven of the twenty near misses, against two of the far misses. The evidence contains the question's words, but other paragraphs repeat them more often: the introduction of question 23 uses the exact phrase "outperform other models" about earlier work, while the evidence says "outperforming". Reading the question and a candidate paragraph together, as a reranker does, is the natural fix, and these cases are by definition within its reach.

### What did not show up

- **Slots taken by the abstract or short lines: no case.** Short lines did fill most of the top five in questions 9 and 28, but the evidence would not have ranked anyway: question 9 asks for accuracy and the paper reports other measures, and in question 28 the evidence shares no content word with the question. Both went to wording mismatch. This agrees with the automatic comparison in section 3.
- **Generic questions and multi-paragraph answers: one case each.** Both exist but are not where the misses come from.

## 5. What to do next

Ordered by the evidence above. Each item is a recorded experiment on train, compared with the baseline using the bootstrap intervals.

| Next step | Aimed at | Expected effect, to be measured |
| --- | --- | --- |
| BM25 with word stemming | Word-form part of wording mismatch (questions 2, 31, 33, 38) | Fewer evidence paragraphs never returned; part of the 30.8% gains a shared word |
| BM25 without the abstract in the ranking | The slot the abstract takes in most lists | Small and uniform: it shifts every list up by one place |
| BM25 with the section name added to each paragraph's text | Evidence whose section name uses the question's words (questions 17 and 31, after stemming) | Uncertain; may also add distractors |
| Dense retrieval (week 3) | Wording mismatch in general | The largest category; the main test of week 3 |
| Reranking the top ten or twenty (week 3) | Distractors among near misses | Mostly near misses; cannot reach the 673 far misses |

The first three rows were run on 2026-11-17. Each met the keep rule and their combination raises Hit@5 from 48.9% to 58.5%; see [retrieval_notes.md](retrieval_notes.md#results-run-2026-11-17). What happened to the 40 labelled misses in each run is in [`rank_changes.md`](../experiments/2026-11-15_bm25-baseline/rank_changes.md): with all three changes, 14 of them reach the top five, including three of the four word-form mismatches.

## 6. Limitations

- **Labelled by an AI assistant, reviewed by the author.** No agreement statistic between independent labellers has been computed.
- **40 questions.** Shares have intervals of about plus or minus fifteen points.
- **One category per question.** Several reasons often apply together; the note in `error_labels.json` mentions the others.
- **The categories changed once during labelling** (section 1).
- **Train only.** Annotation completeness differs on dev.

## How to re-check the labels

1. Run the analysis script; it writes the sampled questions with their full text to `data/experiments/2026-11-15_bm25-baseline/error_sample.md`.
2. Read a question there without looking at its label, decide a category, then compare with `error_labels.json`.
3. Where the label differs, add `"author_category"` and `"author_note"` to that entry and update the `"review"` note at the top of the file.

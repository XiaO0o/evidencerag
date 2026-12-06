# Answer notes

Design decisions, checks and results of the answer step: how answers are scored, and what each answerer is given.

## Answer scoring and floors without a model (planned 2026-12-05, before any answer run)

Before any answer is generated, the scoring that every answer experiment will use is built and checked against the official QASPER evaluator. Two answerers that need no model are run as floors: they show how much of a score requires no answering at all.

Experiments, both on train: [`2026-12-05_answers-refuse`](../experiments/2026-12-05_answers-refuse/) and [`2026-12-05_answers-top-paragraph`](../experiments/2026-12-05_answers-top-paragraph/).

### What is measured

The definitions are those of the official evaluator, `qasper_evaluator.py --text_evidence_only`, which comes with the test split archive (checksum in [data_notes.md](data_notes.md)).

- **References.** Each annotation of a question is one reference.
  - An annotator who said unanswerable gives the answer "Unanswerable" with no evidence.
  - Otherwise the answer is the extractive spans joined by ", ", or else the free-form answer, or else "Yes" or "No".
  - The evidence is the annotator's evidence strings, without the entries that contain `FLOAT SELECTED` (figures and tables). Section names stay in.
- **Answer-F1.** Answer and reference are lower-cased and stripped of punctuation and of the words a, an and the (the SQuAD normalisation). F1 is then computed over the words they share, and the best reference counts. For example, "Yes, it does" against the reference "Yes" shares one word of three: precision 1/3, recall 1, F1 0.5. Short answers are favoured.
- **Evidence-F1.** F1 between the cited paragraphs and a reference's evidence, compared as text, with the best reference, taken separately from Answer-F1. When the reference has no evidence, citing nothing scores 1 and citing anything scores 0.
- **Answer-F1 by type.** Questions are grouped by the type of the reference with the best Answer-F1 (the first one on ties): extractive, abstractive, yes/no, or unanswerable.
- **Refusals**, by the groups fixed in [data_notes.md](data_notes.md#2-how-to-merge-several-annotators).
  - Two shares are reported: refusals among questions every annotator called unanswerable (271 in train), and among questions no annotator called unanswerable (2,315).
  - The 7 disputed questions are counted and left out.
  - Refusals of answerable questions are split by whether an annotated evidence paragraph was among those given to the answerer. If it was, the answerer failed. If not, retrieval failed, and declining was the honest reply.

Every question of the split is scored, 2,593 on train, unanswerable ones included: declining correctly is part of the task. Retrieval scores 2,098 of them.

### What citing nothing scores

The rule for empty evidence matters before any answer is generated.

- In train, 505 of 2,593 questions (19.5%) have an annotator who gave no text evidence: they said unanswerable, gave evidence only in figures or tables, or gave no evidence at all. An answerer that never cites anything scores Evidence-F1 1 on each of them, so 19.5% is a floor that needs no retrieval.
- Likewise, 278 questions (10.7%) have an annotator who said unanswerable, so declining everything earns about 10.7% Answer-F1.

Every later score has to be read against these two numbers.

### Decisions

1. **Official definitions in our own implementation, checked once against the official script.**
   - Our implementation gives per-question scores, the refusal groups and bootstrap intervals, which the official script does not.
   - References are built from the released JSON, as in the official script, not from our processed annotations.
   - The official script is run on the predictions of both floors and must give the same Answer-F1, Evidence-F1 and Answer-F1 by type. `scripts/check_official_scores.py` does this and records both sets of numbers in `official_check.json`. The script runs as downloaded, verified by its checksum, in an isolated Python process.
   - Judging answers with a language model, which would accept correct answers in other words, was considered and left for later: it costs money and would itself need checking.
2. **A refusal is the answer "Unanswerable" with no evidence.** An answerer returns either an answer with the paragraphs it cites, or a refusal; the scorer turns a refusal into the official form. Citations must come from the paragraphs given or the abstract; anything else stops the run.
3. **Contexts are built once from the recorded retrieval configuration.**
   - `scripts/build_contexts.py` runs the reranked fusion of [`2026-12-05_rerank-qwen3`](../experiments/2026-12-05_rerank-qwen3/) on every train question, unanswerable ones included, and stores its first 20 paragraph IDs under `data/contexts/`.
   - Before writing, it compares them with the rankings recorded for that experiment's 2,098 scored questions, over the 10 ranks the record holds. Any difference stops it.
   - Every answer experiment then reads the same contexts instead of running retrieval again, which would take about 45 minutes each time.
   - The answerer gets the first `k` paragraphs (`k = 5` for both floors) and, separately, the abstract, which retrieval leaves out of the ranking.
4. **Two floors without a model.** Always refusing checks the scorer, because its scores follow from counts of the annotations. Answering with the first paragraph and citing it shows the Evidence-F1 that retrieval alone reaches: a generated answer has to cite better than that to add anything.
5. **Records as for retrieval.** Configuration, results and run records, a prediction committed before the run, `--verify` to reproduce, and paired comparisons with a paper bootstrap through `compare_with`. Predicted answers can quote paper text, so the per-question predictions stay in `data/experiments/<id>/`.
6. **Train only.** Answer configurations are developed on train, and the answer runner refuses dev and test for now. Dev confirms a fixed configuration later, once; test stays untouched until the final evaluation.

### Prediction, written before the runs

Also stored in each experiment's `config.json`.

- Always refusing: Answer-F1 278 / 2,593 = 10.7%, plus at most a trace from the 3 written answers that contain the word "unanswerable". Evidence-F1 exactly 505 / 2,593 = 19.5%. Refuses all 271 unanswerable and all 2,315 answerable questions.
- First paragraph: Answer-F1 between 4% and 12%. Evidence-F1 between 15% and 25%, close to the floor of citing nothing. Refuses nothing.
- The official evaluator gives the same Answer-F1, Evidence-F1 and Answer-F1 by type for both.
- On all 2,098 scored questions, the first 10 paragraphs of the contexts equal the recorded ranking.

### Checks of the scoring itself

- Unit tests with hand-computed values for the normalisation, both F1s and every branch of the reference construction. They include the edge cases of the official script:
  - both evidence lists empty scores 1;
  - a repeated evidence entry in a reference counts twice in the recall denominator;
  - ties between references keep the first one's type.
- The official evaluator on both prediction files (decision 1).
- The contexts check against the recorded rankings (decision 3).

### Results (run 2026-12-05)

Run from commit `6fee97c`, after the configs and prediction were committed in `9a04c01`. Both runs were reproduced with `--verify`, and the official evaluator was run on both prediction files.

The contexts were built first, from the same commit: the reranked fusion ran on all 2,593 train questions in 42.8 minutes (990 ms per question). Its first 10 paragraphs equal the recorded ranking on all 2,098 scored questions.

| Answerer | Answer-F1 | Evidence-F1 | Declined, unanswerable (271) | Declined, answerable (2,315) | Official evaluator |
| --- | --- | --- | --- | --- | --- |
| Declines every question | 10.7% [9.5, 12.1] | 19.5% [17.7, 21.2] | 100% | 100% | same |
| First paragraph of the context, cited | 8.9% [8.4, 9.5] | 23.3% [21.8, 25.0] | 0% | 0.1% (3) | same |

"Same" means that the official script, run on the same predictions, gives the same Answer-F1, Evidence-F1 and Answer-F1 by type, to within 1e-9. Both sets of numbers are in each experiment's `official_check.json`.

Answer-F1 by type of the best reference, with question counts in parentheses:

| Answerer | Extractive | Abstractive | Yes/no | Unanswerable |
| --- | --- | --- | --- | --- |
| Declines every question | 0.0% (1,310) | 0.0% (609) | 0.0% (396) | 100% (278) |
| First paragraph | 13.1% (1,316) | 9.5% (610) | 0.1% (396) | 0.0% (271) |

The counts differ between the rows because each question counts under the reference its answer matches best.

**What the answerer is given.** Of the 2,315 answerable questions:
- 1,563 have an annotated evidence paragraph among the five given;
- 529 do not;
- 223 have no text evidence (figures, tables or no evidence given).

The first paragraph has 82.7 words on average after normalisation.

#### Predictions against results

| Prediction | Result | |
| --- | --- | --- |
| Declining: Answer-F1 278 / 2,593 = 10.7%, plus at most a trace from the 3 written answers that contain the word "unanswerable" | 10.7%: the 278 questions, plus 0.3 of a question from those 3 answers | right |
| Declining: Evidence-F1 exactly 505 / 2,593 = 19.5% | exactly 505 / 2,593 | right |
| Declining refuses all 271 unanswerable and all 2,315 answerable questions | all of them | right |
| First paragraph: Answer-F1 between 4% and 12% | 8.9% | right |
| First paragraph: Evidence-F1 between 15% and 25%, close to the 19.5% of citing nothing | 23.3% | right |
| First paragraph refuses nothing | refuses 3 | wrong |
| The official evaluator gives the same Answer-F1, Evidence-F1 and Answer-F1 by type for both | the same, by type too | right |
| On all 2,098 scored questions, the first 10 paragraphs of the contexts equal the recorded ranking | equal on all 2,098 | right |

Seven of eight right. The wrong one is an edge case of the data, not of the scoring.
- Paper 1801.07804 has no body text in the release, only its abstract, and retrieval leaves the abstract out of the ranking.
- Its three questions therefore get an empty context. The floor answers with the first paragraph given, so it declines when none is given.
- They are yes/no questions without evidence, so declining scores Evidence-F1 1 on each.
- The answerer of the next task receives the abstract separately and can still answer them.

#### What the numbers show

1. **Our scoring is the official one.**
   - On both floors the official script gives the same numbers, by type too.
   - Declining scores exactly what the annotation counts imply: Evidence-F1 505 / 2,593, and Answer-F1 278 / 2,593 plus 0.3 of a question from the three written answers that contain the word "unanswerable".
   - Per-question scores, refusal groups and intervals, which the official script does not give, can therefore come from our implementation.
2. **Neither metric starts at zero, and the two floors score on different questions.**
   - Declining earns Evidence-F1 only where an annotator gave no text evidence. Citing a paragraph earns it only where that paragraph was annotated. Train has 2,675 annotations for 2,593 questions, so few questions have an annotator of each kind.
   - The first paragraph is annotated evidence for about a third of the scored questions (Hit@1 34.5%). Yet it scores only 3.8 points more than citing nothing (23.3% against 19.5%), because it gives up every question where citing nothing was right.
   - Knowing when to cite nothing is worth about as much as citing the right paragraph.
3. **A whole paragraph is a poor answer, even when it holds the answer.**
   - It scores 8.9% Answer-F1, less than declining everything.
   - It has 82.7 words on average, against a median of 9 to 12 for reference answers, so its precision stays low: 13.1% on extractive references, 9.5% on abstractive ones, almost nothing on yes/no references.
   - Generated answers have to be short, and yes/no questions need a yes or a no.
4. **Retrieval sets a limit before any model runs.** For 529 of the 2,092 answerable questions with text evidence (25.3%), no annotated evidence paragraph is among the five given. There, declining is the honest reply. The refusal analysis of the next task counts these questions apart from the 1,563 whose evidence was given.
5. **Cost.** Building the contexts takes 42.8 minutes, about 1 s per question as in the retrieval run. They are built once, and every answer experiment reads them.

#### What the numbers do not show

- **How well a model answers.** The floors bound generated answers from below and say nothing else about them.
- **Whether an answer is right in other words.** Token F1 rewards the reference's wording: "Yes, it does" scores 0.5 against "Yes", and a correct paraphrase can score little. Judging with a language model was left for later (decision 1).
- **The highest Evidence-F1 that citing paragraphs can reach.**
  - Evidence is compared as exact text. Only 92.3% of train text evidence entries equal a paragraph exactly, and 96.0% after whitespace normalisation ([data_notes.md](data_notes.md)). The 147 section-name entries equal no paragraph.
  - Even citing exactly the annotated paragraphs therefore stays below 100%. Some citations of the first-paragraph floor point at an annotated paragraph and earned nothing for this reason.
  - The gold-evidence run of the next task will measure the ceiling.
- **Anything about dev or test.** Both floors ran on train only.
- **Whether five paragraphs is the right context.** Neither floor depends on it: one reads the first paragraph, the other none.

**Consequence for the next task.** A generated answer adds something only if it beats both floors:
- above 10.7% Answer-F1, which declining everything reaches;
- above 23.3% Evidence-F1, which citing the first paragraph reaches.

To get there it has to be short, answer yes/no questions with a yes or a no, cite selectively, and cite nothing when the text holds no evidence.

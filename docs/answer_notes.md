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

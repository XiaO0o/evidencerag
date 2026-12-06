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

## Answers generated by Claude (planned 2026-12-06, before any generated answer)

Claude answers each question from the paragraphs it is given, cites the ones it used, and declines when they do not hold the answer. Settings are compared on a fixed sample of train papers; the chosen setting then runs once on all of train and is compared with both floors.

First experiment: [`2026-12-06_answers-opus-v1-sample`](../experiments/2026-12-06_answers-opus-v1-sample/).

### What Claude is given and returns

- **Given.** The question, the paper's abstract as background, and the context paragraphs labelled P1, P2, ... with their section names. The instructions (the system prompt) are versioned in `src/evidencerag/claude_answers.py`; the config names the version.
- **Returns.** A JSON reply in a fixed schema (structured outputs):
  - `insufficient_evidence`: true if no paragraph states what is needed;
  - `evidence`: the labels of the paragraphs the answer rests on, chosen from P1 to P*k* only;
  - `answer`: the answer.
- **Read back.** Labels become paragraph IDs; a repeated label is cited once. Insufficient evidence is a refusal. An answer that cites nothing is kept and counted apart.

### Decisions

1. **Model: Claude Opus 5.5, effort medium.**
   - Opus 5.5 always thinks before it answers; effort medium is its default.
   - Sonnet 5.5 and Haiku 5.5 run once on the sample with the same settings. The full run uses a cheaper model if its gap to Opus is within the variation of a repeated run.
   - These models take no temperature, so the same request can get a different answer. A repeat of the first run measures how much the scores move by chance; smaller differences are not read as real.
2. **Sending and scoring are separate.**
   - Only `scripts/generate_answers.py` calls the API. It stores each request with its raw response under `data/responses/`, named by the SHA-256 of the request and a repeat number.
   - `scripts/evaluate_answers.py` builds the same requests and reads the stored responses. Scoring, `--verify` and the official check cost nothing and give the same answers every time.
   - Responses quote paper text, so they are not committed.
3. **A development sample of 100 train papers.**
   - Drawn once with seed 0 and committed: [`experiments/samples/train-100-papers.json`](../experiments/samples/train-100-papers.json). It holds 291 questions: 265 answerable, 24 unanswerable, 2 disputed.
   - Reason: cost. A setting on the sample costs about a ninth of a run on all of train.
   - Cost one: with 24 unanswerable questions, the refusal share of that group has a wide interval.
   - Cost two: the sample is part of train, so the full train run includes questions the settings were chosen on. Dev gives the unseen check later.
4. **Context: the abstract and the first five paragraphs.**
   - The abstract helps Claude understand the paper but cannot be cited, because it is never annotated as evidence. An answer may not rest on it alone.
   - This changes one expectation of the floors above: the three questions of paper 1801.07804, which has no body text, get no paragraphs, so prompt v1 asks Claude to decline them. The paper is not in the sample.
   - Ten paragraphs are compared with five on the sample.
5. **Instructions (prompt v1), from what the floors showed.**
   - Yes/no questions get only "Yes" or "No".
   - Other answers are as short as possible, in the paper's own words, with several items separated by commas.
   - Cite only the paragraphs the answer rests on, usually one or two.
   - Mark the evidence insufficient when no paragraph states what is needed. Use no outside knowledge.
   - A wording is never changed once a response to it is stored; a new wording gets a new version. A unit test holds v1 to its checksum.
6. **One schema per run.** The labels of the schema run from P1 to the most paragraphs any question of the split can be given: *k*, or the largest annotated evidence set (21 on train) when the context is the annotated evidence. Every request of a run has the same schema, and a question's request is the same in a sample run and in a full run, so the full run reuses the sample's responses when the settings match.
7. **Unusable replies count as refusals, by kind.**
   - The kinds: cut off at `max_tokens`; declined by a safety classifier; context window exceeded; another stop reason; a reply that does not parse; a label the question was not given; an empty answer.
   - Above 1% of a run, the run is investigated before any setting is compared.
8. **Paying.**
   - Requests go as a Message Batch at half price, usually done within an hour. A 20-question pilot uses direct calls instead.
   - Prices are held in the code with the date they were checked (2026-12-06): per million input and output tokens, Opus 5.5 $4 and $20, Sonnet 5.5 $2 and $10, Haiku 5.5 $0.10 and $0.50.
   - Each config sets `budget_usd`. Before sending, `generate_answers.py` estimates the cost: input tokens from the API's free token counting, output tokens from stored responses of the same model and prompt (800 a request before there are any). It sends nothing if what the experiment has spent and the estimate exceed the budget, and nothing without `--yes`. The author confirms every paid run.
   - `results.json` records each run's tokens and cost, computed from the stored responses.
9. **Credentials** come from `ant auth login` (or an `ANTHROPIC_API_KEY` environment variable). No key is stored in the repository.

### Runs planned on the sample

1. A pilot of 20 questions of the first experiment, by direct calls: it checks the replies and measures output tokens before the batch. Its responses count towards that experiment.
2. Opus 5.5, prompt v1, five paragraphs: [`2026-12-06_answers-opus-v1-sample`](../experiments/2026-12-06_answers-opus-v1-sample/). Then 30 of its wrong answers and wrong refusals are read and labelled by kind.
3. Prompt v2, only if that reading shows a problem the wording can fix. Not run: the reading found 5 of 30 misses the wording can fix, below the 6 set beforehand (see the reading's results below).
4. Ten paragraphs instead of five: [`2026-12-06_answers-opus-v1-k10-sample`](../experiments/2026-12-06_answers-opus-v1-k10-sample/).
5. The ten-paragraph experiment again, as a repeat: [`2026-12-06_answers-opus-v1-k10-repeat-sample`](../experiments/2026-12-06_answers-opus-v1-k10-repeat-sample/). Changed on 2026-12-06, after the ten-paragraph run; it was planned as a repeat of the first experiment, run last. Ten paragraphs scored 4.8 points higher in Answer-F1 [+2.1, +7.6] ([`results.md`](results.md)). If that holds, the later runs and the full run use ten paragraphs, so the repeat measures chance for that setting, and every difference is read against it.
6. The annotated evidence as the context: what answering reaches when retrieval is perfect. Its gap to the five paragraphs is what retrieval costs.
7. Sonnet 5.5 and Haiku 5.5.

Then one run on all 2,593 train questions with the chosen setting, compared with both floors, reproduced with `--verify` and checked with the official evaluator.

### Prediction for the first experiment, written before the run

Also stored in its `config.json`.

- Answer-F1 between 33% and 48%, and Evidence-F1 between 35% and 50%: far above both floors, and above the first paragraph on the same questions with paired intervals that exclude zero.
  - The five paragraphs hold annotated evidence for about three quarters of the questions with text evidence (Hit@5 74.8% on train). There, a short answer in the paper's words should share most of its words with a reference, yes/no answers should mostly be right, and the cited paragraph should usually be annotated evidence.
  - Elsewhere Claude should decline, which scores nothing on an answerable question.
- Declines most of the 24 unanswerable questions, and between 5% and 25% of the 265 answerable ones, mostly where no annotated evidence paragraph was given.
- Unusable replies below 1%. The schema fixes the format, which leaves replies cut off at `max_tokens` or declined by a safety classifier.
- About 2,100 input tokens a question (the API's free token counting, before the run) and 300 to 1,500 output tokens with thinking: $2 to $7 for the responses, the pilot included.
- The official evaluator, given only the sample's papers, gives the same Answer-F1 and Evidence-F1.

### Checks before any answer is generated

- **Unit tests without network or SDK** for building requests, reading every kind of reply, the response store, the sample, token usage and cost.
- **The request format against the API.** The API's free token counting accepted 20 of the first experiment's requests, schema and thinking included, before any answer was generated.
- **Nothing else changed.** Both floors still reproduce their records exactly with `--verify`, and the summary table is unchanged.
- **The official evaluator on a sample.** It scores every question of the file it is given, and a question without a prediction scores 0. `scripts/check_official_scores.py` therefore gives it only the sample's papers. On fake responses, both gave the same numbers.

### Reading the misses of the first experiment (planned 2026-12-06, before reading)

The scores say how many points are lost, not why. Before the instructions or the context change, a fixed sample of the first experiment's misses is read and labelled.

- **A miss** is a question with Answer-F1 below 0.5: a wrong or partly wrong answer, a refusal of an answerable question, or an answer to an unanswerable one. The 2 disputed questions are left out.
- **The sample.** `scripts/sample_answer_errors.py` first checks that the stored predictions give the recorded results, then draws 30 misses with seed 0. Each is read with:
  - the question and every reference, with its evidence;
  - Claude's answer, its citations and the stored reply. The API does not return the thinking text, only its token count;
  - the abstract and the paragraphs given, marked where they are annotated evidence or cited, and the annotated evidence that was not given.
- **Categories, fixed before reading.** One per miss, the one nearest the cause: a questionable reference first, then missing evidence, then the reply. `borderline` marks a label the labeller was unsure of.

| Category | Meaning |
| --- | --- |
| reference questionable | The references disagree with the paper or with each other, or the question is unclear. |
| evidence not given | No annotated evidence paragraph was given, and the paragraphs given do not hold the answer: retrieval missed it, or it is only in a figure or table. |
| answered the unanswerable | Every annotator said unanswerable, but Claude answered. |
| declined with evidence given | The evidence was given, but Claude declined. |
| wrong yes/no | A yes/no question answered with the opposite of the reference. |
| wrong with evidence given | The evidence was given, but the answer is wrong or incomplete: misread, or taken from another paragraph. |
| right but too long | The answer holds the reference answer but adds explanation or detail. |
| right in other words | A reader would accept the answer, but its words differ from every reference. |

- **Who labels.** Claude (AI assistant). The labels file records that the author has not yet reviewed them, as for the retrieval labels.
- **What the counts decide.**
  - Three categories are ones the wording of the instructions can fix: declined with evidence given, answered the unanswerable, right but too long. If together they hold at least 6 of the 30 labels, a prompt v2 aimed at them runs on the same sample.
  - Many labels of evidence not given make the run with ten paragraphs the more important comparison.
  - Labels of right in other words and reference questionable are points the metric takes, not the answerer; nothing in the answerer changes for them.
  - Thirty labels estimate shares roughly: each count comes with an interval.
- **Prediction, before reading.** The largest categories are right in other words and evidence not given, about a quarter of the labels each. The three that the wording can fix hold between 4 and 10 labels together.

#### What the reading found (labelled 2026-12-06)

Labelled by Claude (AI assistant), not yet reviewed by the author; 17 of the 30 labels are borderline. Labels with a note each: [`answer_error_labels.json`](../experiments/2026-12-06_answers-opus-v1-sample/answer_error_labels.json). Counts: [`answer_errors.md`](../experiments/2026-12-06_answers-opus-v1-sample/answer_errors.md).

| Category | Labels | Of which borderline | Share of the 168 misses [95% interval] |
| --- | --- | --- | --- |
| right in other words | 10 | 5 | 33% [17, 50] |
| reference questionable | 7 | 5 | 23% [10, 40] |
| evidence not given | 7 | 4 | 23% [10, 37] |
| right but too long | 5 | 2 | 17% [3, 30] |
| wrong yes/no | 1 | 1 | 3% [0, 13] |
| answered the unanswerable | 0 | 0 | 0% [0, 10] |
| declined with evidence given | 0 | 0 | 0% [0, 10] |
| wrong with evidence given | 0 | 0 | 0% [0, 10] |

- **Against the prediction.** Half right: right in other words is the largest category, but at a third, and reference questionable holds as many labels as evidence not given. The three categories the wording can fix hold 5 labels, within 4 to 10.
- **Decision: no prompt v2.** 5 is below the 6 set beforehand. Two borderline labels, questions 9 and 26, would raise it to 7 as answered the unanswerable. In both, Claude's answer is stated in the paragraph it cited, so wording that made Claude decline them would not improve it.
- **What it shows.**
  1. Given the evidence, Claude rarely answers wrongly: no refusal and no wrong answer with the evidence given, and one yes/no answered the other way (question 11).
  2. 17 of the 30 are points the metric or the references take (right in other words, reference questionable), and 5 more are right answers with extra detail.
  3. Of the 7 misses without the evidence, 3 are retrieval misses (questions 2, 10, 16). The others cannot be fixed by retrieval: the answer is only in a table (25, 27), the parsed paper lacks its introduction (4), or a "No" rests on an experiment the paper does not have (12). Ten paragraphs are the next run.

### Prediction for ten paragraphs, written before the run

Experiment: [`2026-12-06_answers-opus-v1-k10-sample`](../experiments/2026-12-06_answers-opus-v1-k10-sample/). Also stored in its `config.json`. Everything is as in the first experiment except the context: the first ten paragraphs of the same ranking, so the first five are the same.

- **Counted before the run** from the stored ranking: ten paragraphs hold annotated evidence for 211 of the 265 answerable questions instead of 188. On the 23 that gain it, five paragraphs scored 25% Answer-F1 and no Evidence-F1, with 3 declines.
- Answer-F1 between 43% and 48%, and Evidence-F1 between 55% and 60% (44.3% and 54.1% with five).
- Against five paragraphs on the same questions:
  - Evidence-F1 rises by 1 to 6 points, with a paired interval that excludes zero;
  - Answer-F1 changes by −1 to +3 points, with an interval that includes zero. The gain is concentrated on 23 questions, small next to how much single answers vary.
- More paragraphs give more to answer from. Claude declines between 36 and 46 of the 291 questions (47 with five), at most 14 of the 24 unanswerable (14 with five), and under 10% of the answerable questions whose evidence was given (7.4% with five).
- Unusable replies below 1%.
- About 3,300 input tokens a question (948,489 for the run, by the API's free token counting before it) and 110 to 170 output tokens with thinking: $2.1 to $2.6.
- The official evaluator, given only the sample's papers, gives the same Answer-F1 and Evidence-F1.

### Prediction for the repeat, written before the run

Experiment: [`2026-12-06_answers-opus-v1-k10-repeat-sample`](../experiments/2026-12-06_answers-opus-v1-k10-repeat-sample/). Also stored in its `config.json`. The ten-paragraph experiment's requests sent again, stored as repeat 2, and compared with the first ten-paragraph run.

- Answer-F1 between 46% and 52%, and Evidence-F1 between 52% and 58% (49.0% and 55.1% in the first run).
- Against the first run, both differences lie between −3 and +3 points, with paired intervals that include zero. The 4.8-point gain of ten paragraphs over five is then larger than chance moves the scores.
- Answer-F1 differs on 80 to 150 of the 291 questions. Between five and ten paragraphs, 155 changed; most of them changed by chance.
- Claude declines between 25 and 40 questions (32 in the first run).
- Unusable replies below 1%.
- The requests are the same, so the input tokens are exactly those of the first run (946,573). 110 to 145 output tokens a question with thinking: $2.20 to $2.35.
- The official evaluator, given only the sample's papers, gives the same Answer-F1 and Evidence-F1.

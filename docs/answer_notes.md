# Answer notes

Design decisions, checks and results of the answer step: how answers are scored, what each answerer is given, the confirmation of the chosen setting on dev, a second prompt that was tried and not adopted, the final run on test, and its review by hand. Then how the answers are served: the API, the database it reads, its query log and errors, the web page, and Docker.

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
   - Changed on 2026-12-13, for the API: `POST /ask` also sends requests, only those of new questions and within its budget, and stores their responses apart under `data/responses-ask/` ([below](#serving-answers-post-ask-planned-2026-12-13-before-the-code)). The requests of answer experiments are still sent only by `generate_answers.py`.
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
6. **One schema per run.** The labels of the schema run from P1 to P*k*, the most paragraphs any question can be given. Every request of a run has the same schema, and a question's request is the same in a sample run and in a full run, so the full run reuses the sample's responses when the settings match.
   - Changed on 2026-12-06, before the sixth run: the annotated evidence alone was planned as a second kind of context, with labels up to its largest set (21 on train). It was replaced by a perfect ranking of ten paragraphs ([below](#a-perfect-ranking-of-ten-paragraphs-planned-2026-12-06-before-the-run)).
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
6. A perfect ranking of ten paragraphs: [`2026-12-06_answers-opus-v1-k10-annotated-first-sample`](../experiments/2026-12-06_answers-opus-v1-k10-annotated-first-sample/). The ten-paragraph run with every annotated evidence paragraph moved to the top of the ranking; its gap to the ten-paragraph run is what the ranking costs. Changed on 2026-12-06, before the run; it was planned as the annotated evidence alone ([below](#a-perfect-ranking-of-ten-paragraphs-planned-2026-12-06-before-the-run)).
7. Sonnet 5.5 and Haiku 5.5, with ten paragraphs: [`2026-12-11_answers-sonnet-v1-k10-sample`](../experiments/2026-12-11_answers-sonnet-v1-k10-sample/) and [`2026-12-11_answers-haiku-v1-k10-sample`](../experiments/2026-12-11_answers-haiku-v1-k10-sample/).

Then one run on all 2,593 train questions with the chosen setting, compared with both floors, reproduced with `--verify` and checked with the official evaluator: [`2026-12-11_answers-opus-v1-k10`](../experiments/2026-12-11_answers-opus-v1-k10/). Its model is picked by a rule set before the seventh runs ([below](#sonnet-55-and-haiku-55-with-ten-paragraphs-planned-2026-12-11-before-the-runs)).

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

### Results of the first three runs on the sample (2026-12-06)

Each config and prediction was committed before its run (`e83d69c`, `1d124bf`, `53e1ded`). Each run was reproduced with `--verify` from the stored responses. The official evaluator, given only the sample's papers, gave the same numbers, by type too. No reply was unusable. All numbers are from [`results.md`](results.md).

| Run | Context | Answer-F1 | Evidence-F1 | Declined (of 291) | Cost |
| --- | --- | --- | --- | --- | --- |
| First experiment | 5 paragraphs | 44.3% [40.6, 48.3] | 54.1% [49.0, 59.4] | 47 | $1.69 |
| Ten paragraphs | 10 paragraphs | 49.0% [45.1, 53.0] | 55.1% [50.1, 60.4] | 32 | $2.26 |
| Repeat of ten paragraphs | 10 paragraphs | 48.8% [45.1, 52.6] | 55.3% [50.5, 60.3] | 34 | $2.25 |

Paired comparisons on the same questions:

| Comparison | Answer-F1 | Evidence-F1 | Answer-F1 higher / lower |
| --- | --- | --- | --- |
| First experiment against the first paragraph | +33.9 [+30.0, +37.9] | +27.1 [+21.7, +32.5] | 203 / 49 |
| Ten paragraphs against five | +4.8 [+2.1, +7.6] | +1.1 [−1.5, +3.6] | 87 / 68 |
| Repeat against ten paragraphs | −0.2 [−2.0, +1.4] | +0.2 [−1.4, +1.6] | 70 / 58 |

#### Predictions against results

First experiment: eight of eleven right.

| Prediction | Result | |
| --- | --- | --- |
| Answer-F1 between 33% and 48% | 44.3% | right |
| Evidence-F1 between 35% and 50% | 54.1% | wrong |
| Above the first paragraph on the same questions, with paired intervals that exclude zero | +33.9 and +27.1 points, both clear of zero | right |
| Declines most of the 24 unanswerable questions | 14 | right |
| Declines between 5% and 25% of the 265 answerable ones | 12.5% (33) | right |
| Mostly where no annotated evidence paragraph was given | 19 of the 33: 7 with the evidence not given, 12 without text evidence | right |
| Unusable replies below 1% | none | right |
| About 2,100 input tokens a question | 2,136 | right |
| 300 to 1,500 output tokens a question with thinking | 117, 50 of them thinking | wrong |
| $2 to $7, the pilot included | $1.69 | wrong |
| The official evaluator gives the same numbers | the same, by type too | right |

Ten paragraphs: eight of twelve right.

| Prediction | Result | |
| --- | --- | --- |
| Answer-F1 between 43% and 48% | 49.0% | wrong |
| Evidence-F1 between 55% and 60% | 55.1% | right |
| Evidence-F1 rises by 1 to 6 points against five paragraphs, with an interval that excludes zero | +1.1 [−1.5, +3.6] | wrong |
| Answer-F1 changes by −1 to +3 points, with an interval that includes zero | +4.8 [+2.1, +7.6] | wrong |
| Declines between 36 and 46 questions | 32 | wrong |
| Declines at most 14 of the 24 unanswerable | 13 | right |
| Declines under 10% of the answerable questions whose evidence was given | 2.8% of 211 | right |
| Unusable replies below 1% | none | right |
| About 3,300 input tokens a question | 3,253 | right |
| 110 to 170 output tokens a question | 125 | right |
| $2.1 to $2.6 | $2.26 | right |
| The official evaluator gives the same numbers | the same, by type too | right |

Repeat: all ten right.

| Prediction | Result | |
| --- | --- | --- |
| Answer-F1 between 46% and 52% | 48.8% | right |
| Evidence-F1 between 52% and 58% | 55.3% | right |
| Both differences from the first ten-paragraph run between −3 and +3 points, with intervals that include zero | −0.2 [−2.0, +1.4] and +0.2 [−1.4, +1.6] | right |
| Answer-F1 differs on 80 to 150 questions | 128 | right |
| Declines between 25 and 40 questions | 34 | right |
| Unusable replies below 1% | none | right |
| Exactly the first run's input tokens, 946,573 | 946,573 | right |
| 110 to 145 output tokens a question | 123 | right |
| $2.20 to $2.35 | $2.25 | right |
| The official evaluator gives the same numbers | the same, by type too | right |

#### What the numbers show

1. **Claude is far above both floors.** On the same questions, the first experiment scores 33.9 points more Answer-F1 than the first paragraph and 27.1 more Evidence-F1.
2. **Chance moves the totals little but single questions a lot.**
   - Sent twice, the same requests scored within 0.2 points of each other, with paired intervals reaching no more than two points either way.
   - Yet 128 of the 291 questions changed Answer-F1. Small groups move too: Answer-F1 on the 37 yes/no questions went from 78.5% to 73.1% between the two identical runs.
   - Totals over the sample can therefore be compared, but single questions and small groups cannot.
   - Declining is steadier than wording: 31 questions were declined in both runs and 4 in only one.
3. **Ten paragraphs beat five, through fewer refusals.**
   - Answer-F1 gains 4.8 points [+2.1, +7.6], well outside what chance gives between identical runs.
   - Declines fall from 47 to 32. Five paragraphs declined 17 questions that ten answered; the reverse happened 2 times, against 4 flips in either direction between identical runs.
   - Even questions whose evidence was already among the first five paragraphs are declined less. Five paragraphs declined 14 of those 188 (7.4%). Ten paragraphs declined 6 of the 211 whose evidence they held (2.8%), and those 211 include the 188. More text makes Claude answer more readily, not only when the extra text holds the evidence.
   - On those 188 questions Answer-F1 rose by 3.5 points [+0.2, +7.2]: 2.2 of the 4.8 points over all questions (paired comparisons by group in [`results.md`](results.md), recorded after this write-up).
   - Evidence-F1 barely moves (+1.1 [−1.5, +3.6]). Answers cite 1.8 paragraphs on average instead of 1.5, which costs precision.
4. **The prediction for ten paragraphs looked for the gain in the wrong place.** It expected the gain mostly in Evidence-F1, from the 23 questions whose evidence enters at ranks 6 to 10. The gain came in Answer-F1, through fewer refusals on all kinds of questions. Its four wrong claims follow from this: Answer-F1 too low, its difference too small, an Evidence-F1 interval clear of zero, and too many declines.
5. **Costs are low.** Opus answered with 117 to 125 output tokens a question, about 50 of them thinking. A run costs $1.69 with five paragraphs and $2.26 with ten. At the sample's cost per question, the 2,593 train questions would cost about $20 with ten paragraphs.

#### What the numbers do not show

- **Whether ten paragraphs also win on other questions.** One sample of 100 train papers; dev checks later.
- **Whether more than ten would help further.** Not run.
- **Whether citations improve with ten paragraphs.** The Evidence-F1 interval includes zero.
- **Chance for other models.** The repeat measures it for Opus 5.5 with ten paragraphs only.
- **Why the misses happen in the later runs.** Only the first experiment's misses were read, and those labels are not yet reviewed by the author.

**Consequence for the next runs.**
- Ten paragraphs are the context for Sonnet 5.5, Haiku 5.5 and the full run. The annotated evidence is compared with ten paragraphs.
- A difference between settings counts only if its paired interval excludes zero and it is clearly larger than the movement between the two identical runs.

### A perfect ranking of ten paragraphs (planned 2026-12-06, before the run)

The sixth run asks what retrieval costs: how much higher the scores would be if the ranking were perfect.

**The context.** The first ten paragraphs of the reranker's ranking ([`2026-12-05_rerank-qwen3`](../experiments/2026-12-05_rerank-qwen3/)), after every paragraph an annotator gave as evidence has been moved to the top:
- the evidence keeps its order in the ranking; evidence beyond the 20 stored ranks follows in its order in the paper;
- with several annotators, the evidence of all of them;
- the other paragraphs follow in their order, up to ten;
- a question without text evidence keeps its ten paragraphs, and so does one whose evidence already leads the ranking.

In the config: `"contexts": {"retrieval": "2026-12-05_rerank-qwen3", "k": 10, "annotated_first": true}`.

**Why not the annotated evidence alone, as planned.**
- **It gives away which questions can be answered.**
  - The 24 unanswerable questions and the 27 answerable ones without text evidence would get no paragraphs at all, and Claude would decline them.
  - Declining scores full Answer-F1 where every annotator said unanswerable, and full Evidence-F1 where no annotator gave a paragraph. With ten paragraphs those two groups score 54.2% and 32.7% Answer-F1, and 54.2% and 29.6% Evidence-F1 (paired comparisons by group in [`results.md`](results.md)).
  - Their change would come from the missing paragraphs, not from better retrieval.
- **It shortens the context** to the few paragraphs the annotators chose. Length alone changes the scores: on the 188 questions whose evidence was already among five paragraphs, ten paragraphs scored 3.5 points more Answer-F1 [+0.2, +7.2].
- **A perfect ranking changes one thing**: which paragraphs are among the ten, and where the evidence stands. The length, and every question without text evidence, stay as in the ten-paragraph run.

**Decisions.**
1. **Settings as in the ten-paragraph run**: Opus 5.5, effort medium, prompt v1, labels P1 to P10, no repeat number. A question whose ten paragraphs do not change gets exactly the request of that run, so it reuses the stored response: no cost, and no chance. Only the others are sent.
2. **Compared with the first ten-paragraph run** (`compare_with`), also within the groups of its questions (`scripts/compare_answer_groups.py`). The gain should come from the 27 answerable questions whose evidence the ten paragraphs lacked. There they scored 24.9% Answer-F1 and no Evidence-F1, against 53.7% and 65.6% where the evidence was given.
3. **Read against chance.** Sent again in the repeat, the same requests moved Answer-F1 by −0.4 points [−2.6, +1.8] on the questions whose evidence was given, and by +0.4 [−0.5, +1.5] on those whose evidence was not.
4. **A question with more than ten evidence paragraphs keeps its first ten**, so that every request keeps the labels P1 to P10.
5. **The annotated evidence alone was removed from the code.** It was never run.

### Prediction for the perfect ranking, written before the run

Experiment: [`2026-12-06_answers-opus-v1-k10-annotated-first-sample`](../experiments/2026-12-06_answers-opus-v1-k10-annotated-first-sample/). Also stored in its `config.json`. Everything is as in the ten-paragraph experiment except where the annotated evidence stands in the ranking.

- **Counted before the run** with the committed code, against the ten-paragraph run:
  - 120 questions keep their ten paragraphs in the same order: the 24 unanswerable, the 27 without text evidence, 68 whose evidence already led the ranking, and 1 disputed. Their requests are those of the ten-paragraph run, whose responses are stored.
  - 104 keep their ten paragraphs in another order.
  - 67 get new paragraphs. For 27 the ten lacked the evidence: it stood at ranks 11 to 20 for 20 of them and beyond the 20 stored ranks for 7. For the other 40 only part of the evidence was among the ten; their evidence paragraphs among the ten go from 69 to 141.
  - 4 questions have more than ten evidence paragraphs, and 33 have evidence beyond the 20 stored ranks.
  - So 171 requests are sent. Between the two identical ten-paragraph runs, chance moved those 171 questions by −0.1 points of Answer-F1 [−1.3, +1.0] and −0.7 of Evidence-F1 [−1.7, +0.1], over all 291 questions.
- **What the ranges rest on**, as the mean of the two ten-paragraph runs:
  - The 23 questions whose evidence entered at ranks 6 to 10 went from 25.2% Answer-F1 and no Evidence-F1 with five paragraphs to 41.7% and 31.6% with ten. The 27 should do about as well: their evidence now stands first, but the reranker found it harder still to match.
  - Where the evidence was given, the scores fall with its rank: 60.1% Answer-F1 and 78.9% Evidence-F1 where it stood first (88 questions), 50.4% and 61.9% at ranks 2 to 5 (100), 41.7% and 31.6% at ranks 6 to 10 (23). Part of that is the question rather than the position, since evidence that is easy to match is ranked first. How much moving the evidence to the top adds is therefore uncertain, and the ranges for those questions are wide.
- **Against the ten-paragraph run** on the same questions:
  - Evidence-F1 rises by 2 to 9 points, to between 57% and 64%, with a paired interval that excludes zero.
  - Answer-F1 rises by 0 to 4 points, to between 49% and 53%. Whether its interval excludes zero is left open: chance alone moves the questions sent again by about a point either way, and the gain is concentrated on few questions.
- **Within the groups of the ten-paragraph run** (`comparison_by_group.json`):
  - The 27 whose evidence it lacked: Answer-F1 from 24.9% to between 32% and 52%, and Evidence-F1 from 0 to between 20% and 50%, both with intervals that exclude zero. They add more than half of the gain in Answer-F1.
  - The 211 whose evidence it gave: Answer-F1 changes by −3 to +4 points, and Evidence-F1 by 0 to +9.
  - A check rather than a prediction: the 120 questions whose paragraphs do not change score exactly as in the ten-paragraph run, so the 27 without text evidence and the 24 unanswerable do not change at all.
- Claude declines between 24 and 34 questions (32 in the ten-paragraph run), 22 of them in the reused responses.
- Unusable replies below 1%.
- About 944,600 input tokens: 383,472 in the 120 stored responses, and about 561,130 for the 171 sent, by the API's free token counting before the run. 105 to 130 output tokens a question with thinking.
- The 171 sent cost $1.28 to $1.40. The cost recorded with the run counts every stored response, so it is $2.18 to $2.30, of which $0.90 was paid in the ten-paragraph run.
- The official evaluator, given only the sample's papers, gives the same Answer-F1 and Evidence-F1.

### Results of the perfect ranking (run 2026-12-11)

The config and prediction were committed before the run (`5d536ff`); the experiment keeps the date it was planned. The 171 requests went as one batch, and the other 120 reused the stored responses of the ten-paragraph run. The run was reproduced with `--verify`, and the official evaluator, given only the sample's papers, gave the same numbers, by type too. No reply was unusable. All numbers are from [`results.md`](results.md).

| Run | Context | Answer-F1 | Evidence-F1 | Declined (of 291) | Cost |
| --- | --- | --- | --- | --- | --- |
| Ten paragraphs | 10 paragraphs | 49.0% [45.1, 53.0] | 55.1% [50.1, 60.4] | 32 | $2.26 |
| Perfect ranking | the same, annotated evidence first | 52.3% [48.5, 56.3] | 62.1% [57.4, 67.1] | 30 | $2.24 |

The cost recorded with the run counts all 291 stored responses. $0.90 of it is the 120 reused responses, paid in the ten-paragraph run (as `generate_answers.py` reported before sending), so the run spent $1.34.

Against the ten-paragraph run on the same questions, Answer-F1 rose by 3.3 points [+1.5, +5.2] and Evidence-F1 by 6.9 [+4.2, +10.0]. Answer-F1 was higher on 66 questions and lower on 44. By group of the ten-paragraph run:

| Group | Questions | Same paragraphs | Answer-F1 | Evidence-F1 | Adds (Answer-F1 / Evidence-F1) |
| --- | --- | --- | --- | --- | --- |
| Answerable, evidence given | 211 | 68 | 53.7 → 55.2, +1.5 [−0.5, +3.5] | 65.6 → 68.5, +3.0 [+0.8, +5.2] | +1.1 / +2.1 |
| Answerable, evidence not given | 27 | 0 | 24.9 → 48.2, +23.3 [+12.2, +35.8] | 0.0 → 51.6, +51.6 [+36.4, +66.4] | +2.2 / +4.8 |
| Answerable, no text evidence | 27 | 27 | 32.7, no change | 29.6, no change | 0 / 0 |
| Unanswerable | 24 | 24 | 54.2, no change | 54.2, no change | 0 / 0 |
| Disputed | 2 | 1 | 43.8 → 53.8 | 50.0, no change | +0.1 / 0 |

#### Predictions against results

Thirteen of fourteen right.

| Prediction | Result | |
| --- | --- | --- |
| Evidence-F1 rises by 2 to 9 points, to between 57% and 64%, with an interval that excludes zero | 62.1%, +6.9 [+4.2, +10.0] | right |
| Answer-F1 rises by 0 to 4 points, to between 49% and 53% | 52.3%, +3.3 [+1.5, +5.2] | right |
| The 27 whose evidence the ten lacked: Answer-F1 to between 32% and 52%, with an interval that excludes zero | 48.2%, +23.3 [+12.2, +35.8] | right |
| The 27: Evidence-F1 to between 20% and 50%, with an interval that excludes zero | 51.6%, +51.6 [+36.4, +66.4] | wrong |
| The 27 add more than half of the gain in Answer-F1 | 2.2 of the 3.3 points | right |
| The 211 whose evidence was given: Answer-F1 changes by −3 to +4 points | +1.5 [−0.5, +3.5] | right |
| The 211: Evidence-F1 changes by 0 to +9 points | +3.0 [+0.8, +5.2] | right |
| Declines between 24 and 34 questions | 30 | right |
| Unusable replies below 1% | none | right |
| About 944,600 input tokens | 944,915 | right |
| 105 to 130 output tokens a question | 119, 43 of them thinking | right |
| The 171 sent cost $1.28 to $1.40 | $1.34 | right |
| The cost recorded with the run $2.18 to $2.30 | $2.24 | right |
| The official evaluator gives the same numbers | the same, by type too | right |

The check held: the 120 questions whose paragraphs did not change scored exactly as in the ten-paragraph run. The interval of Answer-F1, left open, excludes zero.

#### What the numbers show

1. **The ranking costs 3.3 points of Answer-F1 and 6.9 of Evidence-F1** at ten paragraphs: that is what a ranking with every annotated evidence paragraph first would add. Both intervals exclude zero, and both differences are far beyond the movement between the two identical runs (−0.2 and +0.2 points).
2. **Two thirds of it comes from the 27 questions whose evidence the ten paragraphs lacked.**
   - They add 2.2 of the 3.3 points of Answer-F1 and 4.8 of the 6.9 of Evidence-F1.
   - Given their evidence, they scored 48.2% Answer-F1, not far below the 55.2% of the questions whose evidence the ranking already held.
   - Claude declined 2 of them instead of 5.
3. **Where the evidence was already among the ten, the gain is small**: +1.5 points of Answer-F1 [−0.5, +3.5] and +3.0 of Evidence-F1 [+0.8, +5.2] on the 211 questions, 68 of which kept their paragraphs.
4. **More paragraphs helped the answers; a perfect ranking helps the citations.** Ten paragraphs instead of five added 4.8 points of Answer-F1 and 1.1 of Evidence-F1. A perfect ranking of the ten adds 3.3 and 6.9.
5. **Even with a perfect ranking, Answer-F1 is 52.3%.** Most of the missing points lie beyond retrieval. In the reading of the first experiment's misses, 17 of 30 were points the metric or the references take, and 5 more were right answers with extra detail (labels not yet reviewed by the author).
6. **The prediction's one miss.** Evidence-F1 on the 27 reached 51.6%, just above the 20% to 50% predicted. Its reference, the 23 questions whose evidence entered at ranks 6 to 10, reached 31.6%. The 27 did better with their evidence first, but the records do not say whether the position or the questions made the difference.

#### What the numbers do not show

- **Whether the order of the ten paragraphs matters.** The records pair questions within groups. Among the 211 whose evidence was given, they do not separate the 103 whose paragraphs only changed order from the 40 that gained evidence paragraphs.
- **The cost of the ranking with more or fewer paragraphs.** Only ten were tested.
- **Other models and other questions.** Opus 5.5 on one sample of 100 train papers.
- **Evidence the annotators did not mark.** A perfect ranking here is one that finds the annotated paragraphs; other paragraphs may hold the answer too.

**Consequence for the next runs.**
- The perfect ranking uses the annotations, so it is a ceiling, not a setting. Sonnet 5.5, Haiku 5.5 and the full run keep the reranker's first ten paragraphs.
- Retrieval is not where most of the remaining points are: finding every annotated evidence paragraph adds 3.3 points of Answer-F1 on this sample.

### Sonnet 5.5 and Haiku 5.5 with ten paragraphs (planned 2026-12-11, before the runs)

The perfect ranking showed that retrieval costs 3.3 points of Answer-F1 at ten paragraphs. The next question is what the model costs: whether a cheaper model answers as well as Opus 5.5.

**Checked before the runs** (2026-12-11):
- The Claude API documentation lists Sonnet 5.5 and Haiku 5.5 with everything the requests use: adaptive thinking, the five effort levels, structured outputs, Message Batches and token counting.
  - Their prices per million input and output tokens are those in the code: Sonnet 5.5 $2 and $10, Haiku 5.5 $0.10 and $0.50, against $4 and $20 for Opus 5.5. A batch costs half.
  - Sonnet's default effort is high; Opus's and Haiku's is medium.
- The API's free token counting accepted the ten-paragraph requests for both models. On four requests checked one by one, the three models counted the same tokens, and as many as the Opus run used.

**Decisions.**
1. **Only the model changes.** Everything else is as in the ten-paragraph run: the reranker's first ten paragraphs, prompt v1, effort medium, `max_tokens` 16,000, labels P1 to P10, the same sample. Effort stays medium for every model, below Sonnet's default, so that one thing changes at a time. A run of Sonnet at high can follow if it falls just short.
2. **Compared with the Opus ten-paragraph run** (`compare_with`), also within its groups (`scripts/compare_answer_groups.py`). The paragraphs are the same, so the groups are too.
3. **No pilot.** The token counting accepted the requests. Each budget covers an estimate that assumes 800 output tokens a request: $2.11 for Sonnet against a budget of $3, and $0.11 for Haiku against $0.50.
4. **No repeat.** The paired intervals hold the chance of both runs; between the two identical Opus runs they reached about two points either way. A repeat is run only if a result falls near the threshold of the rule below.
5. **The rule that picks the model, set before the runs.** The full train run, and at first the API, use the cheapest model that, against Opus on the same questions, loses no more than 2 points of Answer-F1 and no more than 2 of Evidence-F1, with unusable replies below 1%. Otherwise they use Opus.
   - Two points is about how far the paired intervals reached between the two identical Opus runs.
   - At the sample's cost per question, the 2,593 train questions would cost about $20 with Opus in a batch. Sonnet's prices are half of Opus's, and Haiku's a fortieth.
6. **Labels in other capitals.** The documentation says structured outputs do not guarantee the capitals of string enum values, so a reply could cite "p3". The reader stays strict: such a reply is unusable and counted by kind. If a model's unusable replies reach 1%, they are read before its result is used.
7. **No code changes.** The code already holds the three models and their prices.

### Predictions for Sonnet 5.5 and Haiku 5.5, written before the runs

Experiments: [`2026-12-11_answers-sonnet-v1-k10-sample`](../experiments/2026-12-11_answers-sonnet-v1-k10-sample/) and [`2026-12-11_answers-haiku-v1-k10-sample`](../experiments/2026-12-11_answers-haiku-v1-k10-sample/). Also stored in their `config.json`.

- **What they rest on.** No answer from either model has been seen.
  - Opus reached 49.0% Answer-F1 and 55.1% Evidence-F1 with the reranker's ten paragraphs, and 52.3% and 62.1% with a perfect ranking. There is little room above Opus, so a smaller model can lose more than it can gain.
  - 17 of the 30 misses read in the first experiment were points the metric or the references take, not the answerer (labels not yet reviewed by the author).
- **Sonnet 5.5.** Answer-F1 and Evidence-F1 each differ from Opus by −4 to +2 points, to between 45% and 51% and between 51% and 57%, with intervals that include zero. It declines between 25 and 45 questions (32 with Opus).
- **Haiku 5.5.** Answer-F1 is lower by 1 to 10 points, at between 39% and 48%, and Evidence-F1 by 2 to 15, at between 40% and 53%, both with intervals that exclude zero. It declines between 25 and 55 questions.
- **The rule** picks Sonnet or keeps Opus; it does not pick Haiku.
- Unusable replies below 1% for both.
- Both send exactly the 946,573 input tokens of the Opus run.
  - Sonnet uses 100 to 300 output tokens a question with thinking: $1.05 to $1.40.
  - Haiku uses 100 to 800, since its model page says it thinks even when told to answer directly: $0.05 to $0.11.
- The official evaluator, given only the sample's papers, gives the same Answer-F1 and Evidence-F1 for both.

### Results of Sonnet 5.5 and Haiku 5.5 (run 2026-12-11)

Both configs and predictions were committed before the runs (`f46c8c4`). Each batch returned all 291 responses. Both runs were reproduced with `--verify`, and the official evaluator, given only the sample's papers, gave the same numbers, by type too. No reply was unusable. All numbers are from [`results.md`](results.md).

| Run | Model | Answer-F1 | Evidence-F1 | Declined (of 291) | Output tokens a question (thinking) | Cost |
| --- | --- | --- | --- | --- | --- | --- |
| Ten paragraphs | Opus 5.5 | 49.0% [45.1, 53.0] | 55.1% [50.1, 60.4] | 32 | 125 (51) | $2.26 |
| Sonnet | Sonnet 5.5 | 41.4% [37.5, 45.2] | 53.7% [48.5, 59.0] | 54 | 77 (1) | $1.06 |
| Haiku | Haiku 5.5 | 39.7% [35.6, 43.8] | 52.3% [47.1, 58.4] | 49 | 111 (45) | $0.06 |

Against Opus on the same questions:

| Run | Answer-F1 | Evidence-F1 | Answer-F1 higher / lower |
| --- | --- | --- | --- |
| Sonnet | −7.6 [−10.4, −5.0] | −1.4 [−4.7, +1.9] | 60 / 119 |
| Haiku | −9.4 [−12.8, −6.1] | −2.8 [−6.3, +0.4] | 74 / 109 |

**The rule keeps Opus.** Neither model stays within 2 points of Opus in Answer-F1: Sonnet loses 7.6 and Haiku 9.4. Both fall far beyond the threshold, so no repeat is run. Opus 5.5 is the model of the full train run and, at first, of the API.

#### Predictions against results

Thirteen of seventeen right: five of eight for Sonnet, seven of eight for Haiku, and the rule.

| Prediction | Result | |
| --- | --- | --- |
| Sonnet: Answer-F1 differs from Opus by −4 to +2 points, with an interval that includes zero | −7.6 [−10.4, −5.0] | wrong |
| Sonnet: Evidence-F1 differs by −4 to +2 points, with an interval that includes zero | −1.4 [−4.7, +1.9] | right |
| Sonnet: declines between 25 and 45 questions | 54 | wrong |
| Sonnet: unusable replies below 1% | none | right |
| Sonnet: exactly 946,573 input tokens | 946,573 | right |
| Sonnet: 100 to 300 output tokens a question | 77, 1 of them thinking | wrong |
| Sonnet: $1.05 to $1.40 | $1.06 | right |
| Sonnet: the official evaluator gives the same numbers | the same, by type too | right |
| Haiku: Answer-F1 lower by 1 to 10 points, with an interval that excludes zero | −9.4 [−12.8, −6.1] | right |
| Haiku: Evidence-F1 lower by 2 to 15 points, with an interval that excludes zero | −2.8 [−6.3, +0.4] | wrong |
| Haiku: declines between 25 and 55 questions | 49 | right |
| Haiku: unusable replies below 1% | none | right |
| Haiku: exactly 946,573 input tokens | 946,573 | right |
| Haiku: 100 to 800 output tokens a question | 111, 45 of them thinking | right |
| Haiku: $0.05 to $0.11 | $0.06 | right |
| Haiku: the official evaluator gives the same numbers | the same, by type too | right |
| The rule picks Sonnet or keeps Opus, not Haiku | keeps Opus | right |

#### What the numbers show

1. **At the same settings, Opus answers clearly better.** Sonnet scores 7.6 points less Answer-F1 and Haiku 9.4, with intervals far from zero. Their Evidence-F1 is closer: −1.4 and −2.8 points, with intervals that include zero.
2. **Yes/no questions make most of the gap.** On the 37 questions whose best reference is yes or no, Answer-F1 is 78.5% with Opus, 43.5% with Sonnet and 35.2% with Haiku. That accounts for 4.4 of Sonnet's 7.6 points and 5.5 of Haiku's 9.4.
3. **The smaller models decline more.** Sonnet declined 23 questions that Opus answered, and Opus 1 that Sonnet answered; for Haiku, 20 and 3. Where the evidence was given, Sonnet declined 9.5% of the questions and Haiku 8.1%, against 2.8% with Opus.
4. **Their citations are worse where the evidence was given.** There Evidence-F1 fell by 4.3 points with Sonnet [−7.7, −1.4] and 5.3 with Haiku [−9.4, −1.6]. Over all questions the fall is smaller, because declining a question without text evidence scores full Evidence-F1: on those 27 questions Evidence-F1 rose by 14.8 and 11.1 points, with intervals that include zero.
5. **Sonnet barely thought at effort medium**: 1 thinking token a question, against 51 for Opus and 45 for Haiku. Haiku thought about as much as Opus and lost even more, so the gap is not only a matter of thinking.
6. **The prediction put Sonnet close to Opus.** It did not foresee the declines and the lost yes/no answers, which make its two main misses: Sonnet's Answer-F1 (−7.6 against −4 to +2) and its declines (54 against at most 45). Sonnet also used fewer output tokens than the 100 predicted, as it barely thought, and Haiku's Evidence-F1 interval reaches zero (+0.4).
7. **The savings are small in dollars.** The sample cost $2.26 with Opus, $1.06 with Sonnet and $0.06 with Haiku. The full train run with Opus should cost about $20.

#### What the numbers do not show

- **Why the yes/no questions fall.** The records give Answer-F1 by type, not whether those answers were declined, wrong or too long.
- **Sonnet at its default effort, high.** The plan allowed a run of Sonnet at high only if it fell just short; it fell 5.6 points beyond the threshold.
- **Other prompts.** Prompt v1 was not changed after the reading of Opus's misses. A prompt written for the smaller models might narrow the gap.
- **Chance for these models.** No repeat was run; the paired intervals carry it.

**Consequence for the next runs.** The full train run uses Opus 5.5 on the reranker's first ten paragraphs, prompt v1, effort medium, at about $20.

### The full train run (planned 2026-12-11, before the run)

Experiment: [`2026-12-11_answers-opus-v1-k10`](../experiments/2026-12-11_answers-opus-v1-k10/).

**Decisions.**
1. **The setting chosen on the sample**: Opus 5.5 on the reranker's first ten paragraphs, prompt v1, effort medium, as kept by the rule. The labels run from P1 to P10, as on the sample, so the 291 questions of the sample get exactly the requests of the ten-paragraph sample run and reuse its stored responses. The other 2,302 are sent as one batch.
2. **Compared with the first-paragraph floor** on the same questions (`compare_with`). The refusing floor stands in the same table of [`results.md`](results.md), unpaired.
3. **Cost.** The API's free token counting puts the 2,302 requests at $17.24. With the $2.26 of the stored responses, the run stays within its budget of $25.

**Counted before the run**, from the stored ranking, the annotations and the stored predictions, with no API calls:

| Questions | Train | Sample | Sample, ten paragraphs: Answer-F1 / Evidence-F1 |
| --- | --- | --- | --- |
| Evidence ranked first | 723 (27.9%) | 88 (30.2%) | 60.3% / 77.2% |
| First evidence at ranks 2 to 5 | 840 (32.4%) | 100 (34.4%) | 50.4% / 62.7% |
| First evidence at ranks 6 to 10 | 254 (9.8%) | 23 (7.9%) | 43.0% / 33.8% |
| Evidence not among the ten | 275 (10.6%) | 27 (9.3%) | 24.9% / 0.0% |
| No text evidence | 223 (8.6%) | 27 (9.3%) | 32.7% / 29.6% |
| Unanswerable | 271 (10.5%) | 24 (8.2%) | 54.2% / 54.2% |
| Disputed | 7 (0.3%) | 2 (0.7%) | 43.8% / 50.0% |

- **Train is slightly harder than the sample.** Its evidence is ranked first less often and missing from the ten more often, and more of its questions are unanswerable. The first-paragraph floor agrees: 8.9% Answer-F1 and 23.3% Evidence-F1 on train, against 10.4% and 26.9% on the sample.
- **Weighting the sample's scores** in each group by the group's share in train gives 48.6% Answer-F1 [44.7, 52.8] and 53.5% Evidence-F1 [49.2, 57.6]. The intervals come from resampling the sample's papers.

### Prediction for the full train run, written before the run

Also stored in its `config.json`.

- Answer-F1 between 45% and 53%, and Evidence-F1 between 49% and 58% (49.0% and 55.1% on the sample). Each 95% interval is narrower than 4 points; the sample's were 7.9 and 10.3 points wide, on about nine times fewer papers.
- Against the first-paragraph floor, Answer-F1 is higher by 36 to 44 points and Evidence-F1 by 26 to 35, with paired intervals that exclude zero.
- A check rather than a prediction: the 291 questions of the sample are answered exactly as in the ten-paragraph sample run.
- Claude declines between 250 and 380 of the 2,593 questions (12.2% after weighting, 11.0% on the sample), and between 40% and 70% of the 271 unanswerable ones (54.2% of 24 on the sample).
- Unusable replies below 1%.
- About 8,160,000 input tokens: 946,573 in the stored responses, and about 7,213,448 for the 2,302 sent, by the API's free token counting. 110 to 140 output tokens a question with thinking.
- The 2,302 sent cost $16.60 to $18.00. The cost recorded with the run counts every stored response, so it is $18.80 to $20.30, of which $2.26 was paid in the ten-paragraph sample run.
- The official evaluator gives the same Answer-F1 and Evidence-F1.

### Results of the full train run (run 2026-12-11)

Run from commit `3bdbcb2`, after the config and prediction were committed in `be44b21`. The run was reproduced with `--verify`, and the official evaluator gave the same numbers, by type too. No reply was unusable. All numbers are from [`results.md`](results.md) and the experiment's records.

**A repeated request stopped the first attempt.** Paper 1912.13109 has the question "What dataset is used?" twice, under two question IDs with a reference each. Both questions make the same request, so its key appeared twice in the batch. The API refused the whole batch, since the IDs in a batch must be unique. Nothing was sent or charged.
- **The fix.** Commit `3bdbcb2` sends a request once when two questions make the same one, and both questions read its response. Train has no other such pair, and dev has none.
- **The run.** 2,301 requests were sent for the 2,302 questions outside the sample, as one batch, and all of them succeeded.
- **The records count answers, not responses.** The 2,593 answers come from 2,592 stored responses, so the shared response's tokens (2,594 input) and its cost (under one cent) count twice.

| Run | Questions | Answer-F1 | Evidence-F1 | Declined | Output tokens a question (thinking) | Cost |
| --- | --- | --- | --- | --- | --- | --- |
| Opus 5.5, ten paragraphs | 2,593 | 50.7% [49.2, 52.2] | 52.5% [50.9, 54.2] | 308 | 116 (47) | $19.64 |
| The same on the sample | 291 | 49.0% [45.1, 53.0] | 55.1% [50.1, 60.4] | 32 | 125 (51) | $2.26 |
| First paragraph, cited | 2,593 | 8.9% [8.4, 9.5] | 23.3% [21.8, 25.0] | 3 | | |
| Declines every question | 2,593 | 10.7% [9.5, 12.1] | 19.5% [17.7, 21.2] | 2,593 | | |

Against the first paragraph on the same questions:
- Answer-F1 is higher by 41.8 points [+40.2, +43.5], and Evidence-F1 by 29.2 [+27.3, +31.0].
- Answer-F1 is higher on 1,983 questions and lower on 335.
- Of the 308 questions Claude declined, the first paragraph answered 305.

The same difference within the groups of the first paragraph's run, which are defined by its five paragraphs:

| Questions | Count | Answer-F1 | Evidence-F1 | Adds to the difference (Answer / Evidence) |
| --- | --- | --- | --- | --- |
| Evidence among the five | 1,563 | 12.2 → 55.9, +43.8 [+41.7, +45.8] | 38.4 → 66.5, +28.1 [+25.6, +30.7] | +26.4 / +16.9 |
| Evidence not among the five | 529 | 6.3 → 38.6, +32.3 [+29.2, +35.6] | 0.0 → 20.7, +20.7 [+18.0, +23.8] | +6.6 / +4.2 |
| No text evidence | 223 | 3.3 → 41.1, +37.8 [+31.6, +44.6] | 1.3 → 29.6, +28.3 [+22.1, +34.6] | +3.3 / +2.4 |
| Unanswerable | 271 | 0.0 → 52.8, +52.8 [+46.9, +59.0] | 0.0 → 52.8, +52.8 [+46.9, +59.0] | +5.5 / +5.5 |
| Disputed | 7 | 5.8 → 43.2, +37.4 [+4.3, +65.5] | 14.3 → 59.8, +45.5 [+17.9, +79.8] | +0.1 / +0.1 |

Declines and Answer-F1 by type, with question counts in parentheses:

| | Full train run | Sample |
| --- | --- | --- |
| Declined, unanswerable | 52.8% [46.9, 59.0] (271) | 54.2% [34.8, 75.0] (24) |
| Declined, answerable | 7.1% [6.1, 8.3] (2,315) | 7.2% [4.2, 10.2] (265) |
| of which the evidence was among the ten | 2.9% (1,817) | 2.8% (211) |
| of which it was not | 16.7% (275) | 18.5% (27) |
| of which there is no text evidence | 29.6% (223) | 29.6% (27) |
| Answer-F1, extractive | 50.9% (1,316) | 51.5% (159) |
| Answer-F1, abstractive | 29.1% (608) | 26.5% (71) |
| Answer-F1, yes/no | 81.7% (398) | 78.5% (37) |
| Answer-F1, unanswerable | 52.8% (271) | 54.2% (24) |

#### Predictions against results

Twelve of thirteen right, and the check holds.

| Prediction | Result | |
| --- | --- | --- |
| Answer-F1 between 45% and 53% | 50.7% [49.2, 52.2] | right |
| Evidence-F1 between 49% and 58% | 52.5% [50.9, 54.2] | right |
| Each 95% interval narrower than 4 points | 3.0 and 3.3 points | right |
| Answer-F1 above the first paragraph by 36 to 44 points, with an interval that excludes zero | +41.8 [+40.2, +43.5] | right |
| Evidence-F1 above the first paragraph by 26 to 35 points, with an interval that excludes zero | +29.2 [+27.3, +31.0] | right |
| Check: the 291 questions of the sample are answered exactly as in the ten-paragraph sample run | the same requests, answers and scores | holds |
| Claude declines between 250 and 380 of the 2,593 questions | 308 (11.9%) | right |
| Claude declines 40% to 70% of the 271 unanswerable | 52.8% | right |
| Unusable replies below 1% | none | right |
| About 8,160,000 input tokens | 8,315,549, 1.9% more | wrong |
| 110 to 140 output tokens a question | 116, 47 of them thinking | right |
| The 2,302 sent cost $16.60 to $18.00 | $17.39 for the 2,302 questions, $17.38 for the 2,301 requests sent | right |
| The cost recorded with the run, $18.80 to $20.30 | $19.64 | right |
| The official evaluator gives the same numbers | the same, by type too | right |

**The input tokens.** The prediction did not say how close "about" is. Read as within 1%, it is wrong.
- The API's free count of 20 requests, scaled by length, put the 2,302 questions at 7,213,448 input tokens. They used 7,368,976, 2.2% more.
- The costs stayed within their ranges because the output was lower than estimated. The 2,302 questions used 264,854 output tokens, 5.7% fewer than the estimate, which took the mean of the stored responses.

#### What the numbers show

1. **The full run confirms the sample.** Answer-F1 of 50.7% and Evidence-F1 of 52.5% lie inside the sample's intervals, and the intervals are now 3.0 and 3.3 points wide instead of 7.9 and 10.3.
   - The weighting by train's groups had given 48.6% and 53.5%.
   - Evidence-F1 came out 1.0 point lower, in the direction the weighting expected. Answer-F1 came out 2.1 points higher, against it.
   - Both stay inside the weighted intervals.
2. **Claude adds 41.8 points of Answer-F1 and 29.2 of Evidence-F1 over citing the first paragraph.** Most of it comes from the 1,563 questions whose evidence the first paragraph's run had among its five paragraphs: 26.4 points of Answer-F1 and 16.9 of Evidence-F1.
   - There, Answer-F1 rose from 12.2% to 55.9%, and Evidence-F1 from 38.4% to 66.5%.
   - Reading the paragraphs and choosing among them is worth more than the order the reranker gives them.
3. **Ten paragraphs reach evidence the five missed.** Of the 529 questions whose evidence was not among the first five paragraphs, 254 have it at ranks 6 to 10 (counted before the run). On the 529, Evidence-F1 rose from 0 to 20.7%.
4. **Claude declines where the text gives no answer.** It declined:
   - 2.9% of the 1,817 answerable questions whose evidence was among the ten;
   - 16.7% of the 275 whose evidence was not;
   - 29.6% of the 223 without text evidence;
   - 52.8% of the 271 unanswerable ones.

   Declining the unanswerable ones adds 5.5 points to both differences. Still, it answers almost half of them.
5. **The sample's rates hold on all of train.** The declines in each group and the order of the types are the sample's, now on about nine times more questions. Yes/no questions score 81.7% on 398. Abstractive ones score 29.1% on 608 and stay the weakest.
6. **The cost is $0.0076 a question.** The run cost $19.64: $17.38 was paid now for the 2,301 requests, and $2.26 in the ten-paragraph sample run. A question takes 3,207 input tokens and 116 output tokens.

#### What the numbers do not show

- **How the setting does on dev and test.** Every setting was chosen on train. Dev confirms it once later, and test stays untouched until the end.
- **Whether a citation is right when the annotator chose another paragraph.** Most train questions have one annotation, so a paragraph the annotator did not choose scores 0 even when it supports the answer. Citations are reviewed by hand in week 7.
- **Whether the answers to unanswerable questions are mistakes.** Each was judged by one annotator. The reading on the sample found two such answers stated in the paragraph Claude cited (questions 9 and 26).
- **Why abstractive answers score low.** The records give scores by type, not causes. On the sample, the reading of 30 misses found right answers in other words to be the largest category. Those labels were made by Claude and are not yet reviewed by the author.
- **The 335 questions where the first paragraph scored higher.** They were not read.
- **How much the answers vary.** Each question was answered once. The repeat run on the sample measured the variation there.

**Consequence.** The setting of the answer step stays as chosen: Opus 5.5 on the reranker's first ten paragraphs, prompt v1, effort medium. The API will answer with it.

## Confirmation on dev (planned 2026-12-16, before the runs)

Every answer setting was chosen on train, and choosing among runs makes train numbers optimistic. Dev influenced no decision, and Claude had answered no dev question. The chosen setting runs once on all 1,005 dev questions, unchanged, after both floors. The runs check whether what train showed carries over: Claude's lead over the first paragraph, and refusals that follow the evidence. Plan and acceptance criteria: [issue #47](https://github.com/XiaO0o/evidencerag/issues/47).

| Dev experiment | Repeats | Compared with |
| --- | --- | --- |
| [`2026-12-16_dev-answers-refuse`](../experiments/2026-12-16_dev-answers-refuse/) | `2026-12-05_answers-refuse` | |
| [`2026-12-16_dev-answers-top-paragraph`](../experiments/2026-12-16_dev-answers-top-paragraph/) | `2026-12-05_answers-top-paragraph` | |
| [`2026-12-16_dev-answers-opus-v1-k10`](../experiments/2026-12-16_dev-answers-opus-v1-k10/) | `2026-12-11_answers-opus-v1-k10` | `2026-12-16_dev-answers-top-paragraph` |

### Decisions

1. **A dev answer experiment only repeats a train one.** It names in `confirms` the recorded train answer experiment it repeats, which must have run on all of train, not on a sample. `evaluate_answers.py` refuses it, and `generate_answers.py` refuses it before any estimate, if:
   - its answerer, bootstrap, `k` or `annotated_first` differ;
   - its contexts do not come from the dev retrieval run that confirms the train run's;
   - its `compare_with` does not name the dev run that repeats the train run's baseline.

   Train experiments run as before, and test stays refused.
2. **Contexts for dev are built and checked as those of train.** `build_contexts.py` runs the reranked fusion of [`2026-12-05_dev-rerank-qwen3`](../experiments/2026-12-05_dev-rerank-qwen3/) on every dev question and stores its first 20 paragraphs, after comparing them with that run's recorded per-question output. Any difference stops it.
3. **Both floors first, then one paid run, with a budget of $12.** The floors are free, and their dev scores show how much more the annotators of dev give. Claude's prediction was written after them and committed before anything was sent. The cost was estimated at the prices in the code, which were checked again on 2026-12-16 and had not changed, and nothing was sent until the author confirmed the estimate.
4. **The outcome of each metric, fixed before the runs**, follows the rule of the [retrieval confirmation](retrieval_notes.md#confirmation-on-dev-planned-2026-12-05-before-the-runs). Claude's score minus the first paragraph's, paired on the same questions, is confirmed when its 95% interval lies above zero, reversed when it lies below zero, and not resolved when it includes zero. `results.json` records it as `outcome_on_dev`.
5. **Refusals are reported with their intervals, and without a pass mark**, in every group: the 60 unanswerable questions, the 870 answerable ones by whether their evidence was given, and the 75 disputed ones, which train left out because it had only 7.
6. **Nothing is changed because of dev.** The setting stays whatever dev shows; a reversal would have been reported and its cause looked for on train. Dev scores are compared within dev only.
7. **Scores, refusals and the paired comparison by group only.** No dev answer is read. Reading the misses of dev goes with the error analysis, after the test run.

### Counted before the runs

From the dev annotations and contexts, with no API calls:
- 1,005 questions of 281 papers: 870 answerable, 60 that every annotator calls unanswerable, and 75 disputed.
- Annotators per question: one for 261, two for 729, three or more for 15. So 744 have two or more, against 82 of the 2,593 train questions. Each question is scored with its best annotator, so dev scores are not comparable with train scores.
- An annotator said unanswerable for 135 questions, and gave no text evidence for 241. One written answer contains the word "unanswerable". Every dev paper has paragraphs besides the abstract. The same counts on train give 278, 505, 3 written answers and 3 questions without paragraphs, as the train floors recorded.
- Where the evidence lies among the ten paragraphs Claude is given:

| Questions | Dev | Train |
| --- | --- | --- |
| Evidence ranked first | 328 (32.6%) | 723 (27.9%) |
| First evidence at ranks 2 to 10 | 419 (41.7%) | 1,094 (42.2%) |
| Evidence not among the ten | 76 (7.6%) | 275 (10.6%) |
| No text evidence | 47 (4.7%) | 223 (8.6%) |
| Unanswerable | 60 (6.0%) | 271 (10.5%) |
| Disputed | 75 (7.5%) | 7 (0.3%) |

Dev is easier for this setting. Its evidence is ranked first more often and missing from the ten less often, and fewer of its questions are unanswerable. It also has 75 disputed questions, where declining scores 1 on both metrics.

### Predictions, written before the runs

Also stored in each experiment's `config.json`. The floors' predictions were committed in `456de51`, Claude's in `5893c9b`, after the floors' results.

- **Declining**: Answer-F1 135 / 1,005 = 13.4%, plus at most a trace from the one written answer that contains the word. Evidence-F1 exactly 241 / 1,005 = 24.0%. Both are above train, because a question scores 1 when any of its annotators said unanswerable or gave no text evidence. Refuses every question: 100%, with the interval [100, 100], in every group.
- **First paragraph**: Answer-F1 between 8% and 14%, about 11%. Evidence-F1 between 25% and 32%: the first paragraph is annotated evidence for 344 questions (Hit@1 38.7% of the 888 scored), so at most 34.2%, and on train the floor reached 83% of the same bound, which gives 28.6%. Refuses nothing: 0%, with the interval [0, 0], in every group.
- **Claude**:
  - Answer-F1 between 51% and 60%, about 55.4%, and Evidence-F1 between 54% and 63%, about 58.3%, each with a 95% interval 4 to 7 points wide.
  - Weighting the train run's scores in each group of the table above by the dev shares, with 10% to 40% of the disputed questions declined, gives 52.7% to 53.7% Answer-F1 and 56.6% to 57.6% Evidence-F1.
  - The best annotator adds 2.2 and 1.2 points. The dev floor scored 9.8% more Answer-F1 and 1.8% more Evidence-F1 than its train groups weighted the same way. That lift was scaled by how much the best of two annotators lifts Claude's train run against the floor's, on the 82 train questions with two: 12.2% against 24.3% for Answer-F1, 12.8% against 9.1% for Evidence-F1.
  - Against the first paragraph, Answer-F1 higher by 40 to 49 points and Evidence-F1 by 25 to 34: confirmed on both metrics.
  - Declines 75 to 140 of the 1,005 questions: 40% to 75% of the 60 unanswerable, 4% to 8% of the 870 answerable, and 10% to 40% of the 75 disputed.
  - Unusable replies below 1%.
  - About 3,237,000 input tokens and 110 to 140 output tokens a question: $7.40 to $8.10, $7.65 estimated.
- **All three**: the official evaluator gives the same Answer-F1 and Evidence-F1.

### Checks of the confirmation itself

- Unit tests accept an unchanged confirmation, and refuse each change in turn: another effort, another bootstrap seed, five paragraphs instead of ten, the annotated paragraphs first, contexts from the train retrieval, a comparison with the train floor, and the train split. Only a recorded run on all of train can be confirmed.
- A test applies the check to every recorded dev answer experiment. Another checks that each dev comparison records the outcome its intervals give.
- On dev, every refusal group has a share with an interval.
- Tests: 447 before this task, 465 after, with 18 new.

### Results (run 2026-12-16)

The contexts were built first, from commit `a9a9fb9`. The reranked fusion ran on all 1,005 dev questions in 17.1 minutes (1,022 ms per question), and its first 10 paragraphs equal the recorded dev ranking on all 888 scored questions.

The floors ran from `456de51`, the commit of their configs and predictions. Claude's config and prediction were committed in `5893c9b`, after the floors' records. The estimate, $7.65 for 1,005 requests, was within the budget of $12. Once the author had confirmed it, the requests went out as one batch, which finished in about 3 minutes (measured by hand, not recorded), and all 1,005 succeeded. The run was scored from `5893c9b`. Every run was reproduced with `--verify`, and the official evaluator gave the same numbers for all three, by type too. No reply was unusable.

**A mistake found while scoring.** The comparison by group stopped with "the stored predictions do not give the recorded comparison: outcome_on_dev: present on one side only".
- Commit `a9a9fb9` had added the outcome on dev to `evaluate_answers.py` only. `compare_answer_groups.py`, which rebuilds the recorded comparison from the stored predictions to check them, built it without the outcome.
- No dev answer run with a `compare_with` existed before, so no test reached that path.
- **The fix.** Commit `47a097f` builds the recorded comparison in one function, `answer_scoring.recorded_comparison`, for both scripts. One new test checks the function, and another checks the outcome recorded in every dev comparison against its intervals.
- At the fix, `--verify` reproduces the records written at `5893c9b` unchanged, and those of the full train run, the ten-paragraph sample run and the dev floor. The train run's comparison by group is rebuilt unchanged.

| Run | Questions | Answer-F1 | Evidence-F1 | Declined | Output tokens a question (thinking) | Cost |
| --- | --- | --- | --- | --- | --- | --- |
| Opus 5.5, ten paragraphs | 1,005 | 54.0% [51.5, 56.5] | 59.8% [57.1, 62.7] | 112 | 119 (48) | $7.62 |
| First paragraph, cited | 1,005 | 10.8% [10.0, 11.7] | 28.7% [25.8, 31.9] | 0 | | |
| Declines every question | 1,005 | 13.5% [11.4, 15.7] | 24.0% [20.9, 27.1] | 1,005 | | |

Against the first paragraph on the same questions:
- Answer-F1 is higher by 43.2 points [+40.6, +45.8], and Evidence-F1 by 31.1 [+28.2, +34.1]. Both are confirmed.
- Answer-F1 is higher on 822 questions, lower on 119 and the same on 64.
- The first paragraph answered all 112 questions Claude declined.

The same difference within the groups of the first paragraph's run, which are defined by its five paragraphs:

| Questions | Count | Answer-F1 | Evidence-F1 | Adds to the difference (Answer / Evidence) |
| --- | --- | --- | --- | --- |
| Evidence among the five | 649 | 14.2 → 55.3, +41.1 [+38.2, +44.1] | 42.8 → 70.5, +27.7 [+23.9, +31.3] | +26.5 / +17.9 |
| Evidence not among the five | 174 | 6.5 → 41.6, +35.2 [+29.4, +41.0] | 0.0 → 28.5, +28.5 [+23.3, +34.0] | +6.1 / +4.9 |
| No text evidence | 47 | 3.6 → 44.0, +40.4 [+27.2, +54.2] | 0.0 → 23.4, +23.4 [+11.4, +34.9] | +1.9 / +1.1 |
| Unanswerable | 60 | 0.0 → 61.7, +61.7 [+48.4, +74.5] | 0.0 → 61.7, +61.7 [+48.4, +74.5] | +3.7 / +3.7 |
| Disputed | 75 | 4.7 → 71.5, +66.8 [+57.0, +76.7] | 14.7 → 61.6, +46.8 [+36.3, +57.9] | +5.0 / +3.5 |

Declines and Answer-F1 by type, with question counts in parentheses:

| | Dev | Train |
| --- | --- | --- |
| Declined, unanswerable | 61.7% [48.4, 74.5] (60) | 52.8% [46.9, 59.0] (271) |
| Declined, answerable | 6.1% [4.5, 7.6] (870) | 7.1% [6.1, 8.3] (2,315) |
| of which the evidence was among the ten | 3.9% [2.6, 5.3] (747) | 2.9% (1,817) |
| of which it was not | 15.8% [8.5, 24.0] (76) | 16.7% (275) |
| of which there is no text evidence | 25.5% [13.6, 36.7] (47) | 29.6% (223) |
| Declined, disputed | 29.3% [19.2, 40.3] (75) | left out (7) |
| Answer-F1, extractive | 54.1% (544) | 50.9% (1,316) |
| Answer-F1, abstractive | 35.3% (259) | 29.1% (608) |
| Answer-F1, yes/no | 83.1% (118) | 81.7% (398) |
| Answer-F1, unanswerable | 70.2% (84) | 52.8% (271) |

The floors on dev, by type of the best reference:

| Answerer | Extractive | Abstractive | Yes/no | Unanswerable |
| --- | --- | --- | --- | --- |
| Declines every question | 0.1% (517) | 0.0% (252) | 0.0% (101) | 100% (135) |
| First paragraph | 14.0% (563) | 12.1% (246) | 0.0% (114) | 0.0% (82) |

#### Predictions against results

All twenty right.

| Prediction | Result | |
| --- | --- | --- |
| Declining: Answer-F1 135 / 1,005 = 13.4%, plus at most a trace from the one written answer that contains the word | 13.5%: the 135 questions, plus 0.7 of a question from that answer | right |
| Declining: Evidence-F1 exactly 241 / 1,005 = 24.0% | exactly 241 / 1,005 | right |
| Declining refuses every question, [100, 100] in every group | all of them, [100, 100] in every group | right |
| First paragraph: Answer-F1 between 8% and 14%, about 11% | 10.8% | right |
| First paragraph: Evidence-F1 between 25% and 32%, about 28.6% | 28.7% | right |
| First paragraph refuses nothing, [0, 0] in every group | nothing | right |
| Claude: Answer-F1 between 51% and 60%, about 55.4% | 54.0% [51.5, 56.5] | right |
| Claude: Evidence-F1 between 54% and 63%, about 58.3% | 59.8% [57.1, 62.7] | right |
| Each 95% interval 4 to 7 points wide | 5.0 and 5.5 points | right |
| Answer-F1 above the first paragraph by 40 to 49 points, confirmed | +43.2 [+40.6, +45.8], confirmed | right |
| Evidence-F1 above the first paragraph by 25 to 34 points, confirmed | +31.1 [+28.2, +34.1], confirmed | right |
| Claude declines 75 to 140 of the 1,005 questions | 112 (11.1%) | right |
| 40% to 75% of the 60 unanswerable | 61.7% | right |
| 4% to 8% of the 870 answerable | 6.1% | right |
| 10% to 40% of the 75 disputed | 29.3% | right |
| Unusable replies below 1% | none | right |
| About 3,237,000 input tokens | 3,211,377, 0.8% fewer | right |
| 110 to 140 output tokens a question | 119, 48 of them thinking | right |
| $7.40 to $8.10, $7.65 estimated | $7.62 | right |
| The official evaluator gives the same numbers for all three | the same, by type too | right |

#### What the numbers show

1. **The setting's lead carries over.** On questions that influenced no decision, Claude is above the first paragraph by 43.2 points of Answer-F1 and 31.1 of Evidence-F1, against 41.8 and 29.2 on train, and both are confirmed. Every prediction held, the floors' included.
2. **The lead comes from the same place.** The 649 questions whose evidence was among the floor's five paragraphs give most of it: 26.5 points of Answer-F1 and 17.9 of Evidence-F1, against 26.4 and 16.9 from the corresponding 1,563 on train.
3. **Refusals follow the evidence on dev too.** Claude declines 3.9% of the answerable questions whose evidence it was given, 15.8% of those whose evidence was not among the ten, 25.5% of those without text evidence, and 61.7% of the unanswerable ones. Each train rate lies inside the dev interval of its group. It still answers 23 of the 60 unanswerable questions.
4. **The disputed questions weigh more than on train**: 75 on dev, 7 on train. Claude declines 29.3% of them and scores 71.5% Answer-F1 on them, since declining matches the annotator who said unanswerable and an answer can match another.
5. **The levels moved as counted.** Declining scores exactly what the dev annotations imply, and the first paragraph lands 0.1 point from the expected 28.6% Evidence-F1. Claude's Answer-F1 came in 1.4 points below the centre of its prediction, and its Evidence-F1 1.5 points above.
6. **The cost is $0.0076 a question, as on train.** The run cost $7.62, with 3,195 input and 119 output tokens a question.

#### What the numbers do not show

- **The final quality of the system.** These numbers influenced no choice, but they count the best of up to three annotators. The final figures come from one run on test.
- **Whether the setting is the best one.** Dev confirms that the setting chosen on train keeps its lead over the floor; it compares no other setting.
- **Whether a citation is right when the annotators chose another paragraph.** Dev's second annotators make this rarer than on train, not impossible. Citations are reviewed by hand later in week 7.
- **What the misses look like on dev, or why Claude answered 23 unanswerable questions.** No dev answer was read. The misses of dev are read with the error analysis after the test run.
- **How much the answers vary.** Each question was answered once.

**Consequence.** The setting stays as chosen, and the API keeps answering with it. Dev has now been used once for answers: a dev run of another answer setting would no longer be a fresh look, and its record would have to say so.

## Prompt v2 (planned 2026-12-16, before the runs)

The setting confirmed on dev misses about half of each metric. One new prompt, v2, was tried against v1 with everything else unchanged. It was chosen or not on train, by a rule fixed before the run, and confirmed once on dev only if chosen, by a second rule that also decides which prompt the run on test uses. Plan and acceptance criteria: [issue #49](https://github.com/XiaO0o/evidencerag/issues/49).

| Experiment | Split | Compared with |
| --- | --- | --- |
| [`2026-12-16_answers-opus-v2-k10`](../experiments/2026-12-16_answers-opus-v2-k10/) | train | `2026-12-11_answers-opus-v1-k10` |
| [`2026-12-16_dev-answers-opus-v2-k10`](../experiments/2026-12-16_dev-answers-opus-v2-k10/) | dev, confirming the train run | `2026-12-16_dev-answers-opus-v1-k10` |

### Where v1 loses its points

Measured by hand on the stored predictions of the full train run, not recorded. Points of the overall score, the mean over all 2,593 questions:

| Where | Questions | Answer-F1 missed | Evidence-F1 missed |
| --- | --- | --- | --- |
| Evidence among the ten, answered | 1,764 | 29.7 | 23.7 |
| Evidence not among the ten | 275 | 7.4 | 10.6 |
| Evidence only in figures or tables | 223 | 5.1 | 6.1 |
| Unanswerable, answered | 128 | 4.9 | 4.9 |
| Evidence among the ten, declined | 53 | 2.0 | 2.0 |
| The rest: 143 unanswerable declined, 7 disputed | 150 | 0.2 | 0.1 |
| All | 2,593 | 49.3 | 47.5 |

Also measured by hand:
- **Extractive answers** (1,281 answered) are about as long as their references, 16.7 words against 14.9, but only 53.9% of their words are in the reference, and 62.5% of the reference's words are in them. **Abstractive answers** (506) are longer than theirs: 20.1 words against 14.6. Trimming every answer to its best part, which needs the reference, would add at most 9.5 points of Answer-F1.
- **Citations are balanced**: 1.75 paragraphs an answer against the annotators' 1.77, with precision 57.1% and recall 64.2%.
- **Changing the stored answers without a model does not help.** Cutting yes/no answers to their first word loses 0.13 points of Answer-F1, and keeping only one or two citations loses 0.6 to 2.8 of Evidence-F1.
- **Yes/no questions.** 175 answerable ones have the reference "No", and 78 of these have no text evidence: the annotators answered no because the paper does not mention the thing asked about. v1 scores 83.4% Answer-F1 on the 175.

### Reading 30 misses (labelled 2026-12-16)

Before v2 was written, 30 misses of the full train run were drawn with seed 0 and read with `scripts/sample_answer_errors.py`. The records are in the v1 run's folder: [`answer_errors.md`](../experiments/2026-12-11_answers-opus-v1-k10/answer_errors.md) and `answer_error_labels.json`. A miss is a question with Answer-F1 below 0.5, disputed ones left out: 1,365 of the 2,593. Each got the one category nearest its cause, from the categories of the first reading. The labels were made by Claude and are not yet reviewed by the author.

| Category | Misses | Share of the 1,365 [95% interval] |
| --- | --- | --- |
| right but too long | 10 | 33% [17, 50] |
| evidence not given | 9 | 30% [17, 47] |
| reference questionable | 5 | 17% [3, 33] |
| right in other words | 4 | 13% [3, 27] |
| answered the unanswerable | 2 | 7% [0, 17] |
| declined with evidence given; wrong yes/no; wrong with evidence given | 0 each | 0% [0, 10] |

- **Too long** is the largest category: answers that hold the reference but add a description, sizes in parentheses, or a further item.
- **Remarks on the paragraphs.** Six answers, under three categories, say what the paragraphs do not name or give. Two of them list the names the paragraphs give and add such a remark. With the names alone they would have scored 0.75 and 0.8, instead of 0.30 and 0.19 (questions 17 and 21).
- **Unanswerable questions.** Six of the misses are questions every annotator called unanswerable, all answered by Claude. In four, a paragraph given states the answer, so the reference is questionable. In the other two, Claude inferred a "No" that no paragraph states, or answered around a figure the paper does not give.
- **Scoring.** In one miss, Claude cited an annotated paragraph and scored no Evidence-F1 for it, because the annotator's evidence text differs from the paragraph by whitespace (question 3).

### Decisions

1. **v2 is v1 with three changes, each aimed at what the reading found.** Every other line of v1, the yes/no rule and the rules for citations included, is kept, in v1's order.
   - **Length and wording.** Only the words that answer, in the words of the paragraph that states them, usually a few words. No restated question, and no explanation, example or detail the question does not ask for. A question that asks for several things gets a list of those the paragraphs state.
   - **No remarks** on what the paragraphs do not name or give.
   - **Declining, outside yes/no questions.** A paragraph that only suggests an answer, or from which one would have to be inferred, does not state it. Yes/no questions keep v1's rules, because so many of their "No" references rest on what the paper does not mention.
2. **v1 is never changed.** A test fixes its text by its digest, and the records made with it reproduce unchanged; another fixes v2's. A third checks that v2 differs from v1 in exactly these rules.
3. **A pilot of 20 questions first**, sent one at a time at standard prices, to check the format of the replies. The full run reuses its responses, so those questions are not sent twice. Then the other 2,572 requests go as one batch.
4. **The rule for choosing, fixed before the train run.** v2 is chosen if the paired 95% interval of at least one metric lies above zero and neither lies below zero. Otherwise v1 stays.
5. **If v2 is chosen, one dev run**, the confirmation of the v2 train run, compared with the v1 dev run.
   - **The rule for the run on test, fixed before the train run.** Test uses v2 only if each metric whose interval lay above zero on train is confirmed on dev, and neither metric is reversed. Otherwise test uses v1.
   - Dev is no longer a fresh look for answers: the v1 dev results were known when v2 was designed, though no dev answer was read.
6. **Money.** The API credit was $41.33 on 2026-12-16. Every paid run is estimated, and confirmed by the author, before anything is sent. The round stops if a run would leave less than $12 for the run on test. For the same reason, v2 was not first run on the sample of 291 questions.

**Changed from the issue's plan.** The issue listed the three changes as the wording of extractive answers, short other answers, and declining. The reading made length and wording one change, added the rule against remarks, and kept yes/no questions out of the rule for declining.

### Prediction for the train run, written before the run

Also stored in its `config.json`.

- Against v1 on the same 2,593 questions: Answer-F1 higher by 0.5 to 5 points, about 2.5, with a paired interval above zero. Evidence-F1 between 1 point lower and 2 points higher, about 0.5, with an interval not below zero. Each interval 1.5 to 3.5 points wide. v2 is then chosen.
- Answer-F1 rises most on extractive questions, and yes/no questions stay within 2 points of 81.7%.
- Answered replies have 6 to 11 words on average, and cite 1.5 to 1.8 paragraphs.
- Claude declines 330 to 450 questions: 55% to 70% of the 271 unanswerable, and 7.5% to 12% of the 2,315 answerable.
- Unusable replies below 1%, and none among the 20 of the pilot.
- About 8,526,000 input tokens, and 95 to 125 output tokens a question. The batch costs $19.30 to $20.20 and the pilot about $0.30: $19.60 to $20.50 in all, within the budget of $22.
- The official evaluator gives the same Answer-F1 and Evidence-F1.

### Results on train (run 2026-12-16)

Run from commit `5cdfca1`, after prompt v2 (`6e36d3e`), and then its config and prediction (`5cdfca1`), were committed. The 20 replies of the pilot were all usable, for $0.31. The other 2,572 requests went out as one batch, which finished in about 5 minutes (measured by hand, not recorded), and all succeeded. The run was reproduced with `--verify`, and the official evaluator gave the same numbers, by type too. No reply was unusable; 2 answers cite no paragraph, against none with v1.

| Prompt | Answer-F1 | Evidence-F1 | Declined | Words an answer | Paragraphs cited | Output tokens a question (thinking) | Cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v2 | 53.6% [52.0, 55.2] | 52.5% [50.9, 54.3] | 322 | 10.2 | 1.62 | 117 (59) | $20.50 |
| v1 | 50.7% [49.2, 52.2] | 52.5% [50.9, 54.2] | 308 | 15.0 | 1.75 | 116 (47) | $19.64 |

Against v1 on the same questions:
- Answer-F1 is higher by 2.8 points [+2.0, +3.7], and Evidence-F1 by 0.0 [−0.7, +0.7]. **By the rule, v2 is chosen.**
- Answer-F1 is higher on 756 questions, lower on 543 and the same on 1,294.
- 49 questions are declined by v2 only, and 35 by v1 only.

Within the groups of the v1 run, defined by its ten paragraphs:

| Questions | Count | Answer-F1 | Evidence-F1 | Adds to the difference (Answer / Evidence) |
| --- | --- | --- | --- | --- |
| Evidence among the ten | 1,817 | 54.7 → 58.2, +3.5 [+2.5, +4.5] | 63.2 → 63.3, +0.1 [−0.6, +0.8] | +2.5 / +0.1 |
| Evidence not among the ten | 275 | 30.3 → 31.4, +1.2 [−0.8, +3.5] | 0.0 → 0.0, +0.0 [+0.0, +0.0] | +0.1 / +0.0 |
| No text evidence | 223 | 41.1 → 43.7, +2.6 [−0.6, +6.2] | 29.6 → 28.7, −0.9 [−4.7, +2.3] | +0.2 / −0.1 |
| Unanswerable | 271 | 52.8 → 53.1, +0.4 [−3.3, +3.7] | 52.8 → 53.1, +0.4 [−3.3, +3.7] | +0.0 / +0.0 |
| Disputed | 7 | 43.2 → 43.6, +0.4 [−7.2, +8.5] | 59.8 → 59.8, +0.0 [+0.0, +0.0] | +0.0 / +0.0 |

Declines and Answer-F1 by type, with question counts in parentheses:

| | v2 | v1 |
| --- | --- | --- |
| Declined, unanswerable | 53.1% [47.6, 59.5] (271) | 52.8% [46.9, 59.0] (271) |
| Declined, answerable | 7.7% [6.6, 8.9] (2,315) | 7.1% [6.1, 8.3] (2,315) |
| of which the evidence was among the ten | 3.5% (1,817) | 2.9% (1,817) |
| of which it was not | 18.5% (275) | 16.7% (275) |
| of which there is no text evidence | 28.3% (223) | 29.6% (223) |
| Answer-F1, extractive | 56.1% (1,317) | 50.9% (1,316) |
| Answer-F1, abstractive | 28.5% (607) | 29.1% (608) |
| Answer-F1, yes/no | 84.0% (398) | 81.7% (398) |
| Answer-F1, unanswerable | 53.1% (271) | 52.8% (271) |

#### Predictions against results

Eleven of sixteen right.

| Prediction | Result | |
| --- | --- | --- |
| Answer-F1 higher by 0.5 to 5 points, about 2.5, interval above zero | +2.8 [+2.0, +3.7] | right |
| Evidence-F1 between −1 and +2 points, about 0.5, interval not below zero | +0.0 [−0.7, +0.7] | right |
| Each interval 1.5 to 3.5 points wide | 1.75 and 1.41 | wrong |
| v2 is chosen by the rule | chosen | right |
| Answer-F1 rises most on extractive questions | +5.2, the most of any type | right |
| Yes/no questions within 2 points of 81.7% | 84.0% | wrong |
| Answered replies have 6 to 11 words on average | 10.2 | right |
| They cite 1.5 to 1.8 paragraphs | 1.62 | right |
| Claude declines 330 to 450 questions | 322 | wrong |
| 55% to 70% of the 271 unanswerable | 53.1% | wrong |
| 7.5% to 12% of the 2,315 answerable | 7.7% | right |
| Unusable replies below 1%, none in the pilot | none | right |
| About 8,526,000 input tokens | 8,660,418, 1.6% more | wrong |
| 95 to 125 output tokens a question | 117, 59 of them thinking | right |
| The batch $19.30 to $20.20, the pilot about $0.30, $19.60 to $20.50 in all | $20.19, $0.31, $20.50 | right |
| The official evaluator gives the same numbers | the same, by type too | right |

- **The cost.** The responses cost $20.4967. The record's $20.5028 counts twice the one response that two questions share, as in the v1 run.
- **The input tokens.** As for the v1 run, "about" read as within 1% makes this wrong: counting 20 requests put the input at 3,289 tokens a request, and the run used 3,340.
- **The declines.** The stricter rule for declining changed little: 14 more declines in all, and 0.3 points more of the unanswerable questions, where the predictions expected far more.

### Prediction for dev, written before the run

Also stored in its `config.json`, committed in `50a5f13`, after the train results.

- Weighting v2's train differences in each group by the dev groups gives Answer-F1 +2.9 and Evidence-F1 +0.1.
- So, against the v1 dev run: Answer-F1 higher by 1.5 to 4.5 points, about 2.9, with an interval 2 to 4 points wide above zero, so confirmed. Evidence-F1 between 1.5 points lower and 1.5 points higher, about 0, with an interval that includes zero, so not resolved, and not reversed. Test then uses v2.
- Answer-F1 55.5% to 58.5%, and Evidence-F1 58.3% to 61.3%. Answer-F1 rises most on extractive questions. Answered replies have 9 to 12 words on average, and cite 1.5 to 1.75 paragraphs.
- Claude declines 100 to 135 of the 1,005 questions: 50% to 75% of the 60 unanswerable, 5% to 8% of the 870 answerable, and 20% to 40% of the 75 disputed.
- Unusable replies below 1%. About 3,371,000 input tokens, and 105 to 130 output tokens a question: $7.60 to $8.20, $7.92 estimated, within the budget of $9. The official evaluator gives the same Answer-F1 and Evidence-F1.

### Results on dev (run 2026-12-16)

Run from commit `50a5f13`. The 1,005 requests went out as one batch, which finished in about 7 minutes (measured by hand, not recorded), and all succeeded. The run was reproduced with `--verify`, and the official evaluator gave the same numbers, by type too. No reply was unusable.

| Prompt | Answer-F1 | Evidence-F1 | Declined | Words an answer | Paragraphs cited | Output tokens a question (thinking) | Cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v2 | 59.6% [57.1, 62.1] | 58.7% [56.0, 61.4] | 119 | 10.0 | 1.60 | 119 (61) | $7.89 |
| v1 | 54.0% [51.5, 56.5] | 59.8% [57.1, 62.7] | 112 | 15.5 | 1.75 | 119 (48) | $7.62 |

Against v1 on the same questions:
- Answer-F1 is higher by 5.6 points [+4.2, +7.0]: **confirmed**.
- Evidence-F1 is lower by 1.2 points [−2.3, −0.0]: **reversed**. The upper end of its interval is −0.03 points.
- Answer-F1 is higher on 367 questions, lower on 197 and the same on 441. 22 questions are declined by v2 only, and 15 by v1 only.

**By the rule fixed before the train run, test uses v1**: Answer-F1 is confirmed, but Evidence-F1 is reversed.

Within the groups of the v1 dev run:

| Questions | Count | Answer-F1 | Evidence-F1 | Adds to the difference (Answer / Evidence) |
| --- | --- | --- | --- | --- |
| Evidence among the ten | 747 | 54.2 → 61.0, +6.8 [+5.2, +8.4] | 67.6 → 67.3, −0.4 [−1.7, +1.0] | +5.0 / −0.3 |
| Evidence not among the ten | 76 | 35.1 → 36.7, +1.5 [−3.4, +7.0] | 2.6 → 1.3, −1.3 [−4.2, +0.0] | +0.1 / −0.1 |
| No text evidence | 47 | 44.0 → 51.0, +7.0 [−2.0, +16.6] | 23.4 → 17.0, −6.4 [−17.0, +4.4] | +0.3 / −0.3 |
| Unanswerable | 60 | 61.7 → 56.7, −5.0 [−11.1, +0.0] | 61.7 → 56.7, −5.0 [−11.1, +0.0] | −0.3 / −0.3 |
| Disputed | 75 | 71.5 → 76.7, +5.2 [+0.0, +9.9] | 61.6 → 58.6, −3.0 [−8.7, +2.2] | +0.4 / −0.2 |

Declines and Answer-F1 by type, with question counts in parentheses:

| | v2 | v1 |
| --- | --- | --- |
| Declined, unanswerable | 56.7% [43.3, 69.6] (60) | 61.7% [48.4, 74.5] (60) |
| Declined, answerable | 7.5% [5.8, 9.2] (870) | 6.1% [4.5, 7.6] (870) |
| of which the evidence was among the ten | 5.1% [3.5, 6.7] (747) | 3.9% [2.6, 5.3] (747) |
| of which it was not | 22.4% [13.1, 31.6] (76) | 15.8% [8.5, 24.0] (76) |
| of which there is no text evidence | 21.3% [9.5, 32.7] (47) | 25.5% [13.6, 36.7] (47) |
| Declined, disputed | 26.7% [16.9, 37.0] (75) | 29.3% [19.2, 40.3] (75) |
| Answer-F1, extractive | 62.7% (567) | 54.1% (544) |
| Answer-F1, abstractive | 35.9% (235) | 35.3% (259) |
| Answer-F1, yes/no | 87.5% (120) | 83.1% (118) |
| Answer-F1, unanswerable | 65.1% (83) | 70.2% (84) |

#### Predictions against results

Fifteen of nineteen right.

| Prediction | Result | |
| --- | --- | --- |
| Answer-F1 higher by 1.5 to 4.5 points, about 2.9 | +5.6 | wrong |
| Its interval 2 to 4 points wide, above zero: confirmed | 2.8 points wide, [+4.2, +7.0]: confirmed | right |
| Evidence-F1 between −1.5 and +1.5 points, about 0 | −1.2 | right |
| Its interval includes zero: not resolved, not reversed | [−2.3, −0.0]: reversed | wrong |
| Test then uses v2 | test uses v1 | wrong |
| Answer-F1 55.5% to 58.5% | 59.6% | wrong |
| Evidence-F1 58.3% to 61.3% | 58.7% | right |
| Answer-F1 rises most on extractive questions | +8.6, the most of any type | right |
| Answered replies have 9 to 12 words on average | 10.0 | right |
| They cite 1.5 to 1.75 paragraphs | 1.60 | right |
| Claude declines 100 to 135 questions | 119 | right |
| 50% to 75% of the 60 unanswerable | 56.7% | right |
| 5% to 8% of the 870 answerable | 7.5% | right |
| 20% to 40% of the 75 disputed | 26.7% | right |
| Unusable replies below 1% | none | right |
| About 3,371,000 input tokens | 3,345,042, 0.8% fewer | right |
| 105 to 130 output tokens a question | 119, 61 of them thinking | right |
| $7.60 to $8.20, $7.92 estimated | $7.89 | right |
| The official evaluator gives the same numbers | the same, by type too | right |

#### What the numbers show

1. **Shorter answers raise Answer-F1, on both splits.** Answers fell from 15.0 to 10.2 words on train, and from 15.5 to 10.0 on dev. Answer-F1 rose by 2.8 points on train and 5.6 on dev. Most of the gain is on the questions whose evidence was among the ten paragraphs (+3.5 and +6.8 there), and on extractive questions (+5.2 and +8.6).
2. **The stricter declining did little.** Declines rose from 308 to 322 on train and from 112 to 119 on dev. On dev, v2 declined fewer of the 60 unanswerable questions than v1 did (34 against 37). Most unanswerable misses in the reading were questionable references, which a rule for declining should not change.
3. **Evidence-F1 fell on dev by little, but in every group.** The −1.2 points come from small losses in all five groups, −0.1 to −0.3 points each, none resolved on its own. v2 cites fewer paragraphs, 1.60 against 1.75 on dev and 1.62 against 1.75 on train. On train the same change left Evidence-F1 unchanged; dev, where most questions have two annotators, may reward a second citation more. That is a guess: no dev answer was read.
4. **The rules did their job.** The rule fixed before the train run chose v2, and the second rule keeps v1 for test, although v2's gain in Answer-F1 was larger on dev than on train. Moving to v2 now would be a choice made on dev.
5. **The cost.** $20.50 on train and $7.89 on dev, $0.0079 and $0.0078 a question, against $0.0076 with v1: v2's longer prompt adds 133 input tokens a question on train.

#### What the numbers do not show

- **Whether v2's shorter answers are better answers.** Answer-F1 rewards the reference's words. A shorter reply matches more of them, but the reading found references that are themselves questionable.
- **Why Evidence-F1 fell on dev.** No dev answer was read; fewer citations are one possible reason.
- **Whether a prompt with v2's answers and v1's citations would keep both.** It would need another run on train and on dev, and dev would be even less of a fresh look. The API credit left does not cover it before the run on test.
- **How much the comparison varies between runs.** Each prompt answered each question once.

**Consequence.** Prompt v1 stays the setting of the answer step: the run on test uses it, and so does the API. Dev has now been used twice for answers. v2's records stay, and [findings.md](findings.md#answers) reports it as tried and not adopted.

## Final run on test (planned 2026-12-17, before the runs)

The held-out test split is used once, for the final figures of the answer setting chosen on train and confirmed on dev: Claude Opus 5.5 with prompt v1 on the first ten paragraphs of the reranked fusion, effort medium. The two floors run with it, as on dev. The retrieval of the same run is in [retrieval_notes.md](retrieval_notes.md#final-run-on-test-planned-2026-12-17-before-the-run). Plan and acceptance criteria: [issue #51](https://github.com/XiaO0o/evidencerag/issues/51).

| Test experiment | Repeats | Compared with |
| --- | --- | --- |
| [`2026-12-17_test-answers-refuse`](../experiments/2026-12-17_test-answers-refuse/) | `2026-12-16_dev-answers-refuse` | |
| [`2026-12-17_test-answers-top-paragraph`](../experiments/2026-12-17_test-answers-top-paragraph/) | `2026-12-16_dev-answers-top-paragraph` | |
| [`2026-12-17_test-answers-opus-v1-k10`](../experiments/2026-12-17_test-answers-opus-v1-k10/) | `2026-12-16_dev-answers-opus-v1-k10` | `2026-12-17_test-answers-top-paragraph` |

### Decisions

1. **The setting and its two floors, each once.** The floors need no model and choose nothing: they are the reference points that the setting's scores are read against, and the first paragraph is what the setting is compared with, as on train and dev. No other answer setting runs on test, prompt v2 included.
2. **Each run is checked to be the final one.** A test answer config names in `confirms` the recorded dev experiment it repeats. `evaluate_answers.py` refuses it, and `generate_answers.py` refuses it before any estimate, if:
   - that dev experiment does not itself repeat a train run unchanged;
   - the answerer, `k`, `annotated_first` or bootstrap differ;
   - its contexts do not come from the test retrieval run that repeats the dev one's;
   - its `compare_with` does not name the test run that repeats the dev one's baseline;
   - another recorded test experiment repeats the same dev experiment (`answer_runs.final_run_problems`).
3. **Predictions before test is processed.** All four test configs, with their predictions, were committed in `4723451`, before anything about test was computed beyond the three counts read in week 1.
4. **One paid run, with a budget of $12.** The API credit was about $12.94 by computation. The author checked it in the Console and confirmed the estimate before anything was sent.

### Predictions, written before the runs

Also stored in each experiment's `config.json`. Test has 2.45 annotations a question, against 1.76 on dev and 1.03 on train, and every score takes the best annotator. How much a second annotator lifts each score was measured by hand on dev, on the 729 questions with two annotators.

| Run | On dev, first annotator alone → the best | Lift from the second annotator on dev |
| --- | --- | --- |
| Declining | 9.5% → 13.5% Answer-F1; 18.1% → 24.0% Evidence-F1 | +5.1 and +7.8 points |
| First paragraph | 8.4% → 10.8%; 23.8% → 28.7% | +3.2 and +6.9 points |
| Claude, prompt v1 | 46.2% → 54.0%; 51.7% → 59.8% | +10.1 and +10.9 points |

- **Declining**: Answer-F1 between 13% and 20%, about 16%, and Evidence-F1 between 23% and 32%, about 27%. Refuses everything, [100, 100] in every group.
- **First paragraph**: Answer-F1 between 9% and 15%, about 12%, and Evidence-F1 between 26% and 36%, about 31%. Refuses only the questions of a paper without paragraphs besides its abstract, at most a few.
- **Claude**:
  - Answer-F1 between 54% and 63%, about 58.5%, and Evidence-F1 between 58% and 68%, about 63%, each with a 95% interval 3.5 to 6 points wide.
  - Against the first paragraph, Answer-F1 higher by 41 to 50 points and Evidence-F1 by 27 to 37, with paired intervals above zero.
  - Declines 9% to 14% of the questions. Unusable replies below 1%.
  - $10.50 to $11.60, about $11.00, within the budget of $12.
- **All three**: the official evaluator gives the same Answer-F1 and Evidence-F1.

### Results (run 2026-12-17)

The floors ran from commit `4723451`, after the test contexts were built and checked. The estimate for Claude was $10.81 for 1,450 requests: two of the 1,451 questions make the same request. Once the author had confirmed it, the requests went out as one batch, which finished in about 4 minutes (measured by hand, not recorded), and all succeeded. The run was scored from `747aa87`, after the floors' records were committed. Every run was reproduced with `--verify`, and the official evaluator gave the same numbers for all three, by type too. No reply was unusable.

| Run | Answer-F1 | Evidence-F1 | Declined | Output tokens a question (thinking) | Cost |
| --- | --- | --- | --- | --- | --- |
| Claude, prompt v1 | 60.6% [58.8, 62.4] | 65.3% [63.2, 67.4] | 171 (11.8%) | 111 (44) | $10.76 |
| First paragraph, cited | 12.3% [11.4, 13.1] | 36.8% [34.2, 39.0] | 0 | | |
| Declines every question | 16.7% [14.6, 19.0] | 29.2% [26.6, 31.9] | 1,451 | | |

Declining scores what the test annotations imply: Answer-F1 is 243 / 1,451, the questions with an annotator who said unanswerable, and Evidence-F1 424 / 1,451, those with an annotator who gave no text evidence.

Against the first paragraph on the same questions:
- Answer-F1 is higher by 48.3 points [+46.3, +50.4], and Evidence-F1 by 28.5 [+26.0, +31.2].
- Answer-F1 is higher on 1,238 questions, lower on 143 and the same on 70.
- The first paragraph answered all 171 questions Claude declined.

Within the groups of the first paragraph's run, defined by its five paragraphs:

| Questions | Count | Answer-F1 | Evidence-F1 | Adds to the difference (Answer / Evidence) |
| --- | --- | --- | --- | --- |
| Evidence among the five | 978 | 15.5 → 63.4, +47.9 [+45.6, +50.4] | 50.4 → 72.9, +22.4 [+19.1, +25.7] | +32.3 / +15.1 |
| Evidence not among the five | 186 | 6.4 → 42.0, +35.6 [+30.4, +40.9] | 0.0 → 33.6, +33.6 [+27.7, +39.4] | +4.6 / +4.3 |
| No text evidence | 44 | 5.3 → 41.6, +36.3 [+22.2, +51.1] | 0.0 → 22.7, +22.7 [+11.1, +36.4] | +1.1 / +0.7 |
| Unanswerable | 79 | 0.0 → 69.6, +69.6 [+60.5, +78.8] | 0.0 → 69.6, +69.6 [+60.5, +78.8] | +3.8 / +3.8 |
| Disputed | 164 | 7.6 → 65.8, +58.3 [+51.8, +64.5] | 24.6 → 65.4, +40.8 [+33.1, +48.5] | +6.6 / +4.6 |

Declines and Answer-F1 by type, with question counts in parentheses:

| | Test | Dev | Train |
| --- | --- | --- | --- |
| Declined, unanswerable | 69.6% [60.5, 78.8] (79) | 61.7% [48.4, 74.5] (60) | 52.8% [46.9, 59.0] (271) |
| Declined, answerable | 6.0% [4.8, 7.3] (1,208) | 6.1% [4.5, 7.6] (870) | 7.1% [6.1, 8.3] (2,315) |
| of which the evidence was among the ten | 3.9% [2.8, 5.1] (1,087) | 3.9% [2.6, 5.3] (747) | 2.9% (1,817) |
| of which it was not | 26.0% [16.2, 35.6] (77) | 15.8% [8.5, 24.0] (76) | 16.7% (275) |
| of which there is no text evidence | 22.7% [11.1, 36.4] (44) | 25.5% [13.6, 36.7] (47) | 29.6% (223) |
| Declined, disputed | 26.8% [20.5, 33.3] (164) | 29.3% [19.2, 40.3] (75) | left out (7) |
| Answer-F1, extractive | 61.1% (780) | 54.1% (544) | 50.9% (1,316) |
| Answer-F1, abstractive | 35.7% (330) | 35.3% (259) | 29.1% (608) |
| Answer-F1, yes/no | 88.6% (210) | 83.1% (118) | 81.7% (398) |
| Answer-F1, unanswerable | 75.6% (131) | 70.2% (84) | 52.8% (271) |

#### Predictions against results

Sixteen of seventeen right.

| Prediction | Result | |
| --- | --- | --- |
| Declining: Answer-F1 between 13% and 20%, about 16% | 16.7% | right |
| Declining: Evidence-F1 between 23% and 32%, about 27% | 29.2% | right |
| Declining refuses everything, [100, 100] in every group | [100, 100] in every group | right |
| Declining: the official evaluator gives the same numbers | the same, by type too | right |
| First paragraph: Answer-F1 between 9% and 15%, about 12% | 12.3% | right |
| First paragraph: Evidence-F1 between 26% and 36%, about 31% | 36.8% | wrong, by 0.8 points |
| First paragraph refuses at most a few questions | none | right |
| First paragraph: the official evaluator gives the same numbers | the same, by type too | right |
| Claude: Answer-F1 between 54% and 63%, about 58.5% | 60.6% [58.8, 62.4] | right |
| Claude: Evidence-F1 between 58% and 68%, about 63% | 65.3% [63.2, 67.4] | right |
| Each interval 3.5 to 6 points wide | 3.6 and 4.3 points | right |
| Answer-F1 above the first paragraph by 41 to 50 points, interval above zero | +48.3 [+46.3, +50.4] | right |
| Evidence-F1 above the first paragraph by 27 to 37 points, interval above zero | +28.5 [+26.0, +31.2] | right |
| Claude declines 9% to 14% of the questions | 11.8% | right |
| Unusable replies below 1% | none | right |
| $10.50 to $11.60, about $11.00 | $10.76 | right |
| Claude: the official evaluator gives the same numbers | the same, by type too | right |

With the seven predictions of the retrieval run, 22 of 24 were right; both misses lie less than a point above the predicted range.

#### What the numbers show

1. **The final answer figures.** On questions that influenced no decision, the setting chosen on train scores 60.6% Answer-F1 and 65.3% Evidence-F1, and declines 11.8% of the questions.
2. **Its lead over the first paragraph holds on all three splits**: 48.3 points of Answer-F1 on test, against 43.2 on dev and 41.8 on train, and 28.5 points of Evidence-F1, against 31.1 and 29.2. As on train and dev, most of it comes from the questions whose evidence the first paragraph's run had among its five paragraphs (+32.3 and +15.1 of it).
3. **Refusals follow the evidence on test too.** Claude declines 3.9% of the answerable questions whose evidence it was given, as on dev, 26.0% of those whose evidence was not among the ten, and 69.6% of the 79 unanswerable ones.
4. **Scores rise with the number of annotators, as predicted.** Test has the most annotators a question, and every score is higher there than on dev, the floors' included. The second annotators lift the first paragraph's Evidence-F1 a little more than predicted.
5. **The cost is $0.0074 a question** at batch prices, $10.76 in all, with 3,153 input and 111 output tokens a question.

#### What the numbers do not show

- **Whether the citations are right when the annotators chose other paragraphs.** The review of citations by hand comes in the next task.
- **What the misses look like on test.** No test answer was read before the scores were recorded; the error analysis follows.
- **How test compares with dev or train.** The splits differ in their number of annotators and in their papers, and the best annotator counts, so only orderings and paired differences carry over.
- **How much the answers vary.** Each question was answered once.

**Consequence.** These are the final figures of the project's configuration. Test has been used once for answers and once for retrieval, and no setting will be changed because of it.

## Review by hand of the final run (planned 2026-12-17, before the reading)

The metrics judge an answer only against the annotators. Evidence-F1 counts a cited paragraph as wrong whenever no annotator marked it, even if it states the answer, and Answer-F1 gives a right answer in other words a low score. Two readings of the final run on test check what the metrics cannot: the author's review of a sample of citations and answers, and a reading of a sample of misses. Plan and acceptance criteria: [issue #53](https://github.com/XiaO0o/evidencerag/issues/53). Records, in [`2026-12-17_test-answers-opus-v1-k10`](../experiments/2026-12-17_test-answers-opus-v1-k10/): [`citation_review.md`](../experiments/2026-12-17_test-answers-opus-v1-k10/citation_review.md) with `citation_labels.json`, and [`answer_errors.md`](../experiments/2026-12-17_test-answers-opus-v1-k10/answer_errors.md) with `answer_error_labels.json`.

### Decisions

1. **The author reviews 40 answered test questions**, drawn with seed 0 from the 1,280 that Claude answered (`scripts/sample_citations.py`).
   - The reading file shows the question, Claude's answer and the text of each cited paragraph. The abstract and the annotators' answers are folded away, and no score and no mark of the annotated paragraphs is shown, so that neither steers the judgment.
   - Each citation is labelled S if it supports the answer, P if it supports part of it or only suggests it, and N if it does not. The answer is labelled R if it is right by the paper, P if it is partly right, and W if it is wrong.
   - The author writes one line a question. The script checks the lines against the sample and counts them.
2. **Claude labels 30 misses of the test run, and the author reviews every label.** The misses are drawn with seed 0 and labelled with the categories of the earlier readings (`scripts/sample_answer_errors.py`). A label the author changes takes the author's category, and keeps Claude's in `claude_category`.
3. **Intervals** resample the 40 answers, each with its citations, which were judged together, and the 30 labelled misses, as in the earlier readings. A label never given has as upper end the exact one-sided 95% bound for finding none.
4. **Free, and nothing changes because of it.** No API call, and no setting is chosen on test.

### The review of citations and answers (labelled by the author, 2026-12-18)

The 40 answers cite 64 paragraphs: 22 answers cite one paragraph, 13 cite two, and 5 cite three or more.

| Citations | Count | Share [95% interval] |
| --- | --- | --- |
| S, supports the answer | 31 | 48% [34, 64] |
| P, supports part of it, or only suggests it | 32 | 50% [34, 64] |
| N, does not support it | 1 | 2% [0, 5] |

| Answers, judged by the paper | Count | Share [95% interval] |
| --- | --- | --- |
| R, right | 32 | 80% [68, 92] |
| P, partly right | 7 | 18% [8, 30] |
| W, wrong | 1 | 2% [0, 8] |

Against the metrics:
- 8 of the 31 citations labelled S cite a paragraph that no annotator gave as evidence. Evidence-F1 counts each of them as wrong.
- 11 of the 32 answers labelled R score Answer-F1 below 0.5.

Most P labels are parts of a whole: 29 of the 32 are in answers that cite two or more paragraphs, and the author's notes on several of these say which part of the answer each paragraph gives. The other 3 are single citations that only suggest the answer. By the author's note, the one citation labelled N describes aggregation only. Of the 7 partly right answers, the notes mostly name items the answer leaves out. The one wrong answer gives a vocabulary size where the question asks for the length of a dataset.

### The misses on test (labelled by Claude 2026-12-17, reviewed by the author 2026-12-18)

A miss is a question with Answer-F1 below 0.5, the 164 disputed questions left out: 519 of the 1,451 test questions, 72 declined and 447 answered. All 30 drawn are answerable questions.

| Category | Claude's labels | Reviewed by the author | Share of the 519 misses [95% interval] |
| --- | --- | --- | --- |
| evidence not given | 10 | 14 | 47% [27, 63] |
| right but too long | 9 | 7 | 23% [10, 37] |
| reference questionable | 1 | 6 | 20% [7, 37] |
| right in other words | 7 | 2 | 7% [0, 17] |
| wrong yes/no | 3 | 1 | 3% [0, 10] |
| answered the unanswerable; declined with evidence given; wrong with evidence given | 0 each | 0 each | 0% [0, 10] |

- **The author kept 20 of Claude's labels and changed 10** (questions 7, 8, 11, 12, 19, 21, 23, 24, 25 and 30). For 7 of the 10, the author chose the category that Claude's note had named as a near alternative.
- **Nine of the changes moved a label away from the reply**, from right in other words, right but too long or wrong yes/no, to evidence not given or reference questionable. The tenth moved from evidence not given to reference questionable.
- **One miss is Claude's own mistake** (question 26): it answered no where the references say yes, although a paragraph it cited supports yes.
- **One citation of an annotated paragraph scored no Evidence-F1**, because the annotator's evidence text differs from the paragraph by whitespace (question 27), as in the reading of train.

In the [reading of 30 misses of the full train run](#reading-30-misses-labelled-2026-12-16), whose labels are Claude's and not reviewed, evidence not given was 30% of the misses, right but too long 33% and right in other words 13%. The readers differ, and the intervals are wide, so the comparison does not show a change between the splits.

### What the numbers show

1. **Claude's citations nearly always support its answers**: 63 of the 64 cited paragraphs support the answer at least in part, judged by the author against the paper. 29 of them support one part of an answer that rests on several paragraphs.
2. **Most answers are right by the paper**: 32 of the 40, with 7 partly right and 1 wrong.
3. **The metrics understate both.** 8 of the 31 fully supporting citations were never marked by an annotator, and 11 of the 32 right answers score Answer-F1 below 0.5.
4. **Most misses come before the answer is written.** Of the 30 misses, 14 lack the evidence among the paragraphs given, some because it is only in a table, and 6 have questionable references. 9 are answers that the metric scores low although the reviewed label calls them right, 7 for added detail and 2 for other words, and 1 is a wrong yes/no.

### What the numbers do not show

- **An independent judgment.** The citations and answers were judged by the author alone, and the misses by Claude, then the author. No second reader checked either, and S against P, or R against P, can be close calls.
- **Precise shares.** With 40 answers and 30 misses, the intervals of the larger shares are 22 to 36 points wide.
- **The declined questions.** The review of citations draws only answered questions.
- **The misses of dev, and the older labels.** The misses of dev were not read. The 30 labels of the [first reading](#reading-the-misses-of-the-first-experiment-planned-2026-12-06-before-reading), the 30 of the reading before prompt v2 and the 40 labels of the retrieval disagreements are still Claude's, not reviewed by the author.

**Consequence.** By the author's judgment, the citations and answers of the final run are mostly right, and the metrics understate them. The final figures stay as recorded, and the README reports the review beside them.

## Serving answers: `POST /ask` (planned 2026-12-13, before the code)

The API answers a question about one paper with the setting kept on train. Plan and acceptance criteria: [issue #37](https://github.com/XiaO0o/evidencerag/issues/37). The service is `src/evidencerag/ask.py`, without a web framework; `src/evidencerag/api.py` is the FastAPI app, and `scripts/serve.py` starts it. Usage: [docs/usage.md](usage.md#api).

### Decisions

1. **One setting, read from the records.** The server is started with a recorded answer experiment, here [`2026-12-11_answers-opus-v1-k10`](../experiments/2026-12-11_answers-opus-v1-k10/).
   - Its config gives the contexts (the retrieval experiment and k = 10) and the answerer (model, effort, prompt, `max_tokens`). The retrieval experiment's config gives every retrieval parameter.
   - No setting is written a second time, so the API answers exactly as the evaluated setting does.
   - Only a Claude answerer is served, and not with `annotated_first`: a new question has no annotations to move to the top.
2. **Papers: the 1,169 of train and dev.** The test split is not loaded.
3. **The question is used as given.** Counted before the code: 34 train questions begin or end with a space, and stripping it would change their requests. A question that is empty or over 1,000 characters is refused; the longest train question has 171.
4. **Stored responses first.** The experiments' responses (`data/responses/`) are looked up first, then the API's own (`data/responses-ask/`). The same question about the same paper makes the same request, so a train question asked word for word gets its recorded answer, at no cost.
5. **Paying.**
   - A new request is sent directly, at standard prices, and its response is stored under `data/responses-ask/`, apart from the experiments' responses.
   - At the full train run's mean of 3,207 input and 116 output tokens, a question costs about $0.015, twice the batch price that run paid.
   - Each server process has a budget, `--budget-usd`, $1 by default. A new request is refused once the process has spent the budget, so the last one sent can go over it by its own cost. Stored responses are still answered.
   - `--offline` never calls the Claude API.
6. **Errors.** 404 for an unknown paper; 422 for an empty or too long question, or a malformed body; 502 when the Claude API fails; 503 when the response is not stored and the server is offline or has spent its budget. A refusal and an unusable reply are answers (200), told apart by `outcome`.
7. **One question at a time, on this computer only.** Both Qwen3 models are loaded once at startup and shared, so questions are answered one after the other. The server listens on 127.0.0.1, without authentication.
8. **Tests without the models or the SDK.** The service and the app are tested with a stand-in retriever and a stand-in Claude. CI installs `.[dev,api]`, still without PyTorch.
   - Changed while writing the code: the test dependency is `httpx2`, not `httpx` as planned. FastAPI's test client (Starlette 1.10) uses `httpx2`, and warns that `httpx` is deprecated.

### Checks

- **Unit tests.** 38 new tests of the service and the app, without network access, the SDK or PyTorch.
- **Offline, against the record** (run from commit `2165ee1`, with the papers and vectors read from files, and recorded in `ask_check.json` in commit `7146aae`; the file now holds the same check run later, [on PostgreSQL](#checks-run-2026-12-13-from-commit-56cf868), then [with the query log](#checks-run-2026-12-14), then [with the web page's titles and questions](#checks-run-2026-12-15), then [before Docker](#checks-in-docker-run-2026-12-15)). 20 questions of the full train run, drawn with seed 0, were asked word for word through the app, with the Claude API off and a budget of $0:
  - all 20 were answered with status 200;
  - for all 20, the ten paragraphs equal the stored contexts, and the request, answer, citations and outcome equal those recorded with the run;
  - all 20 came from stored responses, at no cost; 19 were answered and 1 declined;
  - retrieval took 1.00 s a question on average, and reading the stored response 0.0002 s.
- **Live, two new questions** ([`ask_live_check.json`](../experiments/2026-12-11_answers-opus-v1-k10/ask_live_check.json), run from commit `2165ee1`, prices checked 2026-12-06). Both were written for the check, about papers of train, and neither is a QASPER question of its paper. Each was asked twice, within a budget of $0.10. Expected before the run, as written in `scripts/check_ask.py`: the first is answered in its paper, the second is not.

| Paper | Question | First time, sent | Input / output tokens | Cost | Second time |
| --- | --- | --- | --- | --- | --- |
| 1909.00694 | Which two encoders do the authors compare? | answered, citing `1909.00694:s13:p000` | 2,360 / 42 | $0.0103 | from storage, $0, the same reply |
| 2003.07723 | Which GPU was used to train the models? | declined, citing nothing | 3,039 / 29 | $0.0127 | from storage, $0, the same reply |

Both came out as expected:
- the two requests cost $0.0230 in all;
- both responses were stored under `data/responses-ask/`, not under `data/responses/`;
- both cost less than $0.015: fewer input tokens than the full run's mean, short replies, and no thinking tokens (the full run averaged 47).

### What the checks do not show

- **How well new questions are answered.** Two questions check the path through the API; they are not an evaluation. The quality figures are those of the full train run, on QASPER's questions.
- **Dev.** Its papers are served, but no answer on dev has been scored yet.
- **Speed under load.** Questions are answered one at a time. Retrieval takes about 1 s even when the response is stored, because the request, and with it the key of the stored response, is built from the retrieved paragraphs.

### Limitations

- No authentication and no streaming; the server listens on this computer only.
- The budget belongs to one server process. It starts again at $0 when the server restarts, and the last request sent can go over it by its own cost.
- An error of the Anthropic SDK that is not an API error gives a 500. (Since the query log, every error of the SDK gives a 502, and online the server does not start without credentials: [below](#query-log-and-error-handling-planned-2026-12-14-before-the-code).)
- Run again, the live check sends nothing, since both responses are now stored, and its new record says so. The record of the paid run is the one committed in `7146aae`.
- The API's stored responses quote paper text, so they are not committed.


## Serving from PostgreSQL with pgvector (planned 2026-12-13, before the code)

The API reads the papers and their paragraph vectors from PostgreSQL with the pgvector extension, instead of files, and pgvector computes the dense scores. The results must not change. Plan and acceptance criteria: [issue #39](https://github.com/XiaO0o/evidencerag/issues/39). The database module is `src/evidencerag/database.py` and its schema `src/evidencerag/schema.sql`; `scripts/load_db.py` loads the database and `scripts/check_db.py` checks it. Usage: [docs/usage.md](usage.md#api).

### Decisions

1. **What the database holds.** Only what serving needs:
   - the papers of train and dev;
   - their paragraphs, with their position in the paper, a mark for the abstract and the hash of the text;
   - the paragraph vectors of the served setting's embedding store, loaded from `data/embeddings/` without embedding again.

   Test is not loaded. Annotations, recorded experiments, contexts and stored responses stay as files, and the recorded experiments still read files, so they reproduce unchanged.
2. **PostgreSQL 18 with pgvector 1.0.0.** On this computer from Homebrew, whose pgvector 1.0.0 is built for PostgreSQL 18 and 19; 19.0 had just come out. In CI, from the container `pgvector/pgvector:1.0.0-pg18`. The connection comes from `DATABASE_URL`, by default the local server; no password is set or stored, CI included.
3. **pgvector computes the dense scores.** The negative inner product (`<#>`) of the question's vector with each paragraph's, in SQL; the vectors have unit length, so the inner product is the cosine similarity. A question searches only its own paper, about 52 units on average, so pgvector scans them exactly. No approximate index (HNSW, IVFFlat) is built; the index on the paper and position is enough.
   - Changed while writing the code: the scores come from SQL, but the ordering stays in the Python code that ranks the files' scores, by score with ties in the paper's order. That is the order an `ORDER BY` on the score and then the position would give, and the files and the database share one path.
4. **BM25 stays in Python**, over the paragraphs read from the database: PostgreSQL's full-text ranking is not BM25.
5. **Loading.**
   - Each split is loaded in one transaction, after checking that the vectors were built from this corpus file, one for every paragraph, each from its current text.
   - The checksums of the files are recorded with the load. The same files again change nothing; other files are not loaded over them.
6. **Floating point.** pgvector and numpy add the 1,024 products of a score in a different order, so near-equal scores can swap. The rule set before the checks: any ranking that differs from the record is explained before merging.
   - How a difference counts as explained was written into `check_db.py` after a first run on a scratch database had shown four, and before the recorded run. The question is ranked again with numpy, from the files, for the same question vector. If numpy gives the record, the difference comes from pgvector's arithmetic. Any other difference fails the check.
7. **The API.** At startup it checks that train and dev are loaded and that the vectors of the setting's store are there, before the models are loaded. It keeps a pool of at most two connections.
8. **Tests.** Unit tests need no database. Eleven tests need one: ten run on a made-up corpus with vectors of 1,024 dimensions, and one asks the server for a database that does not exist. They run in CI against the pgvector container, and on this computer when `EVIDENCERAG_TEST_DATABASE_URL` names a database whose name ends in `_test`. Without it they are skipped, except in CI, where they fail.

### Checks (run 2026-12-13, from commit `56cf868`)

All are free; the Claude API is not called. Train and dev were loaded from the same commit. Records: [`db_check.json`](../experiments/2026-12-11_answers-opus-v1-k10/db_check.json) and [`ask_check.json`](../experiments/2026-12-11_answers-opus-v1-k10/ask_check.json); the API check was run again from commit `05150cf`, with the query log ([below](#checks-run-2026-12-14)), from `8ec7210`, with the web page's titles and questions ([further below](#checks-run-2026-12-15)), and from `eef1610`, before Docker ([further below](#checks-in-docker-run-2026-12-15)).

- **The load.** Train has 888 papers and 47,770 paragraphs, dev 281 and 13,547. Every paragraph's fields, position, abstract mark and text hash, and every vector, equal the files. The loads record the files' checksums.
- **The rankings, without the reranker.** Every recorded experiment whose retriever is part of the served one ranked its questions again from the database. The first ten of each are compared with the record:

| Recorded experiment | Questions | Equal to the record | Different, explained by pgvector's arithmetic |
| --- | --- | --- | --- |
| [`2026-11-17_bm25-combined`](../experiments/2026-11-17_bm25-combined/) (train) | 2,098 | 2,098 | 0 |
| [`2026-11-17_dense-qwen3`](../experiments/2026-11-17_dense-qwen3/) (train) | 2,098 | 2,096 | 2 |
| [`2026-11-21_fusion-rrf`](../experiments/2026-11-21_fusion-rrf/) (train) | 2,098 | 2,097 | 1 |
| [`2026-12-05_dev-bm25-combined`](../experiments/2026-12-05_dev-bm25-combined/) (dev) | 888 | 888 | 0 |
| [`2026-12-05_dev-dense-qwen3`](../experiments/2026-12-05_dev-dense-qwen3/) (dev) | 888 | 888 | 0 |
| [`2026-12-05_dev-fusion-rrf`](../experiments/2026-12-05_dev-fusion-rrf/) (dev) | 888 | 888 | 0 |

- **The reranker's input.** For 2,592 of the 2,593 train questions, the first 20 fused paragraphs from the database are the 20 of the stored contexts, which the reranker only reorders. The other one is explained by pgvector's arithmetic, and after reranking the ten paragraphs given to Claude are the stored ones.
- **pgvector against numpy, for the same question vectors.**
  - Scores differ by at most 1.3 × 10⁻⁶ on train and 1.4 × 10⁻⁶ on dev.
  - The full rankings, over all of a paper's paragraphs, differ for 56 train questions and 14 dev questions. Apart from the two above, only below the first ten.
- **The API on the database.** The offline check of `POST /ask` answers its 20 questions exactly as recorded, as it did with the files. Retrieval took 1.01 s a question on average (1.00 s with the files).

The four differences:

1. **Dense retrieval**, question `4c7ac51a…` of paper 1910.02339.
   - Three paragraphs, `s24:p004`, `s24:p009` and `s24:p019`, have scores within 2 × 10⁻⁷ of one another by either method, about 0.4679322.
   - pgvector puts `s24:p009` 3 × 10⁻⁸ above the other two, so it takes rank 9, and `s24:p019` drops out of the first ten.
2. **Dense retrieval**, question `62afbf8b…` of paper 1908.02322.
   - At ranks 10 and 11, `s07:p001` scores 0.506763458 and `s03:p004` 0.506763101 with numpy, 3.6 × 10⁻⁷ apart.
   - pgvector gives 0.506763160 and 0.506763399, the other way round.
3. **Fusion**, question `94ec0e20…` of paper 1907.04152. Rank 10 is `s11:p000` in the record and `s00:p008` from the database. The fused ranks follow the dense ranks beneath them, and numpy gives the record.
4. **The reranker's input**, question `5cb3d696…` of paper 1909.00153. `s04:p000` (stored contexts) and `s06:p001` (database) change places across rank 20. After reranking, the ten paragraphs given to Claude are the stored ones.

### What the checks do not show

- **The reranked order of every question.** For all 2,593 train questions, only the set of paragraphs the reranker receives was compared. The reranker ran only for the one whose set differs. The whole path, reranker and Claude included, ran for the 20 questions of the offline API check.
- **The reranker's input on dev.** No contexts are stored for dev; its dense and fusion rankings are compared above.
- **Search across papers.** A question searches one paper. Searching the whole corpus would need an approximate index, and its own checks.

### Limitations

- **Not bit for bit the files.** 4 of the 8,565 compared rankings that use dense scores differ from the record, each by a near-tie. A train question asked word for word may therefore, rarely, get other paragraphs than in the full run, and then make a request that is not stored.
- **Loaded before serving.** The API stops at startup if the database cannot be reached or does not hold train and dev. If the database goes away while the API runs, a question gets a 500. Error handling is the next task. (Since the query log, a question gets a 503 after a wait of at most 5 s, and once the database is back, questions are answered again without restarting the server, though not always at once: [below](#query-log-and-error-handling-planned-2026-12-14-before-the-code), and [in Docker](#checks-in-docker-run-2026-12-15).)
- **The database is local.** No password is set; the server trusts connections from this computer.


## Query log and error handling (planned 2026-12-14, before the code)

The API logs every question in PostgreSQL, and answers every failure with a fitting status code and a JSON reason, without long waits and without stopping. The answers do not change. Plan and acceptance criteria: [issue #41](https://github.com/XiaO0o/evidencerag/issues/41). The log is the `queries` table of `src/evidencerag/schema.sql`, which `src/evidencerag/api.py` writes through `database.QueryLog`. Usage: [docs/usage.md](usage.md#api).

Measured before the code (issue #41): with the database stopped under a running server, a question got a plain-text 500 at once, the next one after the pool's default wait of 30 s, and once the database was back, questions were answered again without a restart. Of the Anthropic SDK's errors, only those of the API were caught, and nothing kept the questions asked.

### Decisions

1. **The log is a table of the same database.** One row per `POST /ask`, whatever its status: 200, 404, 422 (a malformed body included), 500, 502 and 503. A row holds:
   - the time, and the paper ID and question as sent;
   - the status, the outcome and the error's detail;
   - the experiment, the request key, whether the response was stored, and the cost;
   - the IDs of the paragraphs given to Claude and of those cited;
   - the retrieval, answer and total seconds;
   - the server's commit, and whether its code had uncommitted changes.

   A question that fails half way keeps what it reached: a 503 for a response that is not stored has its request key and the paragraphs given.
2. **No answer and no paper text in the log.** Answers can quote the paper; the request key finds the stored response. The questions asked are kept as sent, in the local database, which is not committed.
3. **The log never changes a reply.** A row that cannot be written prints a warning instead.
   - Changed while writing the code: the row is written after the reply is sent. The first outage check showed why: with the database down, a question waited 5 s for its reads, then 5 s more for its own row.
4. **A request waits at most 5 s for the database**, instead of the pool's default 30 s, then gets a 503 naming it. The pool checks a connection before handing it out and replaces broken ones, so once the database is back, the next question is answered without restarting the server. (Not always the next one, as the checks in Docker showed: once a question has found the database down, the pool tries to reconnect only after growing delays, [below](#checks-in-docker-run-2026-12-15).) The pool now holds up to four connections, not two: a question's reads, its row and `GET /health`.
5. **Every error has a JSON reason.**
   - Every error of the Anthropic SDK (`AnthropicError`) gives a 502. Each attempt waits at most 60 s, instead of the SDK's 10 minutes, and the SDK still tries twice more. The two live answers had taken 2.0 s and 1.1 s.
   - An unexpected exception gives a 500. Its traceback goes to the server's output, its row has status 500 and the exception's type, and the server keeps serving.
   - A database URL that cannot be read, or a database without the `queries` table, stops `serve.py` with one line. The line does not repeat the URL, which could hold a password.
   - Changed while writing the code: without credentials, the SDK (2.17) raises a `TypeError`, not one of its own errors, and only at the first new question. Online, the server now checks at startup that the SDK has credentials (a key, a token, or those of `ant auth login`), and does not start without them.
6. **`GET /health`** says whether the database answers, with the splits it holds, read just now, the number of papers, whether the server is offline, and its budget and spending. It gives 503 when the database does not answer.
7. **`scripts/load_db.py` creates the table.** Run again on a loaded database, it adds the table and leaves the loads as they are. The API checks at startup that the table exists, and creates no table itself.
8. **Tests.** 23 new tests (391 to 414), without network access, the SDK or PyTorch: each error's status and JSON reason, and the row logged for it; the trace of a question; the sender's timeout, retries and credentials; the log table; and the pool, with connections the server has closed (`pg_terminate_backend`). 15 of all the tests need a database; without one they are skipped, except in CI.

### Checks (run 2026-12-14)

All are free; the Claude API is not called. Record: [`ask_check.json`](../experiments/2026-12-11_answers-opus-v1-k10/ask_check.json), from commit `05150cf`; the file now holds the same check run again from `8ec7210` ([below](#checks-run-2026-12-15)), then from `eef1610` ([further below](#checks-in-docker-run-2026-12-15)).

- **The offline check, with the log.** The 20 questions were answered exactly as recorded, at no cost, with 1.01 s of retrieval a question. Each has exactly one row in the log, queries 29 to 48, and each row says what its reply said: status, outcome, request key, whether the response was stored, cost, and the paragraphs given and cited.
- **The table added to the loaded database** (from commit `300f81e`; `05150cf` changed only when a row is written). Without it, `serve.py` stopped with one line: run `scripts/load_db.py` again to add it. Run again, `load_db.py` created the table, and the loads of train and dev stayed as loaded from `56cf868`.
- **A database outage** (from commit `05150cf`), on a scratch PostgreSQL stopped and started again under a server running offline. While it was stopped, questions and `GET /health` got 503 after the 5 s wait, naming the database. Once it was started again, questions were answered, without restarting the server. Of the two questions asked while it was down, one row was written, as the database came back within its wait; a warning was printed for the other. The times are in the pull request.
- **Without credentials** (from commit `05150cf`), online, `serve.py` stopped with one line, before loading the models.

### What the checks do not show

- **Many questions at once.** Questions are still answered one at a time, and the log was not tried under load.
- **The paid path.** No new question was sent: the 502, the timeout and the retries were tested with a stand-in SDK only.
- **Long outages.** The outage lasted seconds. While the database is down, a row waits 5 s and is then lost, with a warning, so the log is not a complete record of an outage. (Longer ones, in Docker, showed that the first answers after an outage can wait: [below](#checks-in-docker-run-2026-12-15).)

### Limitations

- **The questions asked are kept as sent**, in the local database, and nothing prunes the log.
- **Rows can be lost** while the database is down; a warning is printed instead.
- **The budget still belongs to one server process**, and starts again at $0 when the server restarts. The logged costs would allow keeping it across restarts.
- **503 has two meanings**: a response that is not stored while the server is offline or out of budget, and a database that does not answer. The detail tells them apart.
- **`GET /health` can take 5 s** while the database is down, so a health check, such as Docker's in week 6, needs a longer timeout. (Docker's waits up to 15 s: [below](#docker-planned-2026-12-15-before-the-code).)


## Web page (planned 2026-12-14, before the code)

A web page, served by the API at `/`, asks about one paper: find it by title or ID, read its abstract, ask a question or pick one of its QASPER questions, and see the answer with the paragraphs it cites, or the refusal. The answers do not change. Plan and acceptance criteria: [issue #43](https://github.com/XiaO0o/evidencerag/issues/43). The page is in `src/evidencerag/web/`; `src/evidencerag/api.py` serves it and the endpoints it reads. Usage: [docs/usage.md](usage.md#web-page).

Counted before the code: train has 888 papers, all with a title, and 2,593 QASPER questions, 1 to 12 a paper (median 3). The full train run answered all of them, so their responses are stored. Dev has 281 papers, all with a title, and 1,005 questions, none with a stored response.

### Decisions

1. **One page, without a build step.** An HTML file, a style sheet and plain JavaScript, in the package, served by the same FastAPI app. The page reads JSON from the API, so there is still one API.
   - Changed after the walkthrough: the page and its files are served with `Cache-Control: no-cache` ([below](#checks-run-2026-12-15)).
2. **Minimal, after the manner of Apple's website**: the system font, generous white space, light grey surfaces, near-black text, one blue accent, rounded controls. Nothing of Apple's is used: no logo, font file, picture or text.
   - Changed at the author's request, during the checks of Docker (`80a1b65`): the footer stays at the bottom of the window when the page is shorter than the window.
3. **Nothing from another host, and text as text.** The page's Content-Security-Policy allows only its own files, and no inline script or style. Paper text, questions and answers are inserted as text, never as HTML, and are marked as English.
4. **Titles and questions in the database**, loaded by `scripts/load_db.py`:
   - each paper's title, from `papers-<split>.jsonl`, in a new column of `papers`;
   - a `questions` table with the QASPER questions of train, in the order of the annotations file: ID, paper and text, without answers or evidence.

   Run again on a loaded database, `load_db.py` adds only what is missing and changes no load. Titles or questions that differ from those loaded are refused, not loaded over them. The API checks at startup that both are there, and does not start without them.
5. **Two endpoints, not logged.** `GET /papers` gives each paper's ID, title, split and number of questions; `GET /papers/{paper_id}` gives a paper's title, split, abstract and questions, or 404. The query log stays for `POST /ask`.
   - Changed while writing the code: `GET /papers/{paper_id}` also gives the paper's other paragraphs, with their sections. The reply names the ten paragraphs given to Claude by ID only, and the page shows them with their text.
6. **QASPER's questions are sent as QASPER writes them**, spaces and spelling included: the request, and with it the stored response, depends on the exact text.
7. **What the page shows**:
   - a status line from `GET /health`: online or offline, and what has been spent of the budget;
   - a search box over the titles and IDs of the 1,169 papers;
   - the paper: title, ID, split and abstract;
   - for a train paper, its QASPER questions, each asked with one click; for a dev paper, a note that a new question is answered only online;
   - a question box with the API's limit of 1,000 characters;
   - the reply: the answer or the refusal, the cited paragraphs, the ten paragraphs given (folded), whether the response was stored, its cost and the time; or an error's reason.
8. **Appearance and language.**
   - Planned: the page follows the system's light or dark appearance.
   - Changed at the author's request, while writing the code: a button switches between light and dark, and two buttons between English and French. Until a choice is made, the page follows the system's appearance and the browser's language; the browser keeps the choice. Both are applied before the page is drawn, so it does not flash in the other appearance.
   - Every string of the page is in both languages, and numbers, costs and times are written as each language writes them. Paper text, questions, answers and the server's messages are not translated; the French page says that a server message is in English.
9. **Tests**, without a browser, the SDK or PyTorch: the two endpoints, the page and its files, the titles and questions loaded into the test database, an API that refuses a database without them, a page that loads nothing from another host and writes no HTML, the appearance and language set before the page is drawn, and every string in both languages. 13 new tests (414 to 427); 19 of all the tests need a database.

### Checks (run 2026-12-15)

All are free; the Claude API is not called. Record: [`ask_check.json`](../experiments/2026-12-11_answers-opus-v1-k10/ask_check.json), from commit `8ec7210`; the file now holds the same check run again from `eef1610`, before Docker ([below](#checks-in-docker-run-2026-12-15)).

- **The titles and questions added to the loaded database** (from commit `8ec7210`). Without them, `serve.py` stopped with one line, before loading the models: run `scripts/load_db.py` again to add them. Run again, `load_db.py` added the titles of the papers of train and dev and the questions of train, as many as counted before the code, and the loads of train and dev stayed as loaded from `56cf868`. Run once more, it changed nothing.
- **The offline check.** The 20 questions were answered exactly as recorded, at no cost, with 1.01 s of retrieval a question. Each has exactly one row in the log, queries 57 to 76, and each row says what its reply said.
- **A walkthrough in a browser**, on the real server, offline, from commit `8ec7210`:
  - a paper was found by title and another by the start of its ID, and one was opened by keyboard;
  - one of its QASPER questions was answered from its stored response, at no cost, with its citations and the ten paragraphs given;
  - a new question got the 503's reason, with a hint to pick one of the paper's questions;
  - a dev paper offered no questions and said why; an ID that is not loaded got the 404's reason;
  - in French and in light and dark, the page, the status line and a reply were shown in the chosen language and appearance, and both choices were kept after a reload; a reply already shown changed language with the page;
  - at the width of a desktop and of phones, nothing ran off the side;
  - the browser's console showed no error, other than those of the 503 and 404 asked for;
  - reading the papers wrote no row in the log.

  The screenshots show paper text, so they were shown to the author only. What each step showed is in the pull request.
- **Two fixes after the walkthrough**, checked again in the browser and committed unchanged (`838a08d` and `6cf68cc`):
  - At a phone's width, the French hint of the search box was cut off. In both languages the hint now names only how many papers there are, and a hint too long for a narrower screen ends in "…".
  - The page's files came without a caching rule, so the browser reused its copies without asking: after the hint was shortened, the page still showed the old one. The page and its files now tell the browser to check its copy before each use, and an unchanged file is answered with a short 304.

### What the checks do not show

- **Other browsers and real phones.** The walkthrough used one browser, based on Chromium, and phone widths were emulated in it. Safari, Firefox and phones were not tried.
- **Screen readers.** The page has labels, roles and a live region for the reply, but was not tried with a screen reader.
- **The French.** It was written by an AI assistant, and has not been reviewed by the author or by a French speaker.
- **A new question sent from the page.** The page ran offline, so nothing was sent to the Claude API.

### Limitations

- **QASPER's questions are offered for train only**: those of dev have no stored responses, and are not loaded.
- **The search reads titles and IDs**, not the papers' text or authors.
- **One question at a time**, as in the API: a question waits for the one before it.
- **The choices are kept in one browser**: there are no accounts.
- **The server's messages are in English**, on the French page too.
- **`HEAD` requests to `/` and `/health` get 405**: FastAPI answers only the methods declared, here `GET`, which is what browsers send.
- **No screenshot in the README**: it would show paper text.


## Docker (planned 2026-12-15, before the code)

One command, `docker compose up`, starts PostgreSQL with pgvector, loads it, and serves the API and the web page on this computer, offline by default. The answers must not change. Plan and acceptance criteria: [issue #45](https://github.com/XiaO0o/evidencerag/issues/45). The services are in `compose.yaml`, and `compose.online.yaml` starts the API online; the `Dockerfile` builds the image, with the libraries' versions in `docker/constraints.txt`. `scripts/compare_contexts.py` compares retrieval with the stored contexts. Usage: [docs/usage.md](usage.md#docker).

Found and measured before the code (issue #45):
- The retrieval experiments ran their models on `mps`, the Mac's GPU, which a container does not have.
- The name of the store of paragraph vectors includes the device they were built on, so setting the device to `cpu` in the config would look for vectors that do not exist. The question has to be encoded, and the reranker run, on the CPU, against the same paragraph vectors.
- Measured on this computer's CPU, that way, for 110 randomly drawn train questions: all 110 got exactly the stored first ten paragraphs, in the same order, with a median of 4.2 s of retrieval a question, against 1 s on `mps`. A container's CPU runs other math libraries than macOS, so this had to be checked again there.
- `data/` holds about 500 MB, and the two models take 2.2 GB at their recorded revisions.

### Decisions

1. **The services, from this computer's data.** `data/` is mounted into the containers, never copied into an image: it holds paper text and stored responses, which are not committed. A fresh clone still builds its data with the scripts of the README; without the stored responses, which came from paid runs, it can only answer online. Offline, the mount is read-only.
2. **Three services.**
   - `db`: `pgvector/pgvector:1.0.0-pg18`, the image CI uses, with its data in a named volume. Its port is not published, so only the project's containers reach it, and it trusts them: no password is set or stored.
   - `load`: runs `scripts/load_db.py` once the database is healthy, and exits. Loading the same files again changes nothing.
   - `api`: `scripts/serve.py`, offline, started once `load` has succeeded, and published on `127.0.0.1:8000` only, so the page and the API stay on this computer.
3. **The models' device, apart from the setting.** `serve.py`, `check_ask.py` and `compare_contexts.py` take `--device`: the retriever's models run there, while the setting's paragraph vectors, and so its stores, stay those recorded. By default the recorded device is used, so nothing changes outside Docker. The containers use `cpu`.
   - `GET /health`, the query log and the records say which devices ran the models. The log has a new column for them, which `load_db.py` adds to a loaded database; without it, the API does not start, and says why.
   - A record made with `--device` is named for it, such as `ask_check_cpu.json`, beside that of the recorded device.
4. **The image.** Python 3.14 (slim), PyTorch built for the CPU only, and every library at the version installed on this computer, which built the vectors and contexts (torch 2.15.0, sentence-transformers 6.3.0, transformers 5.23.0), pinned as constraints. It holds the code, the experiments' records and the two models at their recorded revisions, and Hugging Face is set offline, so a started container downloads nothing. No `data/`, no `.venv`, no `.git`, no tests or docs. It runs as a user without root rights.
   - Changed while writing the code: Python is pinned to 3.14.6, the version on this computer, rather than any 3.14.
5. **The commit.** The image records the commit it was built from, and whether its code files had uncommitted changes, in `src/evidencerag/build.json`, read from the build context while building; the image holds neither git nor `.git`. Without git, the query log and the records read the commit from that file.
6. **Offline by default.** Online, with `compose.online.yaml`, the API key comes from the shell's `ANTHROPIC_API_KEY`, never from a file in the repository, and compose does not start without it; the credentials of `ant auth login` are not available inside a container. `data/` is then mounted writable, for the responses of new questions. The budget works as before.
7. **Health checks.**
   - The API's: `GET /health` every 30 s, with a timeout of 15 s, above the 5 s it can take while the database is down, after a start period of 120 s for loading the models on the CPU. It sends `GET`, as `HEAD` gets 405.
   - The database's: `pg_isready`, over TCP, since while the image first sets up the database, it listens on a socket only.
   - Changed during the checks: `pg_isready` connects as `postgres`. As root, its user in the container and a role that does not exist, the check passed, but the database logged an error at every check, every 5 s.
8. **Tests, without Docker.** CI does not build the image, which would install PyTorch and download the models. The compose files and the Dockerfile are read as text: only this computer reaches the API, and nothing outside the project reaches the database; offline on the CPU by default; both compose files serve the same experiment; the key only from the shell; no data or secrets in the image, which runs offline and without root rights; the pinned versions. Other tests check that `--device` changes where the models run and not the stores, the commit read without `.git`, and the log's new column. 20 new tests (427 to 447), one of them added with the change of the database's health check.

### Checks in Docker (run 2026-12-15)

All are free; the Claude API is not called. On this computer (Apple silicon), with Docker Desktop 4.103.0, whose virtual machine had 18 CPUs and 7.7 GiB of memory, its defaults here. Records: [`ask_check_cpu.json`](../experiments/2026-12-11_answers-opus-v1-k10/ask_check_cpu.json) and [`contexts_comparison_cpu.json`](../experiments/2026-12-11_answers-opus-v1-k10/contexts_comparison_cpu.json), in containers of the image built from commit `7a0be8a`; [`ask_check.json`](../experiments/2026-12-11_answers-opus-v1-k10/ask_check.json) and [`contexts_comparison.json`](../experiments/2026-12-11_answers-opus-v1-k10/contexts_comparison.json), on this computer from commit `eef1610`.

- **Outside Docker, nothing changes** (on this computer, on `mps`, from commit `eef1610`):
  - the offline check answered its 20 questions exactly as recorded, at no cost, with 1.02 s of retrieval a question, and each has one row in the log, queries 80 to 99, which says what its reply said;
  - for the 291 train questions of the fixed sample (`experiments/samples/train-100-papers.json`), retrieval from the database gave exactly the stored first ten paragraphs, in the same order, with a median of 0.97 s a question.
- **From an empty volume**, `docker compose up` loaded train, dev, the titles and the questions from the same files as on this computer (the records name the same checksums), and the API became healthy, offline, with the models on the CPU. The first start waited until macOS let Docker read the repository's folder, which is on the Desktop.
- **The page**, in a browser at http://127.0.0.1:8000: the status line said offline; a paper was found, and one of its QASPER questions was answered from its stored response, at no cost, with its citation. The screenshot shows paper text, so it was shown to the author only.
- **The offline check on the CPU**, in a container, with the API stopped: all 20 questions were answered exactly as recorded, with the same paragraphs, request, answer, citations and outcome, from stored responses, at no cost. Each has one row in the log, queries 3 to 22, which says what its reply said. Retrieval took 7.07 s a question on average.
- **The 291 questions on the CPU**, in a container, with the API stopped:
  - 290 got the stored first ten paragraphs, in the same order;
  - none got the same paragraphs in another order;
  - 1 got other paragraphs, from rank 10 on: question `c1477a6c…` of paper 1910.09399.

  Retrieval took a median of 7.46 s a question. Read by hand, and not recorded: on `mps` the reranker gives the paragraph at rank 10 the same score as the next ones, so they keep the first stage's order, while on the container's CPU their scores are not quite equal, which reorders them; ranks 1 to 9 are the same. The scores are in the pull request. Asked word for word in Docker, this question makes a request that is not stored, so offline it gets a 503.
- **The rule fixed before the checks**: if any of the 20, or more than 1% of the 291, had differed, the counts would have been reported and what to do decided with the author before merging. 0 of the 20 and 1 of the 291 (0.3%) differed, so the API is served on the CPU, as planned.
- **Started again**, with `docker compose down`, which keeps the volume, and `docker compose up`: the load changed nothing, the log kept its rows, and a stored question was answered.
- **A database outage**, the database stopped under the running API, three times. While it was down, questions and `GET /health` got 503 after the 5 s wait, naming the database; in the first outage, Docker marked the API unhealthy after three failed checks. The API was never restarted. Once the database was back:
  - after the first outage, during which questions had been asked, questions still got the 503 at first, and Docker's health check, which runs every 30 s, found the API healthy again 66 s after the database had started (measured by hand);
  - after the other two, of 10 s and 90 s, during which nothing was asked, the API answered at once.

  The cause is the connection pool (psycopg_pool 3.3.4). Once a question has found the database down, the pool tries to reconnect after about 1 s, then after twice as long each time, and until a try succeeds, every question gets the 503 after its 5 s wait. The wait between two tries grows to about 2 minutes, and after 5 minutes the pool gives up until the next question. With nothing asked during an outage, no try had failed when the database came back. The notes above said that once the database is back, the next question is answered: that held for the outage of a few seconds checked then, not in general.
- **The database's health check**, changed to connect as `postgres`: with the database recreated, its log showed no error, and the query log kept its rows.
- **Rebuilt from commit `80a1b65`**, the last that changes code, after the footer was moved ([above](#web-page-planned-2026-12-14-before-the-code)): the image's `build.json` names that commit, without uncommitted changes, the load changed nothing, and the page showed its footer at the bottom of the window.
- **Measured by hand, for the README**, and not recorded:
  - the image takes 6.3 GB on disk, and building it from nothing took 137 s, downloads included;
  - from an empty volume, the database was ready and loaded 8 s after `docker compose up`, when macOS did not ask, and the API answered `GET /health` about 6 s after it started; started again with the volume kept, the API answered `GET /health` 13 s after `docker compose up`;
  - the API used 5.2 GiB of memory once started and 5.9 GiB after a question, the database less than 200 MiB. A container running the comparison used between 5.3 and 5.9 GiB, so the API was stopped for the checks: together they would not fit in the 7.7 GiB.

### What the checks do not show

- **Other computers.** The image was built and run on one Mac with Apple silicon, for arm64. On an Intel computer the image would hold other builds of PyTorch and of the math libraries, whose rankings were not compared.
- **All of train on the CPU.** The 291 questions are a sample of the 2,593: how many others get other paragraphs on the CPU is not known.
- **Dev on the CPU.** No contexts are stored for dev to compare with.
- **Online, in Docker.** No question was sent from a container; `compose.online.yaml` was checked by the tests only.
- **Long outages.** The longest lasted 90 s; the pool giving up after 5 minutes was not seen.

### Limitations

- **Slower on the CPU.** Retrieval takes about 7 s a question in a container, against about 1 s on the Mac's GPU, and questions are still answered one at a time.
- **Not every question as recorded.** One of the 291, and perhaps others outside the sample, gets other paragraphs on the CPU. Asked word for word in Docker, such a question gets a 503 offline instead of its recorded answer, and online it makes a new, paid request.
- **Memory.** Docker Desktop's default memory limit here leaves room for one process with the models: the API or a check.
- **After an outage** during which questions were asked, the first answers can wait for the pool's next try, up to about 2 minutes after the database is back. Docker marks the API unhealthy meanwhile, but nothing restarts it, and nothing needs to.
- **Built on this computer.** The image is not published; it holds PyTorch and both models, for this computer's architecture.
- **The first start** waits for macOS's permission when the repository is in a folder that macOS protects.
- **The data comes from this computer.** A fresh clone has to build `data/` first, and without the stored responses it answers only online.

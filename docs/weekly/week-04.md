# Week 4

## Done

- Answer scoring with the official QASPER definitions: Answer-F1, Evidence-F1 and Answer-F1 by answer type. It also gives refusal shares by the annotation groups, paper-bootstrap intervals and paired comparisons. Checked against the official evaluator, which gives the same numbers.
- Contexts: the reranked fusion was run once on all 2,593 train questions, and its first 20 paragraphs were stored. They were checked against the recorded rankings and are identical on all 2,098 scored questions.
- Two answer floors that need no model, recorded on train, with the prediction committed before the runs.
- Answers by Claude, with citations and refusals:
  - Opus 5.5 with adaptive thinking at effort medium, and prompt v1, held to its checksum.
  - A reply in a fixed schema (structured outputs): the answer, the labels of the cited paragraphs, and whether the evidence is insufficient.
- Paying and scoring are separate:
  - Only `scripts/generate_answers.py` calls the API. It stores every response under the SHA-256 of its request.
  - It estimates the cost with the API's free token counting, and sends nothing beyond the config's budget or without `--yes`.
  - Scoring, `--verify` and the official check read the stored responses, at no cost.
- A fixed sample of 100 train papers (291 questions), drawn once and committed. Six runs on it, each with its prediction committed before it:
  - five paragraphs, after a 20-question pilot;
  - ten paragraphs, and a repeat of that run;
  - a perfect ranking of the ten paragraphs;
  - Sonnet 5.5 and Haiku 5.5.
- 30 misses of the first run read and labelled by Claude (AI assistant); not yet reviewed by me.
- Paired comparisons within groups of questions (`scripts/compare_answer_groups.py`).
- One run on all 2,593 train questions with the chosen setting, compared with both floors; prediction committed before it.
  - Its first batch was refused because two questions on one paper are the same question, so they made the same request twice.
  - Fixed by sending a request once when two questions make the same one; nothing was charged.
- The answer step merged as PR #36.
- An API, `POST /ask` (FastAPI), on this computer only:
  - It answers with the setting read from the records of the full train run; nothing is written a second time.
  - Stored responses are reused at no cost. A new question is sent at standard prices, within a budget per server process, and its response is stored apart under `data/responses-ask/`. The requests of answer experiments are still sent only by `scripts/generate_answers.py`.
  - Checked offline on 20 train questions and live on two new ones (`scripts/check_ask.py`).

## Findings

- Declining every question scores 10.7% Answer-F1 and 19.5% Evidence-F1. This is exactly what the annotation counts imply:
  - 278 questions have an annotator who said unanswerable, and the 3 written answers that contain the word add 0.3 of a question;
  - 505 questions have an annotator who gave no text evidence.
- Answering with the first retrieved paragraph and citing it scores 8.9% Answer-F1, less than declining. Its Evidence-F1 is 23.3%, 3.8 points above citing nothing. The paragraphs average 82.7 words; reference answers have a median of 9 to 12.
- The two floors score on different questions. Knowing when to cite nothing is worth about as much as citing the right paragraph.
- For 529 of the 2,092 answerable questions with text evidence, no evidence paragraph is among the five given to the answerer.
- Evidence is compared as exact text, so even citing exactly the annotated paragraphs stays below 100% Evidence-F1.
- Seven of eight predictions were right. Wrong: the first-paragraph floor declined 3 questions, all about a paper whose release has no body text.
- Claude Opus 5.5 on all of train scores 50.7% Answer-F1 [49.2, 52.2] and 52.5% Evidence-F1 [50.9, 54.2]. That is 41.8 and 29.2 points above the first paragraph on the same questions, and inside the sample's intervals.
- Refusals follow the evidence. Claude declines:
  - 2.9% of the answerable questions whose evidence it was given;
  - 16.7% of those whose evidence was not among the ten paragraphs;
  - 52.8% of the unanswerable ones.

  So it still answers almost half of the unanswerable questions.
- Ten paragraphs beat five by 4.8 points of Answer-F1 [+2.1, +7.6] on the sample, mostly through fewer refusals. The prediction had expected the gain in the citations.
- The same requests sent twice scored within 0.2 points, yet 128 of 291 questions changed Answer-F1. Totals over the sample can be compared; single questions and small groups cannot.
- Given the evidence, Claude rarely answered wrongly. Among the 30 misses read, none was a refusal or a wrong answer with the evidence given, apart from one yes/no question answered the other way. Of the 30:
  - 17 are points the metric or the references take;
  - 5 are right answers with extra detail.

  The wording could fix 5, below the 6 set beforehand, so there is no prompt v2.
- A perfect ranking of the ten paragraphs would add 3.3 points of Answer-F1 and 6.9 of Evidence-F1, two thirds of it from the 27 questions whose evidence the ten lacked. Most of the missing points lie beyond retrieval.
- Sonnet 5.5 and Haiku 5.5 score 7.6 and 9.4 points less Answer-F1 than Opus. Most of the gap is yes/no questions, and both decline more. The rule fixed before the runs kept Opus; the saving would have been about $1 and $2 on the sample.
- Sixty-four of 77 predictions across the seven Claude runs were right. The misses were mostly about where a gain would come from, and how close the smaller models would be.
- The API cost about $26 for all the answer runs, $19.64 of it for the run on all of train ($0.0076 a question).
- Asked offline through `POST /ask`, 20 train questions got exactly the recorded paragraphs, requests, answers, citations and outcomes, at no cost. Retrieval takes 1.00 s a question; reading a stored response, 0.0002 s.
- Two new questions cost $0.0230 in all: one was answered with a citation and one declined, as expected. Asked again, both came from storage at no cost.

## Blockers

- None.

## Next

- A pull request for the API.
- Week 5: PostgreSQL/pgvector storage, query logging, error handling.
- Review the 30 answer-error labels (`experiments/2026-12-06_answers-opus-v1-sample/answer_error_labels.json`) and the 40 disagreement labels (`experiments/2026-11-17_dense-qwen3/disagreement_labels.json`).

# Data notes

## Source

| | |
| --- | --- |
| Dataset | QASPER: A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers (Dasigi et al., 2021), [arXiv:2105.03011](https://arxiv.org/abs/2105.03011) |
| Version | 0.3, as stated in the README files inside the archives |
| Origin | Official raw archives published by the dataset authors (AllenAI) |
| License | CC BY 4.0 according to the [dataset card](https://huggingface.co/datasets/allenai/qasper); the archives themselves contain no license file |
| Retrieved | 2026-11-11 |
| Archives last modified on the server | 2022-03-25 |

The pinned URLs and digests live in `src/evidencerag/qasper_source.py`; the tables below are a readable copy of them.

### Archives

| URL | Bytes | SHA-256 |
| --- | --- | --- |
| `https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz` | 10,835,856 | `a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a` |
| `https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz` | 3,865,061 | `72a52a41193e2838b8074f80ac074b94f956b84886c36a61c58a7df4171bdd72` |

### Extracted files

| File | From | Bytes | SHA-256 |
| --- | --- | --- | --- |
| `qasper-train-v0.3.json` | train-dev | 31,969,387 | `9458bfe76074a8fa8d1685af02bcc73537aa6d338ad20591dfaff1946bc88bf4` |
| `qasper-dev-v0.3.json` | train-dev | 11,398,686 | `2ae7ee62a65b1c4225791c70de80c2aad4e8998cf1fd4f09a53103db4f21af93` |
| `README.md` | train-dev | 4,099 | `199ab78533b6155efd0af39614e61fb24c1d5ef6d907a5990dede570fd629b75` |
| `qasper-test-v0.3.json` | test-and-evaluator | 18,078,957 | `6e29ad410e6e39aa1936017fb965b30a20eb2e7751997f55b97c9d281aa884e5` |
| `qasper_evaluator.py` | test-and-evaluator | 6,345 | `781aba7cd8e524bef4f0a1b4bf3504e5b02cb1d8d5bf32a8f0a89dfa83e86bfe` |
| `README-test.md` | test-and-evaluator | 916 | `64616ee7ee72494afe5cd8296ab8d1f30b134c8a3aafa556d035ec7c9b97414c` |

## How to reproduce

```bash
python scripts/download_qasper.py
```

The script downloads both archives into `data/raw/qasper-v0.3/archives/`, checks each archive against its SHA-256, extracts it into `data/raw/qasper-v0.3/`, and checks every extracted file. Any mismatch stops the script with an error. Re-running it downloads nothing if the files are already present and verified.

`data/` is git-ignored: the repository pins the data by digest and does not redistribute it.

## Rules for using the splits

- The test file is downloaded so that its digest is pinned. Until the final held-out evaluation only its paper IDs and its numbers of papers, questions and answers are read, to reconcile sizes and check for overlap; its text and annotations are not looked at. The dataset's own `README-test.md` asks for the same.
- Figure and table images are separate downloads and are not used; only their captions are present in the JSON.

## Observations from reading two papers

Two training papers were read in full and compared with their arXiv versions (HTML renderings at `ar5iv.labs.arxiv.org`). These are observations from two papers only; whether and how often each one holds across the dataset is what the statistics must measure.

| | `1909.00694` | `1801.02243` |
| --- | --- | --- |
| Title | Minimally Supervised Learning of Affective Events Using Discourse Relations | Trading the Twitter Sentiment with Reinforcement Learning |
| Sections / paragraphs | 21 / 72 | 18 / 39 |
| Empty paragraphs | 16 | 0 |
| Questions / answers | 9 / 12 | 4 / 4 |

### What the body text looks like

- **Citations** become `BIBREFn` in both papers. "Ding and Riloff 2018" in the source is `BIBREF0` in the data; `[1] [6]` is `BIBREF0 BIBREF1`. The reference list itself is not in the data.
- **Inline math is handled in two different ways.** `1909.00694` keeps LaTeX between dollar signs (`$p(x)$`, `$N_{\rm CA}$`). `1801.02243` replaces every formula with `INLINEFORMn`, so the text reads "a (state, action) pair INLINEFORM0 is updated with the rewards INLINEFORM1".
- **Display equations are lost in both.** In `1801.02243` they become `DISPLAYFORMn`. In `1909.00694` they disappear entirely: a paragraph ends with "the loss function is defined as:" and the next one starts with "where ...".
- **References to figures, tables and sections** become `FIGREFn`, `TABREFn`, `SECREFn` ("Table TABREF16", "Section SECREF21"). The numbers are internal IDs, not the printed numbers: "Figure 1" in the source is `FIGREF5` in the data.
- **Figures and tables are captions only.** Table cells and figure content are not in the data, so a question whose answer is a number in a table cannot be answered from the text.
- **Empty paragraphs exist** (16 of 72 in `1909.00694`). They sit where a display equation or a table was, and under parent headings that have no text of their own. Because they are identical strings, paragraph text alone cannot identify a paragraph.
- **Very short paragraphs exist.** Numbered example sentences are split into fragments of two to nine words, e.g. `. 作業が楽だ。` followed by `The work is easy.` The leading `. ` is what is left of the example number. Non-English text occurs inside an English paper.

### Section names

- Section numbers are removed ("3.2 Discourse Relation-Based Event Pairs" is stored without "3.2").
- In `1909.00694` the hierarchy is kept in the name, joined by ` ::: `, up to three levels: `Experiments ::: Dataset ::: ACP (ACP Corpus)`. A parent such as `Proposed Method` appears as its own section holding one empty paragraph.
- In `1801.02243` the hierarchy is **not** kept. The source has "IV The Sentiment machine learning model" with subsections IV-A to IV-G; the data lists the subsections as top-level sections and the parent heading is missing. Section structure is therefore not reliable across papers.
- The "References" heading is not in the data; "Acknowledgments" is.

### Abstract

- The abstract is a separate field and is not part of `full_text` in either paper. Evidence that comes from the abstract would not be found in a corpus built from `full_text` only.

### Annotations

- Text evidence is a whole paragraph. 21 of 22 text evidence strings in these two papers equal exactly one paragraph. The remaining one differs only by a trailing space in the paragraph, so matching needs whitespace normalisation.
- `highlighted_evidence` is sentence-level and less clean: one entry is the fragment `It is a `.
- Figure and table evidence starts with `FLOAT SELECTED: ` followed by the caption. All six such entries in `1909.00694` equal a caption in `figures_and_tables`. Three of its nine questions have an answer that relies on a table, and for two answers a table is the only evidence.
- The unanswerable answer has empty `evidence`.
- Annotators differ. For "What is the seed lexicon?" one gave a free-form answer and the other an extractive span, both citing the same paragraph. For "How big is the Japanese data?" one cited six pieces of evidence and the other one.

### Consequences for the next steps

1. Paragraph IDs must come from position (paper, section index, paragraph index), not from text.
2. Count empty and duplicate paragraphs, and decide whether to drop them before indexing.
3. Count each placeholder type, and how many papers use `$...$` versus `INLINEFORM`.
4. Measure how often evidence matches zero, one or several paragraphs, with and without whitespace normalisation.
5. Measure the share of answers whose evidence is partly or only `FLOAT SELECTED`.
6. Check how often the abstract text also appears in `full_text`, and whether any evidence matches only the abstract.
7. Treat ` ::: ` as optional when parsing section names.

## Dataset-wide statistics

All numbers are in [qasper_stats.md](qasper_stats.md), generated by `python scripts/qasper_stats.py` from the functions in `src/evidencerag/qasper_stats.py`. This section only says what they mean for the project. Train and dev were analysed in full; from test only paper IDs and the three counts were read.

### Reading is correct, splits are disjoint

- Papers, questions and answers match the published numbers for train (888 / 2,593 / 2,675) and dev (281 / 1,005 / 1,764), and papers and questions match for test (416 / 1,451).
- No paper ID is shared between any two splits.

### Paragraphs: chunking is a tail problem

- A paragraph has a median of 59 words (train) and 63 (dev); 90% are at most 143 words and 99% at most 253. The longest has 2,501 words.
- So most paragraphs fit an embedding model's input as they are, and a small tail needs splitting. The exact share depends on the model's tokenizer and is to be measured in week 3 once the model is chosen. Words are not tokens.
- 1.7% (train) and 2.4% (dev) of paragraphs are empty or whitespace-only. 673 of the 805 in train are the empty string; the rest contain only whitespace.
- About 9% of papers repeat a non-empty paragraph. Text evidence matches two or more paragraphs in only 6 (train) and 12 (dev) entries, so ambiguity is rare but real.

### What was true of the two papers, counted over everything

- `$...$` math appears in 64.5% of train papers and `INLINEFORM` in 28.0%; the two conventions coexist across the dataset.
- ` ::: ` hierarchy appears in 40.9% of train papers. Section hierarchy is absent from most papers and cannot be relied on.
- The abstract is repeated as a body paragraph in 6 train papers and no dev paper. No evidence entry equals the abstract.

### Answers: dev is the multiply-annotated split

- 96.8% of train questions have a single answer; 74.0% of dev questions have two or three.
- Answer types by answer, train / dev: extractive 51.0% / 54.5%, free-form 23.3% / 24.4%, yes/no 15.3% / 11.8%, unanswerable 10.5% / 9.2%. The paper reports extractive 51.8%, yes/no 13.9% and unanswerable 10.2% over the whole dataset including test, which leaves about 24.1% free-form. These lie between or near the train and dev figures; the remaining difference is the test split, which was not analysed.
- No answer has several types or none, as v0.3 promises.
- Unanswerable depends on how it is counted. In dev, 13.4% of questions have at least one annotator saying unanswerable but only 6.0% have all annotators saying so. Among dev questions with several answers, annotators disagree on it in 10.1%.

### Evidence: what can and cannot be retrieved

- About 9% of evidence entries are figures or tables.
- Of answerable answers, 6.0% (train) and 5.9% (dev) cite only figures or tables and about 3% cite no evidence at all. These cannot be found by paragraph retrieval.
- Text evidence equals exactly one paragraph in 92.3% (train) and 91.5% (dev) of entries as raw strings, and 96.0% / 94.5% after whitespace normalisation. Normalisation is required.
- **Every remaining unmatched entry is a section name**: 147 in train, 129 in dev. Annotators could select headings as evidence. After normalisation there is no text evidence entry that is neither a paragraph nor a section name.
- 80.9% of train questions and 88.4% of dev questions have at least one text evidence entry that maps to a paragraph. This is the upper bound on the questions for which paragraph retrieval can be scored.

## Evaluation rules (decided 2026-11-11)

These rules were fixed before any retrieval result existed, so that they could not be chosen to flatter a system. Changing one later requires a dated entry in the change log at the end of this section, with the reason. Numbers are from sections 4 to 6 of [qasper_stats.md](qasper_stats.md).

### 1. How to handle figure and table evidence

**Rule.** Score paragraph retrieval only on questions where at least one annotator gave text evidence that maps to a paragraph. Remove `FLOAT SELECTED` entries from the gold evidence of those questions. Report every excluded question in a table next to the results, by reason. Do not add captions to the retrievable corpus in version 1.

**What this means in numbers.**

| | train | dev |
| --- | --- | --- |
| Scorable questions | 2,098 (80.9%) | 888 (88.4%) |
| Excluded: every annotator said unanswerable | 271 (10.5%) | 60 (6.0%) |
| Excluded: only figure/table evidence | 139 (5.4%) | 35 (3.5%) |
| Excluded: answerable but no evidence given | 82 (3.2%) | 18 (1.8%) |
| Excluded: only section names as evidence | 3 (0.1%) | 4 (0.4%) |

**Reasons.**

1. The data holds captions, not the content of figures and tables. A question whose only evidence is a table has no paragraph that is the right answer, so every retrieval method scores zero on it. Keeping such questions lowers all four configurations by the same amount and tells us nothing about which is better.
2. Dropping only the float entries, rather than the whole question, keeps the 7 to 8% of answerable answers that cite both text and a table. Their text evidence is still a valid retrieval target.
3. The official evaluator does the same: `qasper_evaluator.py --text_evidence_only` removes entries containing `FLOAT SELECTED` from the gold evidence. The rule is therefore comparable with published work rather than invented here.
4. Reporting the excluded counts keeps the headline number honest. "Recall@5 on 888 of 1,005 dev questions" can be checked; a bare percentage cannot.

**Alternatives considered.**

- *Keep all questions in the denominator.* Honest about end-to-end coverage, but it mixes a property of the data with a property of the retriever. Better stated once as a coverage figure than folded into every metric.
- *Index captions as retrievable units and map float evidence to them.* All float entries in the two papers read by hand equal a caption, so the mapping is feasible. But a caption rarely contains the answer, which is in the table body, so retrieving it would count as a hit without supporting an answer. Worth revisiting as an extension, with its own metric.
- *Exclude whole questions that have any float evidence.* Simpler, but discards usable text evidence for no gain.

**Known cost.** The system will be evaluated on a slightly easier subset than the full task, and the report must say so. Answer generation still faces the excluded questions; whether the system correctly declines them is a separate measurement.

**Section names as evidence.** Section names chosen as evidence (147 entries in train, 129 in dev) are treated like float evidence: removed from the gold set and counted separately. Mapping a section name to every paragraph of that section was rejected because it would make gold sets of ten or more paragraphs, where retrieving any one would count as a hit. Cost: 3 train questions and 4 dev questions lose all their evidence and become unscorable.

**If asked "did you remove the hard questions to improve the score?"** No. The removed questions are the ones no text retriever can answer, because the table content is not in the data, so they cannot separate one configuration from another. The rule is the official evaluator's `--text_evidence_only`, it was fixed before any result existed, and the number and reason of every excluded question is published next to the score. End-to-end coverage is reported as its own figure instead of being hidden inside the metric.

### 2. How to merge several annotators

**Rule, retrieval.** Score the retrieved paragraphs against each annotator's evidence separately and take the best score for the question. Do not merge the annotators' evidence into one set.

**Rule, unanswerable.** Use two clean groups and report the rest separately: a question counts as *unanswerable* only if every annotator said so, as *answerable* only if no annotator said so, and as *disputed* otherwise. Disputed questions are left out of the refusal metrics and their number is reported.

**What this means in numbers.**

| | train | dev |
| --- | --- | --- |
| Questions with several answers | 82 (3.2%) | 744 (74.0%) |
| Annotators' paragraph sets identical | 29 of 63 (46.0%) | 272 of 556 (48.9%) |
| Overlapping but different | 16 (25.4%) | 146 (26.3%) |
| At least one pair with nothing in common | 18 (28.6%) | 138 (24.8%) |
| Unanswerable by every annotator | 271 | 60 |
| Unanswerable by some but not all (disputed) | 7 | 75 |

The middle three rows cover questions where two or more annotators gave mapped text evidence.

**Reasons.**

1. Annotators agree on the exact paragraphs in only about half of the multiply annotated questions, and in a quarter of them they share no paragraph at all. Different paragraphs can each support a correct answer. A retriever that finds one annotator's complete evidence has done its job.
2. *Union* of the evidence sets would punish that retriever: recall would be capped at one half whenever two annotators chose disjoint evidence, even though either set is sufficient.
3. *Intersection* would be empty for a quarter of the questions and would discard them.
4. Taking the best score per question is what the official evaluator does (`max(evidence_f1s)`), so the numbers stay comparable.
5. For unanswerable, a disputed question has no correct behaviour to measure: answering agrees with one annotator and declining with the other. Counting it either way adds noise to a metric that already has few samples.

**Alternatives considered.**

- *Any annotator says unanswerable.* Gives 135 dev questions instead of 60, but 75 of them also have a human-written answer, so a system that answers them would be marked wrong for doing what a human did.
- *Majority vote.* With two annotators in most cases there is no majority.
- *Score against the first annotator only.* Simple, but throws away the main advantage of dev over train.

**Known costs.**

- Best-of-annotators makes scores on multiply annotated questions systematically higher than on singly annotated ones. Dev numbers and train numbers are therefore not comparable with each other, and results must always name the split.
- The clean unanswerable group in dev has 60 questions. A refusal rate measured on 60 questions has a 95% interval of roughly plus or minus 12 percentage points near 70%, so small differences between configurations will not be meaningful. Train has 271 such questions but one annotator each, with no way to tell which are disputed.

**Accepted limitation.** Refusal results on dev are reported with their sample size and interval, and are described as approximate. Differences between configurations smaller than the interval are not claimed.

### 3. Which split is used for what

| Split | Questions | Used for | Not allowed |
| --- | --- | --- | --- |
| train | 2,593 | Comparing the four retrieval configurations; choosing every setting (chunking, fusion weights, top-k, reranker, prompts) | |
| dev | 1,005 | Confirming once, per fixed configuration, that the ranking found on train carries over; refusal analysis; reading failure cases | Choosing or adjusting any setting based on dev scores |
| test | 1,451 | One final run of the single chosen configuration | Anything before that run, beyond the paper IDs and three counts already read |

**Reasons.**

1. Comparing configurations needs many questions. On about 300 questions a difference of a few points is within noise; train has 2,098 scorable questions.
2. Train is annotated by one person per question, so some evidence is missing from the labels. That lowers every configuration's score by a similar amount and matters little for deciding which is better.
3. Dev is the only split where annotator disagreement is visible, which the refusal analysis needs.
4. Three disjoint sets of papers with three different jobs is what keeps the final number honest: it is measured on data that influenced no decision.

**Known cost.** If a setting looks good on train and bad on dev, the rule forbids fixing it by tuning on dev. The honest responses are to report the gap, or to go back to train with a new idea.

### Change log

- 2026-11-11: rules 1 to 3 decided.
- 2026-12-17: test used, once, for the final run of the configuration confirmed on dev, with the two answer floors, which choose nothing, as reference points ([issue #51](https://github.com/XiaO0o/evidencerag/issues/51)). Test was processed only after every prediction for it was committed. The runners refuse any other run on test: a test experiment must repeat a recorded dev confirmation unchanged, and only one may repeat each.

## Corpus processing (decided 2026-11-12)

Implemented in `src/evidencerag/qasper_process.py` and run with `python scripts/process_qasper.py`. Counts are in [qasper_processing.md](qasper_processing.md).

### Paragraph IDs

| Unit | ID | Example |
| --- | --- | --- |
| Body paragraph | `<paper_id>:s<section index>:p<paragraph index>` | `1909.00694:s08:p002` |
| Abstract | `<paper_id>:abs` | `1909.00694:abs` |

- Both indices start at 0 and are positions in the raw file: `1909.00694:s08:p002` is `full_text[8]["paragraphs"][2]` of that paper. An ID can be checked against the raw data without running any project code.
- IDs come from position, never from text. Empty and repeated paragraphs have identical text, so a text-based ID would collide.
- Padding is two digits for sections and three for paragraphs. The largest values in train are 49 sections in a paper and 627 paragraphs in a section.
- IDs stay valid as long as the raw files are the pinned v0.3 files, which the download step verifies by SHA-256.

### What goes into the corpus

- **Empty paragraphs keep their index but are not written.** 805 in train and 328 in dev are skipped. Numbering is not closed up, so IDs always point at the raw position.
- **The abstract is included** as one unit per paper. A user asking what a paper is about is best served by it. No evidence entry in train or dev equals an abstract, so it cannot be a correct retrieval target; its cost is that it can occupy one of the top-k positions.
- **Captions, the title and the reference list are not included.**
- **Text is stored exactly as in the raw file**, placeholders such as `BIBREF0` included. Cleaning is left to the retrieval step, where its effect can be measured.

### How evidence is mapped

Each evidence string gets a kind:

| Kind | Rule | Becomes a retrieval target |
| --- | --- | --- |
| `figure_or_table` | starts with `FLOAT SELECTED` | no |
| `paragraph` | equals a body paragraph of the same paper after whitespace normalisation | yes, all paragraphs with that text |
| `section_name` | equals a section name of the same paper | no |
| `unmatched` | none of the above | the script stops with an error |

- Nothing is dropped: every evidence string is kept with its kind, so the number of excluded entries can be counted from the output.
- Evidence is never mapped to the abstract.
- Result: 0 unmatched entries in train and dev. The number of questions with at least one evidence paragraph is 2,098 in train and 888 in dev, equal to the numbers computed independently by the statistics script.

### Output files

Under `data/processed/qasper-v0.3/` (git-ignored, regenerated by the script):

| File | One line is | Read by |
| --- | --- | --- |
| `corpus-<split>.jsonl` | a retrievable unit: ID, paper ID, indices, section name, text | retrieval |
| `annotations-<split>.jsonl` | a question with each annotator's answer, evidence and evidence paragraph IDs | evaluation only |
| `papers-<split>.jsonl` | a paper: ID, title, number of units | the application |
| `manifest.json` | checksums of inputs and outputs, and the counts | reproducibility |

The corpus files contain no question, answer or evidence field. The test split is processed only with `--include-test`.

## Not covered yet

- Token-level paragraph lengths, which need the embedding model's tokenizer.
- Any statistic of the test split beyond its three counts.
- `highlighted_evidence`, which is not used for paragraph-level evaluation.

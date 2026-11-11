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

### Proposals for week 2 (not decided)

1. **Paragraph IDs** from position: paper ID, section index, paragraph index.
2. **Indexing**: drop empty paragraphs from the retrievable corpus but keep their positions, so IDs stay stable.
3. **Evidence mapping**: whitespace-normalise both sides; map an entry that matches several paragraphs to all of them; record section-name entries separately rather than as paragraphs.
4. **Figure and table evidence**: report retrieval metrics on questions with mapped text evidence, and report the excluded questions as a separate count with the reason.
5. **Several annotators**: score against each annotator and take the best, as the official evaluator does; treat a question as unanswerable for refusal evaluation only by an explicit rule (all annotators versus any), chosen before looking at results.
6. **Which split to develop on**: dev has several annotations per question but is small (1,005 questions); train is larger but singly annotated, which makes missing evidence labels more likely.

## Not covered yet

- Token-level paragraph lengths, which need the embedding model's tokenizer.
- Any statistic of the test split beyond its three counts.
- `highlighted_evidence`, which is not used for paragraph-level evaluation.

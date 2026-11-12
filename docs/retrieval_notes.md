# Retrieval notes

## BM25 baseline (decided 2026-11-12)

Code: `src/evidencerag/bm25.py` (scoring) and `src/evidencerag/retrieval.py` (search over one paper). Try it with `python scripts/search.py <paper_id> "<question>"`.

**There are no evaluation results yet.** The examples at the end show that the code runs and what its output looks like. They are not evidence of quality; Hit@5 and Evidence Recall@5 are the next task.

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

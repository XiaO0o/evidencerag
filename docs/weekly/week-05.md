# Week 5

## Done

- `POST /ask` merged as PR #38.
- PostgreSQL 18 with pgvector 1.0.0, installed from Homebrew, with the schema in one SQL file: papers, paragraphs, paragraph vectors and the loads.
- `scripts/load_db.py` loads train and dev from the processed corpus and the stored embeddings:
  - it checks first that the vectors were built from this corpus, one for every paragraph, each from its current text;
  - each split is loaded in one transaction, with the checksums of its files;
  - the same files again change nothing, and other files are not loaded over them.
- `POST /ask` reads a paper's paragraphs from PostgreSQL, and pgvector scores their vectors against the question's. The experiments still read the files.
- `scripts/check_db.py` checks the database against the files and against the recorded rankings, without the Claude API and without the reranker. A ranking that differs is ranked again with numpy, for the same question vector, to tell whether pgvector's arithmetic explains it.
- Tests: 375 to 391, with 17 new and 1 removed. 11 of them run on a real PostgreSQL: in CI, in the pgvector container; here, in a test database.

## Findings

- Everything loaded equals the files: 888 + 281 papers, 47,770 + 13,547 paragraphs and their vectors.
- BM25 over the paragraphs read from the database gives every recorded ranking: 2,098 on train, 888 on dev.
- pgvector's scores differ from numpy's by up to 1.4 × 10⁻⁶, because the products are added in another order.
  - That swapped near-ties in 4 of the 8,565 compared rankings that use dense scores: 2 dense and 1 fusion ranking of train, and the reranker's input for 1 train question.
  - For each, numpy, given the same question vector, gives the record.
  - For the one reranker input, the ten paragraphs given to Claude did not change.
- The API on the database answers the 20 questions of the offline check exactly as recorded. Retrieval takes 1.01 s a question (1.00 s with the files).

## Blockers

- None.

## Next

- A pull request for the database.
- Query logging and error handling, the rest of week 5.
- Review the 30 answer-error labels and the 40 disagreement labels, carried over from week 4.

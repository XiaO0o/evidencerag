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
- The database merged as PR #40.
- Every question to the API is logged in a `queries` table: the status, outcome, error, request key, cost, the paragraphs given and cited, the times, and the server's commit; not the answer. A row is written after its reply is sent.
- Every error has a JSON reason:
  - 503 when the database does not answer within 5 s, and the next question once it is back is answered without a restart;
  - 502 for every error of the Anthropic SDK, with at most 60 s an attempt;
  - 500 for anything unexpected, after which the server keeps serving.
- `GET /health`, and a server that does not start online without credentials.
- Tests: 391 to 414, with 23 new. 15 of them run on a real PostgreSQL.

## Findings

- Everything loaded equals the files: 888 + 281 papers, 47,770 + 13,547 paragraphs and their vectors.
- BM25 over the paragraphs read from the database gives every recorded ranking: 2,098 on train, 888 on dev.
- pgvector's scores differ from numpy's by up to 1.4 × 10⁻⁶, because the products are added in another order.
  - That swapped near-ties in 4 of the 8,565 compared rankings that use dense scores: 2 dense and 1 fusion ranking of train, and the reranker's input for 1 train question.
  - For each, numpy, given the same question vector, gives the record.
  - For the one reranker input, the ten paragraphs given to Claude did not change.
- The API on the database answers the 20 questions of the offline check exactly as recorded. Retrieval takes 1.01 s a question (1.00 s with the files).
- Before the error handling, a question got a plain-text 500 when the database had just stopped, and waited 30 s for one while it stayed down.
- Writing a question's row before its reply made it wait the 5 s twice while the database was down: once for its reads, once for its row. Rows are now written after the reply.
- Without credentials, the Anthropic SDK raises a `TypeError` at the first new question, not one of its own errors. The server now checks for credentials when it starts.
- With the log, the offline check still answers its 20 questions as recorded, and each of their rows, queries 29 to 48, says what its reply said.

## Blockers

- None.

## Next

- A pull request for the query log and error handling, which ends week 5.
- Week 6: the web UI and starting everything with Docker. Docker is not installed on this computer yet.
- Review the 30 answer-error labels and the 40 disagreement labels, carried over from week 4.

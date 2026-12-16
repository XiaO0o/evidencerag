# Week 6

## Done

- The query log and error handling merged as PR #42, which ended week 5.
- The papers' titles and the QASPER questions of train in PostgreSQL, for the web page:
  - `scripts/load_db.py` adds them to a loaded database and changes no load;
  - titles or questions that differ from those loaded are refused;
  - the API does not start without them, and says why in one line.
- Two endpoints for the page, not logged: `GET /papers`, and `GET /papers/{paper_id}` with the paper's abstract, paragraphs and QASPER questions.
- A web page at `/`, served by the API, in a minimal style after the manner of Apple's website:
  - find a paper by title or ID, read its abstract, and ask a question or pick one of its QASPER questions;
  - the reply with the paragraphs it cites, the ten paragraphs given, its cost and time, or an error's reason;
  - nothing loaded from another host, and paper and answer text shown as text only.
- At the author's request, buttons to switch between light and dark, and between English and French.
- Checks, all free: the offline check of `POST /ask`, and a walkthrough in a browser on the real server, offline.
- Tests: 414 to 427, with 13 new. 19 of all the tests run on a real PostgreSQL.
- The web page merged as PR #44.
- `docker compose up` starts PostgreSQL with pgvector, loads it from this computer's `data/`, and serves the API and the page at http://127.0.0.1:8000, offline by default, on this computer only:
  - the retriever's models run on the CPU, against the recorded paragraph vectors, with a new `--device` option; outside Docker, nothing changes;
  - the image holds the code, the records and both models, but no data, and runs without root rights; it records the commit it was built from;
  - online, the API key comes only from the shell.
- `scripts/compare_contexts.py`: retrieval from the database against the stored contexts, for the 291 questions of the fixed sample.
- At the author's request, the page's footer stays at the bottom of the window when the page is shorter.
- Checks, all free: the offline check of `POST /ask` and the comparison of the 291 questions, on this computer and in a container; a start from an empty volume, a restart, three database outages, and the page in a browser.
- Tests: 427 to 447, with 20 new. 21 of all the tests run on a real PostgreSQL.

## Findings

- `load_db.py` added as many titles and questions as counted before the code, and the loads of train and dev stayed as loaded from `56cf868`.
- With them, the offline check still answers its 20 questions as recorded, at no cost, and each of their rows, queries 57 to 76, says what its reply said.
- The walkthrough found two problems, both fixed:
  - at a phone's width, the French hint of the search box was cut off;
  - without a caching rule, the browser kept using old copies of the page's files after they changed. It now checks them before each use, which costs a short 304 when nothing changed.
- `HEAD` requests to `/` and `/health` get 405, because FastAPI answers only the declared `GET` there. Browsers send `GET`.
- On the CPU, in a container, the offline check still answers its 20 questions as recorded, at no cost. Of the 291 questions of the sample, 290 get the stored first ten paragraphs, in the same order, and one gets another paragraph at rank 10, where the reranker scores paragraphs almost equally. Both are within the rule fixed before the checks.
- Retrieval takes 7.07 s a question on average on the CPU, against 1.02 s on the Mac's GPU.
- After a database outage during which questions had been asked, the API answered again only at the connection pool's next try, whose delay starts at 1 s and doubles: Docker found it healthy 66 s after the database was back (measured by hand). The notes had said that the next question is answered; they are corrected.
- The database's health check connected as root, a role that does not exist, so the database logged an error every 5 s. It now connects as `postgres`.
- The API uses 5 to 6 GiB of memory in its container (measured by hand), so Docker Desktop's default limit here leaves no room for a second process with the models: the checks ran with the API stopped.
- The first start waited until macOS let Docker read the Desktop folder, where the repository is.

## Blockers

- None. Docker Desktop was installed for the checks.

## Next

- A pull request for Docker.
- Week 7: the held-out evaluation, the manual review of citations, and the error analysis.
- Perhaps make the API answer as soon as the database is back, instead of at the pool's next try.
- Review the French strings, and the 30 answer-error labels and 40 disagreement labels carried over from week 4.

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

## Findings

- `load_db.py` added as many titles and questions as counted before the code, and the loads of train and dev stayed as loaded from `56cf868`.
- With them, the offline check still answers its 20 questions as recorded, at no cost, and each of their rows, queries 57 to 76, says what its reply said.
- The walkthrough found two problems, both fixed:
  - at a phone's width, the French hint of the search box was cut off;
  - without a caching rule, the browser kept using old copies of the page's files after they changed. It now checks them before each use, which costs a short 304 when nothing changed.
- `HEAD` requests to `/` and `/health` get 405, because FastAPI answers only the declared `GET` there. Browsers send `GET`.

## Blockers

- None.

## Next

- A pull request for the web page.
- Starting everything with Docker. Docker is not installed on this computer yet.
  - In a container the models run on the CPU, not on the Mac's GPU. Near-tie scores may then come out in another order and change a request, and with it whether its response is stored, so the offline check will be run in the container.
  - Docker's health check needs a timeout above the 5 s that `GET /health` can take while the database is down.
- Review the French strings, and the 30 answer-error labels and 40 disagreement labels carried over from week 4.

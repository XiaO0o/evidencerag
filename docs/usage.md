# Using EvidenceRAG

How to install EvidenceRAG, build its data, search a paper, serve the API and the web page, run it with Docker, ask the agent, and run and check the experiments. The [README](../README.md) gives the overview and the final figures, and [findings.md](findings.md) the detailed results.

## Development setup

Requires Python 3.14 or newer. The `api` extra (FastAPI and uvicorn) and the `db` extra (the PostgreSQL client and pgvector's adapter) are part of the development install, because their tests need them; CI installs the same:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,api,db]"
```

The API reads from PostgreSQL 18 with the pgvector extension. On macOS, with Homebrew:

```bash
brew install postgresql@18 pgvector
brew services start postgresql@18
/opt/homebrew/opt/postgresql@18/bin/createdb evidencerag
/opt/homebrew/opt/postgresql@18/bin/createdb evidencerag_test
```

`postgresql@18` is keg-only, so its commands are called by their full path. `brew services` keeps the server running, and starts it again at login. The local server trusts connections from this computer, so no password is set or stored. `evidencerag` is what the API reads; `evidencerag_test` is for the database tests, which drop and make again its tables.

Dense retrieval and reranking also need PyTorch and a neural model, kept out of the default install so that CI and the keyword methods stay light:

```bash
python -m pip install -e ".[dev,api,db,dense]"
```

Generated answers come from the Claude API. Sending requests needs the Anthropic SDK and a Claude Console account; sign in with the `ant` command-line tool (`brew install anthropics/tap/ant` on macOS), or set an `ANTHROPIC_API_KEY` environment variable. No key is stored in the repository. Scoring reads stored responses, so the tests and CI run without either:

```bash
python -m pip install -e ".[dev,api,db,claude]"
ant auth login
```

Run the same checks as CI. The database tests run when `EVIDENCERAG_TEST_DATABASE_URL` names a database whose name ends in `_test`, and are skipped without it. CI sets it, and there a missing database fails the tests instead of skipping them:

```bash
python -m ruff check .
python -m ruff format --check .
EVIDENCERAG_TEST_DATABASE_URL=postgresql://localhost:5432/evidencerag_test python -m pytest
```

The `python -m` prefix makes sure the tools installed in `.venv` are used. Without it, a shell that already knows a global `ruff` or `pytest` (for example from Anaconda) can keep running that one, and `pytest` then fails with `ModuleNotFoundError: No module named 'evidencerag'`.

## Data

Download QASPER v0.3 from the official source and verify it:

```bash
python scripts/download_qasper.py
```

Source, version, license and checksums are recorded in [docs/data_notes.md](data_notes.md).

Recompute the dataset statistics in [docs/qasper_stats.md](qasper_stats.md):

```bash
python scripts/qasper_stats.py
```

Build the retrievable corpus and, separately, the annotations (written to `data/processed/`):

```bash
python scripts/process_qasper.py
```

## Search

Search one paper with the BM25 baseline:

```bash
python scripts/search.py 1909.00694 "What is the seed lexicon?"
```

Design decisions and known limitations are in [docs/retrieval_notes.md](retrieval_notes.md).

## API

`POST /ask` answers a question about one paper with the setting of the full train run, read from its records: the first ten paragraphs of the reranked retrieval, the abstract as background, and Claude Opus 5.5 with prompt v1. Serving also needs PyTorch, the Anthropic SDK, PostgreSQL and the credentials described in [Development setup](#development-setup).

The papers of train and dev and their paragraph vectors are loaded into PostgreSQL once, from the processed corpus and the stored embeddings, after checking that these agree. Loading the same files again changes nothing, and other files are not loaded over them. The same database keeps the log of questions, and the papers' titles and the QASPER questions of train, which the [web page](#web-page) shows. On a database loaded before, running `load_db.py` again adds what was added since and leaves the loads as they are; until then, the server does not start, and says so. The database is the local `evidencerag` unless `--database-url` or `DATABASE_URL` names another:

```bash
python -m pip install -e ".[api,db,dense,claude]"
python scripts/load_db.py experiments/2026-12-11_answers-opus-v1-k10
python scripts/serve.py experiments/2026-12-11_answers-opus-v1-k10
```

The server loads both Qwen3 models once, then listens on this computer only, at http://127.0.0.1:8000, without authentication. The models run where the experiments ran them, on the Mac's GPU (`mps`); `--device cpu` runs them on the CPU instead, against the same recorded paragraph vectors, as in [Docker](#docker). For each question it reads the paper's paragraphs from PostgreSQL, and pgvector scores their vectors against the question's. The documentation of the API is at http://127.0.0.1:8000/docs. Ask from another terminal:

```bash
curl -s http://127.0.0.1:8000/ask -H 'content-type: application/json' \
  -d '{"paper_id": "1909.00694", "question": "What is the seed lexicon?"}'
```

Every question is logged in the database. The last ten:

```bash
/opt/homebrew/opt/postgresql@18/bin/psql evidencerag -c "SELECT query_id, asked_at, status, paper_id, outcome, cost_usd, round(seconds::numeric, 2) AS seconds FROM queries ORDER BY query_id DESC LIMIT 10"
```

- **The reply** gives the answer (`null` when Claude declines), the `outcome`, the cited paragraphs with their IDs, section names and text, and the IDs of the ten paragraphs given. It also says whether the response was stored, what it cost, and how long retrieval and answering took.
- **Papers**: the 1,169 of train and dev, from PostgreSQL. The test split is not loaded.
- **Cost.** A stored response is reused at no cost: the answer experiments' responses are looked up first, then the API's own. A training question asked word for word, like the one above, gets its recorded answer. A new question is sent at standard prices, about $0.015 at the full train run's mean token counts, and its response is stored under `data/responses-ask/` (not committed). The server stops sending once it has spent `--budget-usd`, $1 by default; with `--offline` it never sends.
- **Errors**, each with a JSON reason, `{"detail": ...}`: 404 for an unknown paper; 422 for an empty question, one over 1,000 characters, or a malformed body; 500 for an unexpected error, whose traceback goes to the server's output; 502 when the Claude API fails or cannot be reached, each attempt waiting at most 60 s; 503 when the response is not stored and the server is offline or has spent its budget, or when the database does not answer within 5 s. Once the database is back, questions are answered again without restarting the server, though not always at once: after a question has found the database down, the connection pool tries again after about 1 s, then after twice as long each time, and until its next try questions get the 503. Online, the server does not start without credentials.
- **Health**: `GET /health` says whether the database answers, which splits it holds and whether the server is offline, with its budget and spending; 503 when the database does not answer.
- **The query log**: a row in the `queries` table for every `POST /ask`, whatever its status. It holds the paper ID and question as sent, the status, outcome and error, the request key, whether the response was stored, its cost, the paragraphs given and cited, the times, and the server's commit. Not the answer, which can quote the paper; the request key finds it among the stored responses. The questions asked stay in the local database. A row is written after its reply is sent, and one that cannot be written, for instance while the database is down, changes no reply: the server prints a warning instead.
- **Limits**: one question at a time, with about 1 s of retrieval each on the Mac's GPU, and 7 s on the CPU ([Docker](#docker)), even when the response is stored; no authentication and no streaming.
- **Checked against the records.** Asked offline, from the database, 20 training questions got exactly the recorded paragraphs, requests, answers, citations and outcomes, at no cost, and each has exactly one row in the query log that says what its reply said ([`ask_check.json`](../experiments/2026-12-11_answers-opus-v1-k10/ask_check.json)). Two new questions, asked before the database, were sent once, for $0.0230 in all: one was answered with a citation and one declined, as expected. Asked again, both came from storage at no cost ([`ask_live_check.json`](../experiments/2026-12-11_answers-opus-v1-k10/ask_live_check.json)). Design, checks and limitations: [docs/answer_notes.md](answer_notes.md#serving-answers-post-ask-planned-2026-12-13-before-the-code).
- **The database against the files** ([`db_check.json`](../experiments/2026-12-11_answers-opus-v1-k10/db_check.json)). Every loaded paragraph and vector equals the files. Ranked again from the database, without the reranker, the recorded rankings come back, apart from 4 of the 8,565 that use dense scores:
  - 2 of the 2,098 dense rankings of train;
  - 1 of the 2,098 fusion rankings of train;
  - the reranker's input for 1 of the 2,593 train questions, where the ten paragraphs given to Claude stay the same.

  pgvector adds the 1,024 products of a score in another order than numpy, so scores differ by up to 1.4 × 10⁻⁶ and near-ties can swap. For each of the 4, numpy, given the same question vector, gives the recorded ranking. Details: [docs/answer_notes.md](answer_notes.md#serving-from-postgresql-with-pgvector-planned-2026-12-13-before-the-code).
- **A database outage**, on a scratch PostgreSQL stopped and started again under a running server: while it was stopped, questions and `GET /health` got 503 after the 5 s wait; once it was started again, questions were answered without restarting the server. Longer outages, [in Docker](#docker), showed that the first answers can come later. Design, checks and limitations of the log and the errors: [docs/answer_notes.md](answer_notes.md#query-log-and-error-handling-planned-2026-12-14-before-the-code).

## Web page

The server of the [API](#api) also serves a web page, at http://127.0.0.1:8000. Find a paper, read its abstract, and ask a question about it, or pick one of its QASPER questions. To try it at no cost, start the server with `--offline`:

```bash
python scripts/serve.py experiments/2026-12-11_answers-opus-v1-k10 --offline
```

- **Finding a paper.** The search box looks through the titles and IDs of the 1,169 papers of train and dev: every word typed must be in the title or the ID, and the papers whose ID starts with what is typed, such as `1909.006`, come first. A paper opened has its own address, such as http://127.0.0.1:8000/#1909.00694.
- **Questions.** A train paper offers its QASPER questions, each asked with one click, exactly as QASPER writes it. Their responses are stored, so they cost nothing and get the recorded answers. Dev has no stored responses: a question about a dev paper is answered only while the server is online.
- **The reply**: the answer or the refusal; the cited paragraphs, with their section and ID; the ten paragraphs given to Claude, folded; whether the response was stored, its cost and the time. An error shows its reason, such as the 503 of a new question while the server is offline. A status line at the top says whether the server is online and, if so, what it has spent of its budget, or that the server or its database does not answer.
- **Light or dark, English or French**, with the buttons at the top. Until one is chosen, the page follows the system's appearance and the browser's language; the choice is kept in the browser. Paper text, questions, answers and the server's messages stay in English.
- **Nothing from elsewhere.** The page loads no script, style, font or image from another host, and shows paper and answer text as text, never as HTML. It works by keyboard and at a phone's width.

Two endpoints serve the page, and are not logged: `GET /papers` lists each paper's ID, title, split and number of questions, and `GET /papers/{paper_id}` gives a paper's title, split, abstract, paragraphs and questions, or 404 for a paper that is not loaded. Design, checks and limitations: [docs/answer_notes.md](answer_notes.md#web-page-planned-2026-12-14-before-the-code).

## Docker

`docker compose up` starts PostgreSQL with pgvector, loads it, and serves the [API](#api) and the [web page](#web-page) at http://127.0.0.1:8000, offline, on this computer only. It needs [Docker Desktop](https://docs.docker.com/desktop/), and the files of `data/` built as in [Data](#data) and [Evaluation](#evaluation): the processed corpus, the paragraph vectors and the stored contexts, and the stored responses that an offline server answers from. In the repository's folder:

```bash
docker compose up
```

The first time, this builds the image: Python, PyTorch for the CPU, the libraries at the versions that built the vectors and contexts ([`docker/constraints.txt`](../docker/constraints.txt)), and both models at their recorded revisions, so a started container downloads nothing. After the code or the records change, build it again with `docker compose up --build`. Stop with Ctrl+C, then remove the containers:

```bash
docker compose down
```

The database stays in a Docker volume, with the query log, and when started again the load changes nothing. `docker compose down -v` deletes it.

- **Three services.** `db` is PostgreSQL 18 with pgvector 1.0.0, from the image CI uses. Its port is not published, so only the other containers reach it, and no password is set or stored. `load` runs `scripts/load_db.py` once and exits. `api` runs `scripts/serve.py --offline --device cpu` once the load has succeeded, and is published on 127.0.0.1 only.
- **The data stays out of the image.** `data/` is mounted into the containers, read-only while offline. The image holds the code, the experiments' records and the models, but no data, `.venv` or `.git`, and runs as a user without root rights. It records the commit it was built from, which the query log and the records name.
- **The models run on the CPU.** A container cannot use the Mac's GPU, on which the experiments ran them, so `--device cpu` runs them on the CPU, against the same recorded paragraph vectors. Retrieval took 7.1 s a question on average in the offline check, against 1.0 s on the GPU. `GET /health`, the query log and the records say where the models ran.
- **Checked in a container**, at no cost ([`ask_check_cpu.json`](../experiments/2026-12-11_answers-opus-v1-k10/ask_check_cpu.json), [`contexts_comparison_cpu.json`](../experiments/2026-12-11_answers-opus-v1-k10/contexts_comparison_cpu.json)):
  - the 20 questions of the offline check got exactly the recorded paragraphs, requests, answers, citations and outcomes, as on the GPU;
  - of the 291 questions of the fixed sample, 290 got the stored first ten paragraphs, in the same order. The other one gets another paragraph at rank 10, where the reranker scores paragraphs almost equally and the CPU orders them differently. Its request is then not the stored one, so in Docker, offline, it gets a 503.

  The rule, fixed before the checks, was to stop and decide with the author if any of the 20, or more than 1% of the 291, differed.
- **Online**, new questions are sent to the Claude API within the server's budget, $1 by default, and their responses are stored under `data/responses-ask/`. The key comes from `ANTHROPIC_API_KEY`, set in the shell that runs compose or in `.env`, the file of the [agent](#agent)'s key; the sign-in of `ant auth login` is not available in a container. Without the key, compose does not start:

  ```bash
  docker compose -f compose.yaml -f compose.online.yaml up
  ```
- **Memory.** The API holds both models in memory. Docker Desktop's default memory limit on this computer leaves room for it, but not for a second process with the models beside it, such as the checks below: stop the API first, or raise the limit in Docker Desktop's settings.
- **The first start.** If the repository is in a folder that macOS protects, such as Desktop, Documents or Downloads, macOS asks whether Docker may access it, and the load waits for the answer.
- **A database outage.** While the database is down, questions get a 503 after the 5 s wait, and after three failed health checks Docker marks the API unhealthy. Once the database is back, the API answers again without a restart, though not always at once, as described in the [API](#api)'s errors.

Run the checks in a container, with the API stopped and `experiments/` mounted, so that the records are written to this repository:

```bash
docker compose stop api
docker compose run --rm --no-deps -v "$PWD/experiments:/app/experiments" api python scripts/check_ask.py experiments/2026-12-11_answers-opus-v1-k10 --device cpu
docker compose run --rm --no-deps -v "$PWD/experiments:/app/experiments" api python scripts/compare_contexts.py experiments/2026-12-11_answers-opus-v1-k10 --device cpu
docker compose start api
```

The image's size, the times to build and start it and the memory used, measured by hand, and the design, checks and limitations: [docs/answer_notes.md](answer_notes.md#docker-planned-2026-12-15-before-the-code).

## Agent

The API searches a paper once and then answers. The agent, built with LangChain, searches as often as it needs. Claude Haiku 5.5 writes the queries, reads what BM25 finds, searches again if that is not enough, and answers with citations. The agent is not part of the API or the web page, and none of the final figures in the README or in [findings.md](findings.md) come from it. How it compares with the fixed flow: [agent_notes.md](agent_notes.md#result-on-the-100-questions).

It needs the `agent` extra and the corpus from [Data](#data), but no database. Without the extra its tests are skipped; CI runs them in a job of their own:

```bash
python -m pip install -e ".[dev,api,db,agent]"
```

The agent calls the Claude API with a key, and cannot use the sign-in of `ant auth login`. Copy `.env.example` to `.env`, which Git ignores, and put the key there. If `ANTHROPIC_API_KEY` is also set in the shell, that one is used.

Ask a question about a paper of the train split:

```bash
python scripts/ask_agent.py 1908.04531 "How large was the dataset of Danish comments?"
```

Every request costs money, so the script asks you before it sends a question. Type `y` to send it. If you add `--yes` to the command, it does not ask. The script then prints the searches, the paragraphs found, the answer with its citations, and the cost. Five questions in one conversation cost $0.0022 ([measured by hand](agent_notes.md#what-it-saved)).

Several questions in one command are one conversation, so a later question can refer to an earlier one:

```bash
python scripts/ask_agent.py 1908.04531 "How large was the dataset of Danish comments?" "Which source gave the fewest of them?"
```

The agent answered the second question from what it had found for the first, without another search.

- **Memory.** The agent remembers the conversation until the script ends. Every request sends the conversation again, but each paragraph only once, and Claude reads most of it from its cache for a tenth of the price. The cache lasts five minutes. A question asked later than that costs more. Measurements, and what was left out: [agent_notes.md](agent_notes.md).
- **Limits.** A question is stopped after five rounds of searching, without an answer. A conversation is stopped once it has cost $0.01, or what you set with `--budget`; the last request can go over that. One reply can have at most 4,000 tokens.
- **Citations.** An answer that cites a paragraph the agent did not find is refused, as in the API.
- **What leaves this computer.** The question, the paper's abstract and the paragraphs found go to the Claude API. For its cache, the API keeps a processed form of each request in memory for five minutes or a little longer. Nothing goes to LangSmith unless you add `--trace` ([below](#a-trace-in-langsmith)), even with `LANGSMITH_TRACING=true`.
- **What is kept.** The whole conversation, under `data/agent-runs/`, which Git ignores.

### A brief of a paper

With `--deep`, the script asks a second agent, built on LangChain's Deep Agents. It answers questions too, and it can write a brief of about one page, in which every point cites its paragraphs. It also needs the `deep` extra:

```bash
python -m pip install -e ".[dev,api,db,agent,deep]"
python scripts/ask_agent.py 1908.04531 --deep "Write a brief of this paper."
```

In a test run the brief cost $0.0017 ([measured by hand](agent_notes.md#one-run)). A brief or a question is stopped after 12 requests. The other limits are the same as above.

A point that cites nothing, or a paragraph that the agent did not find, is left out, and the brief says how many were. The script does not check whether a paragraph says what the point says. In the test run, one of nine points was partly wrong.

The agent's instructions are in `agents/paper_brief/`. Why the agent for questions does not use Deep Agents: [agent_notes.md](agent_notes.md#it-is-not-needed-here).

### A trace in LangSmith

With `--trace`, each question is also recorded in LangSmith. The record is called a [trace](https://docs.langchain.com/langsmith/observability-concepts). It shows every request to Claude and every search: what went in, what came out, the tokens, the cost and the time. This helps to find out why an answer is wrong, or why it was expensive.

You need an account at [smith.langchain.com](https://smith.langchain.com). The free plan is enough. Do this once:

1. Make a key under **Settings > API Keys** and put it in `.env` as `LANGSMITH_API_KEY`.
2. Click **+ New agent**, then **Connect an existing agent**. Give it any name, and `evidencerag` as its ID.

Then ask with `--trace`:

```bash
python scripts/ask_agent.py 1908.04531 "How large was the dataset of Danish comments?" "And which sites are they from?" --trace
```

In LangSmith, choose the agent at the top, open **Tracing** and set the environment to **Local**. Each question is a trace of its own. Under **Threads**, the questions of one command are together as one conversation.

- **Which papers.** Only the 45 papers in [open_papers.json](../src/evidencerag/agent/open_papers.json), which are under CC BY or CC0, because a trace holds text of the paper. With another paper the script stops and sends nothing.
- **What goes to LangSmith.** The question, the abstract, the paragraphs found, the agent's instructions and Claude's replies. Also the tokens and times, the versions of Python, LangChain and the operating system, the Git commit, and the settings that begin with `LANGSMITH_` and are not keys.
- **What does not.** No key is sent. When a question fails, its error is sent with the paths of the files it went through. They begin with your home folder, which has your user name, so that part is sent as `~`.
- **The time.** A trace begins with the question, before the script asks whether to send it to Claude. So its time includes how long you took to type `y`. With `--yes` there is no such wait.
- **How long it is kept.** 14 or 180 days, by the setting for data retention in your workspace.

A few traces do not show which questions are the expensive ones. `trace_questions.py` asks the 53 QASPER questions about 14 of these papers, each in a conversation of its own, and sends the traces to the **Production** environment. The agent is going to be evaluated on questions about the other papers, so those are left out.

```bash
python scripts/trace_questions.py
```

The script asks you once, before the first question, and stops when $0.15 is spent. In December 2026, all the questions together cost $0.036 and took about three minutes (measured by hand). After an interruption, run the script again. Questions that were already asked are not paid for twice. At the end, it compares what each conversation cost with LangSmith's own count.

### Scores in LangSmith

A trace shows what the agent did, and not whether its answer is right. For that, the answer is compared with those of QASPER's annotators, and scored as in [answer_notes.md](answer_notes.md). LangSmith has three words for this. A [dataset](https://docs.langchain.com/langsmith/evaluation-concepts) is a list of questions with their right answers. An evaluator is a function that scores an answer. An experiment answers and scores every question once.

It needs the same account and key as a trace. First put the questions into LangSmith:

```bash
python scripts/upload_dataset.py
```

The dataset is called `qasper-open-papers`. It has the 153 QASPER questions about the 45 open papers, in two parts. `practice` has the 53 questions from above, and the agent may be improved with them. `comparison` has the other 100. They are for the comparison with the fixed flow ([below](#against-the-fixed-flow)), so no change to the agent is tried out on them.

Then score the answers that `trace_questions.py` got to the 53 questions:

```bash
python scripts/evaluate_agent.py
```

It prints the mean scores, for all questions and for each kind of question. The agent is not asked again. The scores are computed on this computer, and nothing is sent.

To see whether a change to the agent helps, ask it the same questions again:

```bash
python scripts/evaluate_agent.py --ask short-phrase
```

`short-phrase` is a name you choose for this version of the agent. The script says what the questions will cost, about $0.04, and asks you once. It stops when $0.06 is spent. The answers are kept under `data/agent-runs/`, which Git ignores. After an interruption, run the script again: questions that have an answer are not paid for twice. After another change to the prompt, take another name. If you forget, the script stops, so the answers of two versions are never mixed.

With `--upload`, LangSmith also keeps the experiment. There you can sort the answers by their scores and read them next to the right ones, and later put two versions of the agent side by side.

- **What goes to LangSmith.** With the dataset: the questions, the annotators' answers, and the IDs of the paragraphs they marked. Where they marked something that is not exactly a paragraph, such as the name of a section, its text goes there. With an experiment: the agent's answers and the paragraphs they cite, the scores, the cost of each answer, the name of the model, and the last Git commit with its branch and the address of the repository. With `--ask`, also what the agent did for each question, as in a trace.
- **What does not.** LangSmith's library would also send the name and the email address of the commit's author. The code takes them out.
- **What it costs.** The dataset is free, and LangSmith keeps it until you delete it. The traces of an experiment are kept for at least 180 days, whatever your workspace is set to, and in December 2026 LangSmith took $0.0025 for each. That is $0.13 for the 53 questions. The script says so and asks you before it uploads.

What the scores show: [agent_notes.md](agent_notes.md#scores-2026-12-27).

### Against the fixed flow

The agent is compared with the fixed flow on the 100 questions of `comparison`, each asked once. What is compared, and what was expected before, is in the `config.json` of [`experiments/2026-12-27_agent-haiku-open-papers/`](../experiments/2026-12-27_agent-haiku-open-papers/). First ask the agent, for about $0.07:

```bash
python scripts/evaluate_agent.py --ask comparison --split comparison --budget 0.12
```

The fixed flow answers the same questions with the same model, once with the reranker's paragraphs and once with those of the agent's search. Both are answer experiments like the others ([Evaluation](#evaluation)), and cost about $0.03 together:

```bash
python scripts/build_contexts.py experiments/2026-11-17_bm25-combined
python scripts/generate_answers.py experiments/2026-12-27_answers-haiku-v1-k10-open-papers --yes
python scripts/evaluate_answers.py experiments/2026-12-27_answers-haiku-v1-k10-open-papers
python scripts/generate_answers.py experiments/2026-12-27_answers-haiku-v1-k10-bm25-open-papers --yes
python scripts/evaluate_answers.py experiments/2026-12-27_answers-haiku-v1-k10-bm25-open-papers
```

Then compare them. This is free, sends nothing, and needs no LangChain:

```bash
python scripts/compare_agent.py experiments/2026-12-27_agent-haiku-open-papers
```

It prints the scores of the agent and of each run of the fixed flow, and the mean difference on the same questions with its 95% interval. If the interval lies above zero, the agent is better. If it lies below, it is worse. If zero is in it, the result is not clear. With `--verify`, a recorded comparison is computed again and nothing is written.

What came out: [agent_notes.md](agent_notes.md#result-on-the-100-questions).

### A model as judge

Answer-F1 counts words, so the right answer in other words gets a low score. A model can judge instead whether an answer says the same as an annotator's:

```bash
python scripts/judge_answers.py first short-phrase
```

`short-phrase` says which answers to judge: here those that `evaluate_agent.py --ask short-phrase` got. It can also be a recorded experiment, such as `2026-12-27_agent-haiku-open-papers`, or several names. `first` is a name you choose for this version of the judge. The script says what the judgments will cost, about $0.01 for the 53 questions, and asks you once. It stops when $0.02 is spent.

It prints how many of the answers are correct. The judgments are kept under `data/judgments/`, which Git ignores, each with its reason. The same answer is never paid for twice.

A judge can be wrong too. So a person labels some of the answers first, and then the two are compared. This is done in LangSmith, with the account and the key of a trace:

```bash
python scripts/label_answers.py short-phrase
```

The script draws 20 of the answers that take a judge. It puts them into an [annotation queue](https://docs.langchain.com/langsmith/annotation-queues), a list to go through with a form to fill in for each. In LangSmith, open **Annotation Queues** and choose `short-phrase, to label`. For each answer, say whether it is correct. The queue shows the rule, which is the one that the judge is given. When all 20 are done, save the labels and compare:

```bash
python scripts/label_answers.py short-phrase --save experiments/2026-12-27_judge/labels.json
python scripts/judge_answers.py first short-phrase --labels experiments/2026-12-27_judge/labels.json
```

The second command prints how often the judge says the same as the labels, and the answers on which they differ, each with the judge's reason. It writes the result to `first.json`, next to the labels. These two files have IDs, labels and numbers, but no text of a paper.

The judge can also compare the agent with the fixed flow once more, on the answers that `compare_agent.py` has compared by their scores:

```bash
python scripts/judge_answers.py first --experiment experiments/2026-12-27_agent-haiku-open-papers --budget 0.05
```

It judges the answers of all four flows to the same 100 questions, for about $0.03. The budget is for all judgments with the name `first`, so it has to be larger here. The script prints how many answers of each flow are correct, and how the agent does against each of the others. It writes this to `judged.json` in the folder of the experiment, again without any text of a paper.

- **What goes to LangSmith.** Of each of the 20 answers: the question, the annotators' answers and the answer itself, as a short trace. It goes to the **Local** environment, with the same details of the program as other traces, and is kept as long as they are. All papers have to be among the 45 under CC BY or CC0. The judge and its judgments stay on this computer.
- **What it costs.** A queue costs nothing.

What came out, and what is not perfect about it: [agent_notes.md](agent_notes.md#a-model-as-judge-planned-2026-12-27).

### A message when answers are bad

The scores above need questions whose right answers are known. For a new question there is none to compare with. But some bad answers can be seen without it: the answer cites nothing, it is empty, or the agent was stopped before it had one. LangSmith can look for these in every new trace, and send you a message when there are too many:

```bash
python scripts/watch_agent.py local --notify https://ntfy.sh/NAME
```

It needs the same account and key as a trace. `local` is the environment with the traces of `ask_agent.py --trace`. Those of `trace_questions.py` are in `production`. Set up each of them once, and again after a change to the code of the score.

- **The score.** Each new trace gets one, called `usable`. It is 1 if the question was answered with a citation or declined, and 0 if not. It does not say whether the answer is right. LangSmith computes it about two minutes after the question, so this computer does not have to be on.
- **The message.** It is sent when the mean score of the last hour is below 0.9. If you leave out `--notify`, there are scores and no messages.
- **Where it goes.** [ntfy.sh](https://ntfy.sh) shows messages in the browser or on a phone, and needs no account. In place of `NAME`, put a long name that nobody can guess, because whoever knows it can read the messages. Open the address in your browser and allow it to show notifications. Another service that takes webhooks works too, and gets the message as JSON.
- **Old traces.** With `--since 2026-12-27`, the traces since that day get a score as well. This works only when an environment is set up for the first time.
- **What goes to LangSmith.** The code of the score, which traces to score, when to send a message, and the address for it.
- **What goes to ntfy.sh.** The names of the alert, the environment and your workspace, the mean score, the limit, and links to LangSmith, which open only for members of your workspace. There is no question, no answer and no text of a paper in it. ntfy.sh keeps a message for 12 hours.
- **What it costs.** Nothing. The score needs no model, and a scored trace is kept no longer than the others.
- **How to stop it.** In LangSmith, open **Evaluators** and choose `usable`. Under **Environments & Datasets**, detach it from every environment, and then delete it. The alerts are under **Monitoring > Alerts**, and the menu of each one has **Delete**.

What it found, and what it cannot see: [agent_notes.md](agent_notes.md#new-traces-watched-by-langsmith-2026-12-28).

### On a server

`ask_agent.py` forgets a conversation when it ends. The agent for questions can also run on LangChain's [Agent Server](https://docs.langchain.com/langsmith/agent-server), which keeps the conversations and is asked over HTTP. On this computer it needs no Docker and no LangSmith account.

Install the `server` extra, and write the file with the server's papers. It is made from the corpus of [Data](#data):

```bash
python -m pip install -e ".[dev,api,db,agent,server]"
python scripts/pack_agent_server.py
```

The server has only 45 papers, all from the train split. Their licenses on arXiv, CC BY or CC0, let anyone pass the text on. `src/evidencerag/agent/open_papers.json` lists them.

Every user of the server has a token, which tells it who is asking. Make a user, for example alice:

```bash
python scripts/add_agent_user.py alice
```

The token goes into `AGENT_TOKENS` in `.env` and is not shown. The server reads it only when it starts. So after you add someone, start it again.

Start the server in its own folder, and leave it running:

```bash
cd deploy/agent_server
LANGGRAPH_CLI_NO_ANALYTICS=1 langgraph dev --no-browser
```

Then ask from a second terminal, in the root of the repository:

```bash
python scripts/ask_server.py 1908.04531 --user alice "How large was the dataset of Danish comments?"
```

This script also asks you before it sends a question. It prints the searches as they happen, then the answer, what the conversation has cost so far, and the conversation's ID. With the ID you can go on later, even if the server was started again in between:

```bash
python scripts/ask_server.py 1908.04531 --user alice --thread <ID> "And which sites are they from?"
```

These two questions cost $0.0008 together ([measured by hand](agent_notes.md#a-conversation-on-the-server)).

- **One paper.** A conversation is about one paper. The server refuses a question about another one.
- **Limits.** They are the same as above, but the budget is always $0.01 for a conversation. When a question is stopped after five rounds of searching, the script prints `ModelCallLimitExceededError`. You can go on with the conversation after that.
- **Who can ask.** Only users with a token, and each only in their own conversations. A request can ask one question. It cannot change what is stored, such as the cost ([agent_notes.md](agent_notes.md#who-may-do-what)). LangSmith's page for looking into a server, Studio, is not let in without a token either. To take a user away, delete their token in `.env` and start the server again. You pay for every question, so stop the server with `Ctrl+C` when you do not use it.
- **What leaves this computer.** The same as above goes to the Claude API. Nothing goes to LangSmith while `.env` says `LANGSMITH_TRACING=false`. With `true` and a LangSmith key, the server sends the conversations there. The `langgraph` command reports its use to LangChain: the operating system, the versions, the command and some of its options. `LANGGRAPH_CLI_NO_ANALYTICS=1` turns that off. When the server starts, it asks PyPI whether there is a newer version of it.
- **What is kept.** The conversations, under `deploy/agent_server/.langgraph_api/`, which Git ignores. To delete them, stop the server and delete that folder.

What the agent has to do itself on a server, and an error that only showed there: [agent_notes.md](agent_notes.md#on-a-server-2026-12-26).

### In the cloud

The same server also runs in [LangSmith's cloud](https://docs.langchain.com/langsmith/deploy-to-cloud). This needs an organization there on the Plus plan, which is paid by the month. It includes one small server.

First make a key in LangSmith, under **Settings > API Keys**. Put it in `.env` as `LANGSMITH_API_KEY`, and leave `LANGSMITH_TRACING=false` as it is. The users in `.env` will be the users there. Then deploy. The image is built in the cloud, so you need no Docker:

```bash
cd deploy/agent_server
LANGGRAPH_CLI_NO_ANALYTICS=1 langgraph deploy --remote --name paper-agent
```

This takes about two minutes. At the end it prints the address of the server. Ask it there, from the root of the repository:

```bash
python scripts/ask_server.py 1908.04531 --user alice "How large was the dataset of Danish comments?" --url https://<address>
```

To put a newer version in its place, deploy again. The address stays the same, and so do the conversations. The cloud installs the package from GitHub, as it was in the commit named in `deploy/agent_server/requirements.txt`. So after a change under `src/`, push it and put the new commit there first. A new user can ask only after the next deployment.

Delete the server when you no longer need it. Run these two commands in the root of the repository, because they look for the key only in the `.env` of the folder you are in:

```bash
langgraph deploy list
langgraph deploy delete <ID>
```

- **Who can ask.** The users whose tokens were in `.env` when you deployed, by the same rules as on this computer. A LangSmith key alone lets nobody in. Some pages open without a token: `/info`, `/docs` and `/metrics` show which version runs and how many requests there were, but nothing of a conversation. `ask_server.py` sends a token only over `https`, or to this computer.
- **What leaves this computer.** The files in `deploy/agent_server/` go to LangSmith, and with them the text of the 45 papers. Your Claude key, the tokens of the users and `LANGSMITH_TRACING` go there from `.env` too, and LangSmith keeps them as secrets. If there are other settings in your `.env`, they may go along. The conversations are stored there as well.
- **Tracing.** With `LANGSMITH_TRACING=false`, LangSmith gets no traces. If this setting is missing, tracing is on in the cloud.
- **Sleeping.** The server stops when nobody has used it for a week, and the next question has to wait until it runs again. When it was deployed, it needed 22 to 28 seconds to start.

## Evaluation

Each experiment is a folder in [`experiments/`](../experiments/) with a `config.json`. Run one and record its results:

```bash
python scripts/evaluate_retrieval.py experiments/2026-11-15_bm25-baseline
```

For dense retrieval, embed the paragraphs of each split once before its first run (the model is downloaded on first use):

```bash
python scripts/build_embeddings.py experiments/2026-11-17_dense-qwen3
python scripts/build_embeddings.py experiments/2026-12-05_dev-dense-qwen3
```

A recorded experiment is not overwritten. To check that it can be reproduced, re-run it and compare with the record:

```bash
python scripts/evaluate_retrieval.py experiments/2026-11-15_bm25-baseline --verify
```

A dev experiment only repeats a recorded train experiment, unchanged: its config names that experiment in `confirms`, and the run is refused if anything else differs ([experiments/README.md](../experiments/README.md)). A test experiment, likewise, repeats a recorded dev confirmation, and is refused if another test experiment repeats the same one: test is used once. The test split is processed only for that run:

```bash
python scripts/process_qasper.py --include-test
```

Answer experiments read stored contexts: the first 20 paragraphs that the reranked retrieval ranks for every question. They are built once, checked against the recorded rankings, and written to `data/contexts/`:

```bash
python scripts/build_contexts.py experiments/2026-12-05_rerank-qwen3
```

Run and record an answer experiment, re-run it to check, and score its predictions with the official QASPER evaluator:

```bash
python scripts/evaluate_answers.py experiments/2026-12-05_answers-refuse
python scripts/evaluate_answers.py experiments/2026-12-05_answers-refuse --verify
python scripts/check_official_scores.py experiments/2026-12-05_answers-refuse
```

An answer experiment whose answerer is Claude needs its responses first. `scripts/generate_answers.py` is the only script that sends the requests of answer experiments to the Claude API (`POST /ask` sends only those of new questions). It estimates the cost, sends nothing without `--yes` or beyond the config's `budget_usd`, and stores every response under `data/responses/` (not committed). The experiment is then scored from the stored responses, at no cost:

```bash
python scripts/generate_answers.py experiments/2026-12-06_answers-opus-v1-sample
python scripts/generate_answers.py experiments/2026-12-06_answers-opus-v1-sample --yes
python scripts/evaluate_answers.py experiments/2026-12-06_answers-opus-v1-sample
```

Pair an answer experiment with the run named in its config's `compare_with`, within groups of questions (evidence given, evidence not given, no text evidence, unanswerable, disputed):

```bash
python scripts/compare_answer_groups.py experiments/2026-12-11_answers-opus-v1-k10
```

Answer settings are compared on a fixed sample of 100 train papers, drawn once and committed in [`experiments/samples/`](../experiments/samples/):

```bash
python scripts/draw_sample.py --split train --papers 100 --seed 0 --name train-100-papers
```

Rebuild the summary of all experiments in [docs/results.md](results.md):

```bash
python scripts/summarise_results.py
```

Analyse where a recorded experiment fails (automatic statistics, a fixed random sample of misses, and the counts of any hand labels in `error_labels.json`):

```bash
python scripts/analyse_errors.py experiments/2026-11-15_bm25-baseline
```

Draw a fixed sample of an answer experiment's misses for reading, and count the hand labels in `answer_error_labels.json`:

```bash
python scripts/sample_answer_errors.py experiments/2026-12-06_answers-opus-v1-sample
```

Follow where the evidence is ranked, and what happens to the hand-labelled misses, across later experiments:

```bash
python scripts/track_ranks.py experiments/2026-11-15_bm25-baseline experiments/2026-11-17_bm25-stem experiments/2026-11-17_bm25-no-abstract experiments/2026-11-17_bm25-section-names experiments/2026-11-17_bm25-combined experiments/2026-11-17_dense-qwen3 experiments/2026-11-21_fusion-rrf experiments/2026-12-05_rerank-qwen3
```

Draw the questions where dense retrieval and BM25 disagree, for reading (the sample with paper text goes to `data/`, not committed):

```bash
python scripts/sample_disagreements.py experiments/2026-11-17_dense-qwen3 experiments/2026-11-17_bm25-combined
```

For a fusion run, or a reranking of one, count how many questions it gets among those the fused components agree and disagree on:

```bash
python scripts/fusion_outcomes.py experiments/2026-11-21_fusion-rrf experiments/2026-11-17_dense-qwen3 experiments/2026-11-17_bm25-combined
python scripts/fusion_outcomes.py experiments/2026-12-05_rerank-qwen3 experiments/2026-11-17_dense-qwen3 experiments/2026-11-17_bm25-combined
```

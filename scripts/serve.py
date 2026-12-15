"""Serve POST /ask with the setting of a recorded answer experiment.

Usage:
    python scripts/serve.py experiments/2026-12-11_answers-opus-v1-k10
    python scripts/serve.py experiments/<id> --budget-usd 0.5
    python scripts/serve.py experiments/<id> --offline
    python scripts/serve.py experiments/<id> --database-url postgresql://localhost:5432/evidencerag
    python scripts/serve.py experiments/<id> --offline --device cpu

The papers of train and dev and their paragraph vectors are read from PostgreSQL,
loaded first by scripts/load_db.py. The database comes from --database-url, else
DATABASE_URL, else the local server (postgresql://localhost:5432/evidencerag). The
retriever's models are loaded once, on the device the experiment recorded, or on
--device: the paragraph vectors stay the recorded ones, and only the question is
encoded, and the reranker run, there. Then the server listens on http://127.0.0.1:8000,
reachable from this computer only and without authentication. In a container, compose.yaml
starts it with --host 0.0.0.0 and publishes it on this computer's 127.0.0.1 only.
The documentation of the API is at http://127.0.0.1:8000/docs. A question:
    curl -s http://127.0.0.1:8000/ask -H 'content-type: application/json' \\
      -d '{"paper_id": "1909.00694", "question": "What is the seed lexicon?"}'

A request whose response is stored costs nothing; this one is a train question asked
word for word. A new request is sent to the Claude API at standard prices, about
$0.015 a question with Claude Opus 5.5, and only while this process has spent less than
--budget-usd (default $1). With --offline the API is never called. Credentials come
from `ant auth login` (or ANTHROPIC_API_KEY); online, the server does not start
without them.

Every question is logged to the database's queries table, with its status, outcome,
cost and times, but not the answer. GET /health says whether the database answers. If
it stops answering, questions get 503 until it is back; the server needs no restart.
Needs the api, db, dense and claude extras. Run from the repository root.
"""

import argparse
import logging
import sys
from pathlib import Path

from evidencerag import ask
from evidencerag.provenance import git_state
from evidencerag.retrieval import RETRIEVERS

HOST = "127.0.0.1"
EXTRAS = 'python -m pip install -e ".[api,db,dense,claude]"'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", type=Path, help="a recorded answer experiment")
    parser.add_argument(
        "--budget-usd",
        type=float,
        default=1.0,
        help="the most this process may spend on new requests (default 1)",
    )
    parser.add_argument(
        "--offline", action="store_true", help="never call the Claude API"
    )
    parser.add_argument(
        "--device",
        choices=RETRIEVERS["dense"].options["device"],
        help="where the retriever's models run (default: as recorded); the paragraph "
        "vectors stay the recorded ones",
    )
    parser.add_argument(
        "--host",
        default=HOST,
        help=f"the address to listen on (default {HOST}, this computer only); "
        "0.0.0.0 only inside a container, whose port Docker publishes on 127.0.0.1",
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--database-url", help="default: DATABASE_URL, else local")
    args = parser.parse_args()

    try:
        import uvicorn

        from evidencerag import database as db
        from evidencerag.api import create_app
    except ImportError as error:
        sys.exit(f"{error}; install the extras: {EXTRAS}")
    try:
        service = ask.load_service(
            args.experiment,
            database_url=db.database_url(args.database_url),
            budget_usd=args.budget_usd,
            offline=args.offline,
            device=args.device,
        )
    except ImportError as error:
        sys.exit(f"{error}; install the extras: {EXTRAS}")
    except (FileNotFoundError, ValueError, db.DatabaseError) as error:
        sys.exit(str(error))
    queries = db.QueryLog(service.database, git_state())
    # Warnings, such as a question that could not be logged, as uvicorn prints its own.
    logging.basicConfig(format="%(levelname)s:  %(name)s: %(message)s")
    paying = "offline" if args.offline else f"budget ${args.budget_usd:.2f}"
    print(
        f"{service.setting.experiment}: {len(service.papers):,} papers of train and "
        f"dev from {service.database.where}, which logs each question; {paying}; "
        f"models on {', '.join(service.devices)}",
        flush=True,
    )
    uvicorn.run(create_app(service, queries), host=args.host, port=args.port)


if __name__ == "__main__":
    main()

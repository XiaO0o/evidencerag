"""Serve POST /ask with the setting of a recorded answer experiment.

Usage:
    python scripts/serve.py experiments/2026-12-11_answers-opus-v1-k10
    python scripts/serve.py experiments/<id> --budget-usd 0.5
    python scripts/serve.py experiments/<id> --offline

Loads the papers of train and dev and the retriever's models once, then listens on
http://127.0.0.1:8000, reachable from this computer only and without authentication.
The documentation of the API is at http://127.0.0.1:8000/docs. A question:
    curl -s http://127.0.0.1:8000/ask -H 'content-type: application/json' \\
      -d '{"paper_id": "1909.00694", "question": "What is the seed lexicon?"}'

A request whose response is stored costs nothing; this one is a train question asked
word for word. A new request is sent to the Claude API at standard prices, about
$0.015 a question with Claude Opus 5.5, and only while this process has spent less than
--budget-usd (default $1). With --offline the API is never called. Credentials come
from `ant auth login` (or ANTHROPIC_API_KEY). Needs the api, dense and claude extras.
Run from the repository root.
"""

import argparse
import sys
from pathlib import Path

from evidencerag import ask
from evidencerag.qasper_source import VERSION

HOST = "127.0.0.1"
EXTRAS = 'python -m pip install -e ".[api,dense,claude]"'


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
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--processed", type=Path, default=Path("data/processed") / f"qasper-v{VERSION}"
    )
    args = parser.parse_args()

    try:
        import uvicorn

        from evidencerag.api import create_app
    except ImportError as error:
        sys.exit(f"{error}; install the extras: {EXTRAS}")
    try:
        service = ask.load_service(
            args.experiment,
            args.processed,
            budget_usd=args.budget_usd,
            offline=args.offline,
        )
    except ImportError as error:
        sys.exit(f"{error}; install the extras: {EXTRAS}")
    except (FileNotFoundError, ValueError) as error:
        sys.exit(str(error))
    paying = "offline" if args.offline else f"budget ${args.budget_usd:.2f}"
    print(
        f"{service.setting.experiment}: {len(service.papers):,} papers of train and "
        f"dev, {paying}",
        flush=True,
    )
    uvicorn.run(create_app(service), host=HOST, port=args.port)


if __name__ == "__main__":
    main()

"""Let LangSmith score each new trace of the agent.

Usage:
    python scripts/watch_agent.py ENVIRONMENT                  from now on
    python scripts/watch_agent.py ENVIRONMENT --since DATE     and those since DATE, once

ENVIRONMENT is where the traces are. "local" has those of scripts/ask_agent.py --trace, and
"production" those of scripts/trace_questions.py.

The score is called "usable". It is 1 if the question was answered with a citation or declined,
and 0 if not (src/evidencerag/agent/usable.py). LangSmith computes it, two or three minutes
after the end of a trace. This computer does not have to be on. It costs nothing, and no model
is asked.

What is sent to LangSmith is the code of the score. Run this again after a change to it. DATE
is for a new environment only: LangSmith scores old traces when it is first told to score them,
and not later.

The key, LANGSMITH_API_KEY, is read from .env (see .env.example), or from the shell if it is
set there. Run from the repository root, with the agent extra installed.
"""

import argparse
import asyncio
import os
import sys
from datetime import datetime

from dotenv import load_dotenv
from langsmith import APIError
from langsmith.utils import LangSmithError

from evidencerag.agent import tracing, watch
from evidencerag.ask import AskError

ENVIRONMENTS = ("local", "development", "staging", "production")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("environment", choices=ENVIRONMENTS, help="which traces")
    parser.add_argument(
        "--since",
        type=lambda text: datetime.fromisoformat(text).astimezone(),
        metavar="DATE",
        help="score the traces since this day too, such as 2026-12-27",
    )
    args = parser.parse_args()

    # What the shell already sets is kept.
    load_dotenv(".env")
    if not os.environ.get("LANGSMITH_API_KEY"):
        sys.exit("LANGSMITH_API_KEY is not set: put it in .env (see .env.example)")
    try:
        tracing.check_agent()
        new = asyncio.run(watch.score_traces(args.environment, args.since))
    except (AskError, APIError, LangSmithError) as error:
        sys.exit(str(error))
    if new:
        old = f", and those since {args.since:%Y-%m-%d}" if args.since else ""
        print(f"LangSmith scores each new trace in {args.environment!r}{old}.")
    else:
        print(f"LangSmith scores {args.environment!r} already. The code is up to date.")
        if args.since:
            print(
                "Old traces can be scored only when this is set up for the first time."
            )


if __name__ == "__main__":
    main()

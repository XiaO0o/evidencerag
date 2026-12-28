"""Let LangSmith score each new trace of the agent, and say when too many are bad.

Usage:
    python scripts/watch_agent.py ENVIRONMENT                    score them from now on
    python scripts/watch_agent.py ENVIRONMENT --since DATE       and those since DATE, once
    python scripts/watch_agent.py ENVIRONMENT --notify ADDRESS   and send messages there

ENVIRONMENT is where the traces are. "local" has those of scripts/ask_agent.py --trace, and
"production" those of scripts/trace_questions.py.

The score is called "usable". It is 1 if the question was answered with a citation or declined,
and 0 if not (src/evidencerag/agent/usable.py). LangSmith computes it, two or three minutes
after the end of a trace. This computer does not have to be on. It costs nothing, and no model
is asked. DATE is for a new environment only: LangSmith scores old traces when it is first
told to score them, and not later.

A message is sent when the mean score of the last 60 minutes is below 0.9. ADDRESS is a web
address that takes messages, such as https://ntfy.sh/NAME. Choose a NAME that nobody can guess:
whoever knows it can read the messages. They have the score and links to LangSmith, and no
question, answer or text of a paper.

Run this again after a change to the score or to the limit, or with another ADDRESS.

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


async def set_up(environment: str, since: datetime | None, address: str | None) -> None:
    """Make the evaluator and the alert in LangSmith, and say what is there now."""
    if await watch.score_traces(environment, since):
        old = f", and those since {since:%Y-%m-%d}" if since else ""
        print(f"LangSmith scores each new trace in {environment!r}{old}.")
    else:
        print(f"LangSmith scores {environment!r} already. The code is up to date.")
        if since:
            print("Old traces can be scored only when this is first set up.")
    if address:
        new = await watch.send_alerts(environment, address)
        print("The alert is", "set up." if new else "up to date.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("environment", choices=ENVIRONMENTS, help="which traces")
    parser.add_argument(
        "--since",
        type=lambda text: datetime.fromisoformat(text).astimezone(),
        metavar="DATE",
        help="score the traces since this day too, such as 2026-12-27",
    )
    parser.add_argument(
        "--notify", metavar="ADDRESS", help="where a message goes if too many are bad"
    )
    args = parser.parse_args()

    # What the shell already sets is kept.
    load_dotenv(".env")
    if not os.environ.get("LANGSMITH_API_KEY"):
        sys.exit("LANGSMITH_API_KEY is not set: put it in .env (see .env.example)")
    try:
        tracing.check_agent()
        asyncio.run(set_up(args.environment, args.since, args.notify))
    except (AskError, APIError, LangSmithError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()

"""Ask the agent questions about open papers, and compare their costs with LangSmith's.

Usage:
    python scripts/trace_questions.py

The papers are those under CC BY or CC0 that the agent is not going to be evaluated on
(evidencerag.agent.open_papers), and the questions are those of QASPER. Each question is a
conversation of its own. It is recorded in LangSmith, in the Production environment of the
agent there (docs/usage.md).

Every question means paid requests to the Claude API. The script asks you once, before the
first one, and stops when --budget dollars are spent. What it got is kept in
data/agent-runs/open-papers.json. A question that is in this file is not asked again, so
after an interruption, run the script again.

At the end the script reads from LangSmith what each conversation cost by its count, and
prints the ones that differ. This is free.

The keys, ANTHROPIC_API_KEY and LANGSMITH_API_KEY, are read from .env (see .env.example),
or from the shell if they are set there. Run from the repository root, with the agent
extra installed.
"""

import argparse
import asyncio
import json
import math
import os
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid7

import anthropic
from dotenv import load_dotenv

from evidencerag.agent import run as runs
from evidencerag.agent import tracing
from evidencerag.agent.build import build_agent
from evidencerag.agent.open_papers import OUTSIDE_SAMPLE
from evidencerag.ask import AskError, check_budget
from evidencerag.evaluation import load_annotations
from evidencerag.qasper_source import VERSION
from evidencerag.retrieval import load_corpus, make_retriever

# The recorded experiment whose BM25 the agent searches with.
RETRIEVAL = Path("experiments/2026-11-17_bm25-combined")
RECORD = Path("data/agent-runs/open-papers.json")
ENVIRONMENT = "production"


def ask(agent, papers: dict[str, list[dict]], question: dict) -> dict:
    """Ask one question in a conversation of its own, and give what is kept of it."""
    paper_id, conversation = question["paper_id"], str(uuid7())
    run = runs.ask_agent(
        agent,
        papers,
        paper_id,
        question["question"],
        conversation,
        trace_to=ENVIRONMENT,
    )
    return {
        "question_id": question["question_id"],
        "question": question["question"],
        "thread_id": runs.thread_of(paper_id, conversation),
        "outcome": run.outcome,
        "answer": run.answer.text,
        "evidence": run.answer.evidence,
        "usage": run.usage,
        "cost_usd": run.cost_usd,
    }


def save(record: dict) -> None:
    """Write what was asked. Git ignores the file: answers can quote a paper."""
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(record, ensure_ascii=False, indent=1)
    RECORD.write_text(text + "\n", encoding="utf-8")


async def differences(asked: list[dict], since: datetime) -> list[tuple]:
    """The conversations with another cost in LangSmith, each with that cost.

    A conversation is missing there until about a minute after its end. So this looks
    again every 15 seconds, for up to two minutes.
    """
    found = []
    for wait in (0, *[15] * 8):
        await asyncio.sleep(wait)
        costs = await tracing.costs(ENVIRONMENT, since)
        found = [
            (run, costs.get(run["thread_id"]))
            for run in asked
            if not math.isclose(
                run["cost_usd"], costs.get(run["thread_id"]) or 0, abs_tol=1e-9
            )
        ]
        if not found:
            break
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--budget",
        type=float,
        default=0.15,
        help="dollars for all questions together (default: %(default)s)",
    )
    parser.add_argument(
        "--processed", type=Path, default=Path("data/processed") / f"qasper-v{VERSION}"
    )
    args = parser.parse_args()

    corpus_path = args.processed / "corpus-train.jsonl"
    if not corpus_path.exists():
        sys.exit(f"{corpus_path} not found; run scripts/process_qasper.py first")
    papers = load_corpus(corpus_path)
    questions = [
        question
        for question in load_annotations(args.processed / "annotations-train.jsonl")
        if question["paper_id"] in OUTSIDE_SAMPLE
    ]
    record = {"began": datetime.now(UTC).isoformat(), "runs": []}
    if RECORD.exists():
        record = json.loads(RECORD.read_text(encoding="utf-8"))
    asked = record["runs"]
    done = {run["question_id"] for run in asked}
    left = [question for question in questions if question["question_id"] not in done]

    # What the shell already sets is kept.
    load_dotenv(".env")
    for key in ("ANTHROPIC_API_KEY", "LANGSMITH_API_KEY"):
        if not os.environ.get(key):
            sys.exit(f"{key} is not set: put it in .env (see .env.example)")
    try:
        check_budget(args.budget)
        tracing.check_agent()
    except (AskError, ValueError) as error:
        sys.exit(str(error))

    spent = sum(run["cost_usd"] for run in asked)
    if left and spent < args.budget:
        print(
            f"{len(left)} questions to ask, with paid requests to {runs.MODEL}. "
            f"Spent: ${spent:.4f}. It stops at ${args.budget}."
        )
        if input("Ask them? [y/N] ").strip().lower() != "y":
            sys.exit("Nothing was sent.")
        config = json.loads((RETRIEVAL / "config.json").read_text(encoding="utf-8"))
        retriever = make_retriever(config["retriever"])
        agent = build_agent(runs.claude_model(), papers, retriever)
        try:
            for question in left:
                if spent >= args.budget:
                    print(f"Stopped: ${spent:.4f} is spent.")
                    break
                run = ask(agent, papers, question)
                asked.append(run)
                save(record)
                spent += run["cost_usd"]
                print(
                    f"{len(asked):3} of {len(questions)}  ${run['cost_usd']:.6f}  "
                    f"{run['outcome']:15}  {run['question']}"
                )
        except anthropic.AnthropicError as error:
            sys.exit(f"the Claude API failed: {error}\nRun the script again to go on.")
        finally:
            # Traces are sent in the background. Without this, the last could be lost.
            tracing.client().flush(timeout=30)
    if not asked:
        return

    outcomes = Counter(run["outcome"] for run in asked)
    print(f"\n{len(asked)} questions, ${spent:.6f} in all: {dict(outcomes)}")
    print("Reading the costs from LangSmith. This can take two minutes.")
    found = asyncio.run(differences(asked, datetime.fromisoformat(record["began"])))
    print(f"LangSmith counts the same cost for {len(asked) - len(found)} of them.")
    for run, cost in found:
        there = "nothing" if cost is None else f"${cost:.6f}"
        print(f"  {run['question_id']}: ${run['cost_usd']:.6f} here, {there} there")


if __name__ == "__main__":
    main()

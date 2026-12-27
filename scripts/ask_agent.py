"""Ask the LangChain agent one or more questions about a paper of the train split.

Usage:
    python scripts/ask_agent.py 1908.04531 "How large was the dataset of Danish comments?"
    python scripts/ask_agent.py 1908.04531 "How large ...?" "And which sites are they from?"
    python scripts/ask_agent.py 1908.04531 --deep "Write a brief of this paper."

The agent (evidencerag.agent) searches the paper with BM25, as often as it needs, and
then answers. Every search means one more paid request to the Claude API, so it asks
you before it sends a question. With --yes it does not ask.

Several questions are one conversation: the agent remembers the earlier ones, so a later
question can refer to them. The conversation is forgotten when the script ends. Once it
has cost --budget dollars, no more requests are sent.

With --deep the agent is the one in evidencerag.agent.deep. It answers questions too, and
can write a one-page brief of the paper. It needs the deep extra.

It prints what the agent searched for and what it found, the tokens of each request, the
answer with the IDs of the paragraphs it cites, and the cost. The whole conversation is
written to data/agent-runs/, so that a paid run can be read again.

With --trace each question is also recorded in LangSmith, in the Local environment of the
agent there. A trace holds text of the paper, so this works only for papers under CC BY or
CC0. It begins before you are asked whether to send the question to Claude.

The key, ANTHROPIC_API_KEY, is read from .env (see .env.example), or from the shell if it
is set there, and with --trace also LANGSMITH_API_KEY. Run from the repository root, with
the agent extra installed.
"""

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid7

import anthropic
from dotenv import load_dotenv
from langchain_core.messages import messages_to_dict

from evidencerag.agent import run as runs
from evidencerag.agent import tracing
from evidencerag.agent.build import build_agent, new_memory, read_answer
from evidencerag.agent.middleware import BUDGET_USD, MAX_REQUESTS
from evidencerag.ask import AskError, check_budget
from evidencerag.qasper_source import VERSION
from evidencerag.retrieval import load_corpus, make_retriever

# The recorded experiment whose BM25 the agent searches with.
RETRIEVAL = Path("experiments/2026-11-17_bm25-combined")
RUNS_DIR = Path("data/agent-runs")


def show(run: runs.Run) -> None:
    """Print a run: its requests and searches, the answer, and the cost."""
    for message in run.messages:
        # A message without tokens is not Claude's: the agent's budget was spent.
        if message.type == "ai" and message.usage_metadata:
            tokens = message.usage_metadata
            cached = tokens["input_token_details"].get("cache_read", 0)
            print(
                f"request: {tokens['input_tokens']:,} tokens in, {cached:,} of them from "
                f"the cache, {tokens['output_tokens']:,} out"
            )
            for call in message.tool_calls:
                print(f"  {call['name']}: {', '.join(map(str, call['args'].values()))}")
        elif message.type == "tool" and message.name == "search_paper":
            print(f"  found: {', '.join(message.artifact or []) or 'nothing'}")
    print(f"\n{run.outcome}: {run.answer.text or '(no answer)'}")
    if run.answer.evidence:
        print(f"cites: {', '.join(run.answer.evidence)}")
    print(f"cost: ${run.cost_usd:.6f}")


def approve(asked: dict) -> bool:
    """Ask in the terminal. Only y is a yes; no terminal to ask in is a no."""
    try:
        answer = input(f"{asked['question']} Spent: ${asked['spent_usd']:.4f}. [y/N] ")
    except EOFError:
        print()
        return False
    return answer.strip().lower() == "y"


def keep(path: Path, paper_id: str, asked: list[tuple[str, runs.Run]]) -> None:
    """Write the conversation so far. Git ignores the file: it holds text of the paper."""
    record = {
        "paper_id": paper_id,
        "runs": [
            {
                "question": question,
                "outcome": run.outcome,
                "answer": run.answer.text,
                "evidence": run.answer.evidence,
                "usage": run.usage,
                "cost_usd": run.cost_usd,
                "messages": messages_to_dict(run.messages),
            }
            for question, run in asked
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paper_id")
    parser.add_argument("questions", nargs="+", metavar="question")
    parser.add_argument(
        "--deep", action="store_true", help="ask the agent that can also write a brief"
    )
    parser.add_argument("--yes", action="store_true", help="send without asking")
    parser.add_argument(
        "--trace", action="store_true", help="record the questions in LangSmith"
    )
    parser.add_argument(
        "--budget",
        type=float,
        default=BUDGET_USD,
        help="dollars for the conversation (default: %(default)s)",
    )
    parser.add_argument(
        "--processed", type=Path, default=Path("data/processed") / f"qasper-v{VERSION}"
    )
    args = parser.parse_args()

    corpus_path = args.processed / "corpus-train.jsonl"
    if not corpus_path.exists():
        sys.exit(f"{corpus_path} not found; run scripts/process_qasper.py first")
    papers = load_corpus(corpus_path)
    try:
        for question in args.questions:
            runs.check(papers, args.paper_id, question)
        check_budget(args.budget)
        if args.trace:
            tracing.check_open(args.paper_id)
    except (AskError, ValueError) as error:
        sys.exit(str(error))
    build, read, memory, most = build_agent, read_answer, new_memory(), MAX_REQUESTS
    if args.deep:
        # Imported only here: the other agent does not need its extra.
        from evidencerag.agent import deep

        build, read, most = deep.build_deep_agent, deep.read_points, deep.MAX_REQUESTS
        memory = new_memory(deep.Points)
    print(
        f"At most {len(args.questions) * most} requests to {runs.MODEL}, and none "
        f"once the conversation has cost ${args.budget}."
    )

    # What the shell already sets is kept.
    load_dotenv(".env")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set: put it in .env (see .env.example)")
    if args.trace:
        if not os.environ.get("LANGSMITH_API_KEY"):
            sys.exit("LANGSMITH_API_KEY is not set: put it in .env (see .env.example)")
        try:
            tracing.check_agent()
        except AskError as error:
            sys.exit(str(error))
    config = json.loads((RETRIEVAL / "config.json").read_text(encoding="utf-8"))
    retriever = make_retriever(config["retriever"])
    agent = build(
        runs.claude_model(),
        papers,
        retriever,
        budget_usd=args.budget,
        ask_first=not args.yes,
        checkpointer=memory,
    )
    path = RUNS_DIR / f"{datetime.now(UTC):%Y%m%dT%H%M%S}_{args.paper_id}.json"
    # LangSmith keeps traces from earlier days, so no two conversations may share an ID.
    conversation = str(uuid7())
    trace_to = "local" if args.trace else None
    asked = []
    for question in args.questions:
        print(f"\n{question}")
        try:
            run = runs.ask_agent(
                agent,
                papers,
                args.paper_id,
                question,
                conversation,
                approve=approve,
                read=read,
                trace_to=trace_to,
            )
        except anthropic.AnthropicError as error:
            sys.exit(f"the Claude API failed: {error}")
        finally:
            # Traces are sent in the background. Without this, the last could be lost.
            if trace_to:
                tracing.client().flush(timeout=30)
        if run.outcome == "not_approved":
            print("Not sent.")
            continue
        show(run)
        asked.append((question, run))
        keep(path, args.paper_id, asked)
    if asked:
        total = sum(run.cost_usd for _, run in asked)
        print(f"\n${total:.6f} in all. Kept in {path}")


if __name__ == "__main__":
    main()

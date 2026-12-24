"""Ask the LangChain agent one question about a paper of the train split.

Usage:
    python scripts/ask_agent.py 1908.04531 "How large was the dataset of Danish comments?"
    python scripts/ask_agent.py 1908.04531 "How large was the dataset of Danish comments?" --yes

The agent (evidencerag.agent) searches the paper with BM25, as often as it needs, and
then answers. Every search means one more paid request to the Claude API. Without --yes
the script only says how many requests that can be, and sends nothing.

It prints what the agent searched for and what it found, the tokens of each request, the
answer with the IDs of the paragraphs it cites, and the cost. The whole conversation is
kept under data/agent-runs/, so that a paid run can be read again.

The key, ANTHROPIC_API_KEY, is read from .env (see .env.example), or from the shell if it
is set there. Run from the repository root, with the agent extra installed.
"""

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import anthropic
from dotenv import load_dotenv
from langchain_core.messages import messages_to_dict

from evidencerag.agent import run as runs
from evidencerag.agent.build import build_agent
from evidencerag.ask import AskError
from evidencerag.qasper_source import VERSION
from evidencerag.retrieval import load_corpus, make_retriever

# The recorded experiment whose BM25 the agent searches with.
RETRIEVAL = Path("experiments/2026-11-17_bm25-combined")
RUNS_DIR = Path("data/agent-runs")
# One request of the baseline to the same model, on average and at standard prices
# (experiments/2026-12-11_answers-haiku-v1-k10-sample).
REQUEST_USD = 0.0004


def show(run: runs.Run) -> None:
    """Print a run: its requests and searches, the answer, and the cost."""
    for message in run.messages:
        if message.type == "ai":
            tokens = message.usage_metadata
            print(
                f"request: {tokens['input_tokens']:,} tokens in, "
                f"{tokens['output_tokens']:,} out"
            )
            for call in message.tool_calls:
                print(f"  search: {call['args']}")
        elif message.type == "tool":
            print(f"  found:  {', '.join(message.artifact or []) or 'nothing'}")
    print(f"\n{run.outcome}: {run.answer.text or '(no answer)'}")
    if run.answer.evidence:
        print(f"cites: {', '.join(run.answer.evidence)}")
    print(f"cost: ${run.cost_usd:.6f}")


def keep(run: runs.Run, paper_id: str, question: str) -> Path:
    """Write a run to RUNS_DIR, which Git ignores: it holds text of the paper."""
    asked_at = datetime.now(UTC)
    record = {
        "asked_at": asked_at.isoformat(timespec="seconds"),
        "paper_id": paper_id,
        "question": question,
        "outcome": run.outcome,
        "answer": run.answer.text,
        "evidence": run.answer.evidence,
        "usage": run.usage,
        "cost_usd": run.cost_usd,
        "messages": messages_to_dict(run.messages),
    }
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = RUNS_DIR / f"{asked_at:%Y%m%dT%H%M%S}_{paper_id}.json"
    path.write_text(
        json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paper_id")
    parser.add_argument("question")
    parser.add_argument("--yes", action="store_true", help="send the question")
    parser.add_argument(
        "--processed", type=Path, default=Path("data/processed") / f"qasper-v{VERSION}"
    )
    args = parser.parse_args()

    corpus_path = args.processed / "corpus-train.jsonl"
    if not corpus_path.exists():
        sys.exit(f"{corpus_path} not found; run scripts/process_qasper.py first")
    papers = load_corpus(corpus_path)
    try:
        runs.first_message(papers, args.paper_id, args.question)
    except AskError as error:
        sys.exit(str(error))
    requests = runs.MAX_ROUNDS + 1
    print(
        f"At most {requests} requests to {runs.MODEL}, about ${REQUEST_USD} each: "
        f"${requests * REQUEST_USD:.4f}."
    )
    if not args.yes:
        print("Nothing sent. Add --yes to ask.")
        return

    # What the shell already sets is kept.
    load_dotenv(".env")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set: put it in .env (see .env.example)")
    config = json.loads((RETRIEVAL / "config.json").read_text(encoding="utf-8"))
    retriever = make_retriever(config["retriever"])
    agent = build_agent(runs.claude_model(), papers, retriever)
    try:
        run = runs.ask_agent(agent, papers, args.paper_id, args.question)
    except anthropic.AnthropicError as error:
        sys.exit(f"the Claude API failed: {error}")
    show(run)
    print(f"kept in {keep(run, args.paper_id, args.question)}")


if __name__ == "__main__":
    main()

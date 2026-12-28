"""Score the agent's answers against the annotators', as an experiment of LangSmith.

Usage:
    python scripts/evaluate_agent.py [--upload]

The questions are those of the split "practice" of the dataset in LangSmith
(scripts/upload_dataset.py). The agent has answered them before: scripts/trace_questions.py
keeps its answers in data/agent-runs/open-papers.json. So nothing is asked again, and no
request goes to the Claude API.

The scores are computed on this computer and printed: the mean over all questions, and over
each kind of question. This is free, and nothing is sent to LangSmith.

With --upload, LangSmith keeps the experiment, with a trace for each question: the question,
the agent's answer and the scores. It keeps these traces for at least 180 days, and takes
$0.0025 for each. The script says what that comes to, and asks you before.

The key, LANGSMITH_API_KEY, is read from .env (see .env.example), or from the shell if it
is set there. Run from the repository root, with the agent extra installed.
"""

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

from dotenv import load_dotenv
from langsmith.utils import LangSmithError

from evidencerag import answer_scoring as scoring
from evidencerag.agent import evaluate, tracing

RECORD = Path("data/agent-runs/open-papers.json")
# What LangSmith takes for keeping a trace longer than 14 days, in dollars, beyond the price
# of the trace itself (langchain.com/pricing, December 2026). It does so with every trace of
# an experiment.
PRICE = 0.0025


def mean(rows: list[dict], key: str) -> float:
    found = [
        result.score
        for row in rows
        for result in row["evaluation_results"]["results"]
        if result.key == key
    ]
    # If an evaluator fails, LangSmith logs the error and goes on without the score.
    if len(found) != len(rows) or None in found:
        sys.exit(f"{key} is missing for some questions; the error is above")
    return sum(found) / len(found)


def show(rows: list[dict]) -> None:
    """Print the scores of an experiment."""
    kinds = {}
    for row in rows:
        kinds.setdefault(row["example"].metadata["answer_type"], []).append(row)
    print(f"\n{'':27}questions  answer_f1  evidence_f1  words")
    for kind, members in [("all", rows), *sorted(kinds.items())]:
        answer, evidence, words = (
            mean(members, key) for key in (*scoring.METRICS, "words")
        )
        print(f"{kind:27}{len(members):9}{answer:11.1%}{evidence:13.1%}{words:7.1f}")
    # LangSmith computes these too, but its results do not give them out.
    for share in evaluate.declined(
        [row["run"].outputs for row in rows], [row["example"].outputs for row in rows]
    ):
        print(f"{share['key']}: {share['score']:.1%}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--upload", action="store_true", help="keep the experiment in LangSmith (paid)"
    )
    args = parser.parse_args()

    if not RECORD.exists():
        sys.exit(f"{RECORD} not found; run scripts/trace_questions.py first")
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    runs = record["runs"]

    # What the shell already sets is kept.
    load_dotenv(".env")
    if not os.environ.get("LANGSMITH_API_KEY"):
        sys.exit("LANGSMITH_API_KEY is not set: put it in .env (see .env.example)")
    try:
        examples = evaluate.questions("practice")
    except LangSmithError as error:
        sys.exit(f"{error}\nIs the dataset there? See scripts/upload_dataset.py")
    answered = {run["question_id"] for run in runs}
    missing = [e for e in examples if e.metadata["question_id"] not in answered]
    if missing:
        sys.exit(
            f"{len(missing)} of {len(examples)} questions have no answer in {RECORD}; "
            "run scripts/trace_questions.py again"
        )

    if args.upload:
        print(
            f"{len(examples)} questions. LangSmith keeps their traces for at least 180 "
            f"days and takes ${len(examples) * PRICE:.2f} for that."
        )
        if input("Upload the experiment? [y/N] ").strip().lower() != "y":
            sys.exit("Nothing was sent.")
    # LangSmith says so each time that nothing is to be uploaded.
    warnings.filterwarnings("ignore", "'upload_runs' parameter is in beta")
    day = record["began"][:10]
    try:
        rows = evaluate.experiment(
            evaluate.kept(runs),
            examples,
            f"agent-{day}",
            upload=args.upload,
            about={
                "models": sorted({model for run in runs for model in run["usage"]}),
                "answered_on": day,
            },
        )
    except LangSmithError as error:
        sys.exit(str(error))
    finally:
        # Traces are sent in the background. Without this, the last could be lost.
        tracing.client().flush(timeout=30)
    show(rows)


if __name__ == "__main__":
    main()

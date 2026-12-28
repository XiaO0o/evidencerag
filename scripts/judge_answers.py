"""Judge answers with a model: does each say the same as an annotator's answer?

Usage:
    python scripts/judge_answers.py NAME ANSWERS [ANSWERS ...] [--budget USD]

ANSWERS are answers to questions of the train split that are there already. It is the name
of a version of the agent, whose answers scripts/evaluate_agent.py keeps in
data/agent-runs/ANSWERS.json, or that of a recorded experiment, whose answers are in
data/experiments/ANSWERS/predictions.jsonl.

NAME is the name of this version of the judge, such as "first". Its judgments are kept in
data/judgments/NAME.json, so the same answer is never paid for twice, and after an
interruption, run the script again. After a change to what the judge is told, take another
name: the script does not mix the judgments of two versions.

Code decides what needs no judge. The other answers are paid requests to the Claude API.
The script says what they come to, and asks you once. It stops when the judgments of this
name have cost --budget dollars.

It prints how many of the answers are correct. Nothing goes to LangSmith.

The key, ANTHROPIC_API_KEY, is read from .env (see .env.example), or from the shell if it is
set there. Run from the repository root, with the agent extra installed.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from evidencerag import evaluation as ev
from evidencerag.agent import compare, judge
from evidencerag.agent import run as runs
from evidencerag.agent.evaluate import Stopped
from evidencerag.ask import AskError, check_budget
from evidencerag.qasper_source import VERSION

ANSWERS = Path("data/agent-runs")
EXPERIMENTS = Path("data/experiments")
FOLDER = Path("data/judgments")
# What a judgment costs, in dollars: a guess, until some have been paid for.
COST = 0.0002


def read(name: str) -> dict[str, dict]:
    """Answers by the ID of their question. An empty one is a question that was declined."""
    path = ANSWERS / f"{name}.json"
    if path.exists():
        kept = json.loads(path.read_text(encoding="utf-8"))["runs"]
        return {run["question_id"]: {"answer": run["answer"]} for run in kept}
    path = EXPERIMENTS / name / "predictions.jsonl"
    if not path.exists():
        sys.exit(f"there are no answers with the name {name!r}")
    records = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    return {
        record["question_id"]: {"answer": "" if record["refused"] else record["answer"]}
        for record in records
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", help="the name of this version of the judge")
    parser.add_argument("answers", nargs="+", help="which answers to judge")
    parser.add_argument(
        "--budget",
        type=float,
        default=0.02,
        help="dollars for all judgments of this name together (default: %(default)s)",
    )
    parser.add_argument(
        "--processed", type=Path, default=Path("data/processed") / f"qasper-v{VERSION}"
    )
    args = parser.parse_args()
    try:
        check_budget(args.budget)
        path = FOLDER / f"{args.name}.json"
        judgments = judge.Judgments(path, judge.version())
    except (AskError, ValueError) as error:
        sys.exit(str(error))

    asked = {name: read(name) for name in args.answers}
    questions = {
        question["question_id"]: question
        for question in ev.load_annotations(args.processed / "annotations-train.jsonl")
    }
    # What the judge, as an evaluator, is given for each answer.
    cases = {
        name: [
            (
                {"question": questions[question_id]["question"]},
                answer,
                {"answers": compare.right_answers(questions[question_id])},
            )
            for question_id, answer in answers.items()
        ]
        for name, answers in asked.items()
    }
    to_judge = {
        judge.case_text(*case)
        for members in cases.values()
        for case in members
        if judge.decided(*case[1:]) is None
    }
    if left := sum(judgments.find(text) is None for text in to_judge):
        # What the shell already sets is kept.
        load_dotenv(".env")
        if not os.environ.get("ANTHROPIC_API_KEY"):
            sys.exit("ANTHROPIC_API_KEY is not set: put it in .env (see .env.example)")
        print(
            f"{left} answers to judge, with paid requests to {runs.MODEL}: about "
            f"${left * COST:.2f}. It stops at ${args.budget}."
        )
        if input("Go on? [y/N] ").strip().lower() != "y":
            sys.exit("Nothing was sent.")

    correct = judge.make_judge(runs.claude_model(), judgments, args.budget)
    print(f"\n{'answers':50}questions  by code  judged  correct")
    try:
        for name, members in cases.items():
            by_code = sum(judge.decided(*case[1:]) is not None for case in members)
            right = sum(correct(*case)["score"] for case in members)
            print(
                f"{name:50}{len(members):9}{by_code:9}{len(members) - by_code:8}"
                f"{right / len(members):9.1%}"
            )
    except Stopped as reason:
        sys.exit(
            f"Stopped: {reason}.\n{len(judgments.runs)} judgments are kept in {path}. "
            "Run the script again to go on."
        )
    print(
        f"\nThe judgments cost ${judgments.spent_usd:.4f}, and are kept in {path}."
        if judgments.runs
        else "\nCode decided all of them."
    )


if __name__ == "__main__":
    main()

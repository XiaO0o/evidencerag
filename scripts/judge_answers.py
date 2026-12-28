"""Judge answers with a model: does each say the same as an annotator's answer?

Usage:
    python scripts/judge_answers.py NAME ANSWERS [ANSWERS ...] [--budget USD] [--labels FILE]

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

With --labels, it also compares the judgments with a person's labels of some of the answers
(scripts/label_answers.py). It prints the answers on which the two differ, and writes the
result to NAME.json next to FILE, without any text of a paper.

The key, ANTHROPIC_API_KEY, is read from .env (see .env.example), or from the shell if it is
set there. Run from the repository root, with the agent extra installed.
"""

import argparse
import json
import os
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv

from evidencerag import evaluation as ev
from evidencerag.agent import answers, judge
from evidencerag.agent import run as runs
from evidencerag.agent.evaluate import Stopped
from evidencerag.ask import AskError, check_budget
from evidencerag.provenance import git_state
from evidencerag.qasper_source import VERSION

FOLDER = Path("data/judgments")
# What a judgment costs, in dollars: a little more than the mean of the first 37.
COST = 0.00014


def labelled(content: dict, cases: dict[str, dict[str, judge.Case]]) -> dict:
    """The cases that have a person's label, if they are among those to be judged."""
    if content["answers"] not in cases:
        sys.exit(f"the labels are for the answers with the name {content['answers']!r}")
    members = cases[content["answers"]]
    found = {question_id: members.get(question_id) for question_id in content["labels"]}
    if (
        None in found.values()
        or judge.checksum(found.values()) != content["cases_sha256"]
    ):
        sys.exit("the answers are not the same any more as those that were labelled")
    return found


def check(
    labels: dict[str, bool], cases: dict[str, judge.Case], correct: Callable
) -> dict:
    """Compare the judge with a person, and print the answers on which they differ."""
    judged = {question_id: correct(*cases[question_id]) for question_id in labels}
    scores = {question_id: one["score"] for question_id, one in judged.items()}
    found = judge.agreement(labels, scores)
    print(
        f"\nOf {found['answers']} answers that a person labelled, the judge says the same of "
        f"{found['same']:.0%}.\nIt is too kind to {found['too_kind']} and too strict with "
        f"{found['too_strict']}."
    )
    # Which answers they differ on, with what the judge says of each.
    differ = {
        question_id: score
        for question_id, score in scores.items()
        if score != labels[question_id]
    }
    for question_id, score in differ.items():
        print(
            f"\n{question_id}: the person says {labels[question_id]}, the judge {score}\n"
            f"{judge.case_text(*cases[question_id])}\n"
            f"The judge's reason: {judged[question_id]['comment']}"
        )
    return found | {"differ": differ}


def record(path: Path, content: dict) -> None:
    """Write a result once. If it is there, it has to be the same."""
    if not path.exists():
        path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
        print(f"\nRecorded in {path}.")
    elif json.loads(path.read_text(encoding="utf-8"))["result"] == content["result"]:
        print(f"\nThe same as recorded in {path}.")
    else:
        sys.exit(f"\nThis is NOT what is recorded in {path}.")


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
        "--labels", type=Path, metavar="FILE", help="a person's labels to compare with"
    )
    parser.add_argument(
        "--processed", type=Path, default=Path("data/processed") / f"qasper-v{VERSION}"
    )
    args = parser.parse_args()
    questions = ev.load_annotations(args.processed / "annotations-train.jsonl")
    try:
        check_budget(args.budget)
        path = FOLDER / f"{args.name}.json"
        judgments = judge.Judgments(path, judge.version())
        cases = {
            name: judge.cases(answers.read(name), questions) for name in args.answers
        }
    except (AskError, ValueError) as error:
        sys.exit(str(error))
    if args.labels:
        labels = json.loads(args.labels.read_text(encoding="utf-8"))
        with_label = labelled(labels, cases)
    to_judge = {
        judge.case_text(*case)
        for members in cases.values()
        for case in members.values()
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
            by_code = sum(
                judge.decided(*case[1:]) is not None for case in members.values()
            )
            right = sum(correct(*case)["score"] for case in members.values())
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
    if args.labels:
        content = {
            "judge": args.name,
            "checked_at": datetime.now(UTC).isoformat(timespec="seconds"),
            **git_state(),
            "version": judge.version(),
            "labels": args.labels.name,
            "result": check(labels["labels"], with_label, correct),
            "judgments": {
                "began": judgments.kept["began"],
                "cost_usd": judgments.spent_usd,
            },
        }
        record(args.labels.with_name(f"{args.name}.json"), content)


if __name__ == "__main__":
    main()

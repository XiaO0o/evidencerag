"""Let a person label answers in LangSmith, to check the judge with.

Usage:
    python scripts/label_answers.py ANSWERS                 draw 20 answers, make the queue
    python scripts/label_answers.py ANSWERS --save FILE     write the labels to FILE

ANSWERS are answers to questions of the train split, given by their name as for
scripts/judge_answers.py. They have to be about papers under CC BY or CC0.

The first command draws 20 of the answers that take a judge: ten from the half with the lower
Answer-F1, and ten from the other half. It puts them into an annotation queue in LangSmith,
which is called "ANSWERS, to label". The questions, the annotators' answers and the answers to
check leave this computer. This is free.

Label all of them there, before you ask the judge (scripts/judge_answers.py). The queue shows
the rule to go by. It is the one that the judge is given.

The second command reads the labels and writes them to FILE, such as
experiments/2026-12-27_judge/labels.json. The file has IDs and labels, and no text of a paper.
It is written once, when all 20 are there.

The key, LANGSMITH_API_KEY, is read from .env (see .env.example), or from the shell if it is
set there. Run from the repository root, with the agent extra installed.
"""

import argparse
import asyncio
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv
from langsmith import APIError
from langsmith.utils import LangSmithError

from evidencerag import evaluation as ev
from evidencerag.agent import answers, judge, labels, tracing
from evidencerag.ask import AskError
from evidencerag.qasper_source import VERSION

FOLDER = Path("data/labels")
PER_HALF = 10
SEED = 0


def make(name: str, cases: dict[str, judge.Case], path: Path) -> None:
    """Draw answers, put them into a queue, and write down which trace is which."""
    to_judge = {
        question_id: case
        for question_id, case in cases.items()
        if judge.decided(*case[1:]) is None
    }
    if len(to_judge) < 2 * PER_HALF:
        sys.exit(f"only {len(to_judge)} answers take a judge: too few to draw from")
    drawn = labels.draw(to_judge, PER_HALF, SEED)
    sent = labels.send([to_judge[question_id] for question_id in drawn])
    queue = f"{name}, to label"
    record = {
        "queue": queue,
        "queue_id": asyncio.run(labels.make_queue(queue, sent)),
        "drawn": {"from": len(to_judge), "per_half": PER_HALF, "seed": SEED},
        # Which question the trace is about.
        "traces": {
            one["run_id"]: question_id
            for one, question_id in zip(sent, drawn, strict=True)
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"{len(drawn)} answers are in the annotation queue {queue!r} of LangSmith.")


def save(name: str, cases: dict[str, judge.Case], path: Path, target: Path) -> None:
    """Read the labels, and write them to `target` if none is missing."""
    record = json.loads(path.read_text(encoding="utf-8"))
    given = labels.read_labels(record["traces"])
    if missing := len(record["traces"]) - len(given):
        sys.exit(f"{missing} of {len(record['traces'])} answers have no label yet")
    # By ID, and not in the order of the queue.
    given = dict(sorted(given.items()))
    content = {
        "labelled_by": "the author, in an annotation queue of LangSmith",
        "read_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "answers": name,
        # The labels are for these very answers, and no others with the same name.
        "cases_sha256": judge.checksum([cases[question_id] for question_id in given]),
        "drawn": record["drawn"],
        "rule": judge.RULE,
        "labels": given,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    print(f"{sum(given.values())} of {len(given)} are labelled correct: {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("answers", help="which answers to label")
    parser.add_argument("--save", type=Path, metavar="FILE", help="read the labels")
    parser.add_argument(
        "--processed", type=Path, default=Path("data/processed") / f"qasper-v{VERSION}"
    )
    args = parser.parse_args()
    path = FOLDER / f"{args.answers}.json"
    if args.save is None and path.exists():
        sys.exit(f"there is a queue for these answers already ({path})")
    if args.save and not path.exists():
        sys.exit(
            "there is no queue for these answers yet: run this without --save first"
        )
    if args.save and args.save.exists():
        sys.exit(f"{args.save} already exists, and labels are not overwritten")

    # What the shell already sets is kept.
    load_dotenv(".env")
    if not os.environ.get("LANGSMITH_API_KEY"):
        sys.exit("LANGSMITH_API_KEY is not set: put it in .env (see .env.example)")
    try:
        questions = ev.load_annotations(args.processed / "annotations-train.jsonl")
        cases = judge.cases(answers.read(args.answers), questions)
        if args.save:
            save(args.answers, cases, path, args.save)
        else:
            tracing.check_agent()
            make(args.answers, cases, path)
    except (AskError, APIError, LangSmithError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()

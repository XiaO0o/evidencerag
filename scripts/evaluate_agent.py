"""Score the agent's answers against the annotators', as an experiment of LangSmith.

Usage:
    python scripts/evaluate_agent.py [--ask NAME] [--budget USD] [--upload]
    python scripts/evaluate_agent.py --ask NAME --split comparison [--budget USD]

The questions are those of the split "practice" of the dataset in LangSmith
(scripts/upload_dataset.py). The agent is improved with these. The split "comparison" is
for the comparison with the fixed flow (scripts/compare_agent.py), and for nothing else.

Without --ask, the answers are those from before: scripts/trace_questions.py keeps them in
data/agent-runs/open-papers.json. Nothing is asked again, and no request goes to the Claude
API.

With --ask, the agent answers the questions as it is now. These are paid requests to the
Claude API. NAME is the name of this version, such as "short-answers", and its answers are
kept in data/agent-runs/NAME.json. A question that has an answer there is not asked again,
so after an interruption, run the script again. After a change to the agent's prompt, take
another name: the script does not mix the answers of two versions. It stops when the
answers have cost --budget dollars.

The scores are computed on this computer and printed: the mean over all questions, and over
each kind of question. This is free, and nothing is sent to LangSmith.

With --upload, LangSmith keeps the experiment, with a trace for each question: the question,
the answer and the scores, and what the agent did, if it was asked now. It keeps these
traces for at least 180 days, and takes $0.0025 for each.

Before it spends anything, the script says what it comes to, and asks you once.

The keys, LANGSMITH_API_KEY and for --ask also ANTHROPIC_API_KEY, are read from .env (see
.env.example), or from the shell if they are set there. Run from the repository root, with
the agent extra installed.
"""

import argparse
import json
import os
import re
import sys
import warnings
from collections.abc import Callable
from pathlib import Path

from dotenv import load_dotenv
from langsmith.schemas import Example
from langsmith.utils import LangSmithError

from evidencerag import answer_scoring as scoring
from evidencerag.agent import evaluate, tracing
from evidencerag.agent import run as runs
from evidencerag.agent.answers import Answers
from evidencerag.agent.build import build_agent
from evidencerag.ask import AskError, check_budget
from evidencerag.qasper_source import VERSION
from evidencerag.retrieval import load_corpus, make_retriever

FOLDER = Path("data/agent-runs")
BEFORE = FOLDER / "open-papers.json"
# The recorded experiment whose BM25 the agent searches with.
RETRIEVAL = Path("experiments/2026-11-17_bm25-combined")
# What a question cost on average, in dollars (docs/agent_notes.md, "53 questions").
COST = 0.0007
# What LangSmith takes for keeping a trace longer than 14 days, in dollars, beyond the price
# of the trace itself (langchain.com/pricing, December 2026). It does so with every trace of
# an experiment.
PRICE = 0.0025


def name(text: str) -> str:
    """The name of a version, which is also that of a file."""
    if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", text):
        raise argparse.ArgumentTypeError("use small letters, digits and hyphens")
    return text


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


def without_answer(examples: list[Example], answers: list[dict]) -> int:
    answered = {run["question_id"] for run in answers}
    return sum(e.metadata["question_id"] not in answered for e in examples)


def from_before(examples: list[Example]) -> tuple[Callable, str, dict]:
    """The answers of scripts/trace_questions.py: what gives them, a name, and more."""
    if not BEFORE.exists():
        sys.exit(f"{BEFORE} not found; run scripts/trace_questions.py first")
    record = json.loads(BEFORE.read_text(encoding="utf-8"))
    if missing := without_answer(examples, record["runs"]):
        sys.exit(
            f"{missing} of {len(examples)} questions have no answer in {BEFORE}; "
            "run scripts/trace_questions.py again"
        )
    day = record["began"][:10]
    models = {model for run in record["runs"] for model in run["usage"]}
    about = {"models": sorted(models), "answered_on": day}
    return evaluate.kept(record["runs"]), f"agent-{day}", about


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--ask",
        metavar="NAME",
        type=name,
        help="ask the agent as it is now, and keep its answers under this name (paid)",
    )
    parser.add_argument(
        "--split",
        choices=("practice", "comparison"),
        default="practice",
        help="which questions (default: %(default)s)",
    )
    parser.add_argument(
        "--budget",
        type=float,
        default=0.06,
        help="dollars for all answers of this name together (default: %(default)s)",
    )
    parser.add_argument(
        "--upload", action="store_true", help="keep the experiment in LangSmith (paid)"
    )
    parser.add_argument(
        "--processed", type=Path, default=Path("data/processed") / f"qasper-v{VERSION}"
    )
    args = parser.parse_args()
    if args.split == "comparison" and not args.ask:
        parser.error("--split comparison needs --ask: there are no answers from before")

    # What the shell already sets is kept.
    load_dotenv(".env")
    keys = ["LANGSMITH_API_KEY"]
    if args.ask:
        keys.append("ANTHROPIC_API_KEY")
    for key in keys:
        if not os.environ.get(key):
            sys.exit(f"{key} is not set: put it in .env (see .env.example)")
    try:
        examples = evaluate.questions(args.split)
    except LangSmithError as error:
        sys.exit(f"{error}\nIs the dataset there? See scripts/upload_dataset.py")

    prices = []
    if args.ask:
        path = FOLDER / f"{args.ask}.json"
        config = json.loads((RETRIEVAL / "config.json").read_text(encoding="utf-8"))
        try:
            check_budget(args.budget)
            answers = Answers(path, runs.version() | {"retriever": config["retriever"]})
        except (AskError, ValueError) as error:
            sys.exit(str(error))
        if left := without_answer(examples, answers.runs):
            prices.append(
                f"{left} questions to ask, with paid requests to {runs.MODEL}: about "
                f"${left * COST:.2f}. It stops at ${args.budget}."
            )
        papers = load_corpus(args.processed / "corpus-train.jsonl")
        agent = build_agent(
            runs.claude_model(), papers, make_retriever(config["retriever"])
        )
        target = evaluate.live(agent, papers, answers, args.budget)
        title = f"agent-{args.ask}"
        # LangSmith shows the first two in its table of experiments.
        about = {
            "models": [runs.MODEL],
            "prompts": [args.ask],
            "answered_on": answers.kept["began"][:10],
        }
    else:
        target, title, about = from_before(examples)
    if args.upload:
        prices.append(
            f"{len(examples)} questions. LangSmith keeps their traces for at least 180 "
            f"days and takes ${len(examples) * PRICE:.2f} for that."
        )
    if prices:
        print("\n".join(prices))
        if input("Go on? [y/N] ").strip().lower() != "y":
            sys.exit("Nothing was sent.")

    # LangSmith says so each time that nothing is to be uploaded.
    warnings.filterwarnings("ignore", "'upload_runs' parameter is in beta")
    try:
        rows = evaluate.experiment(
            target, examples, title, upload=args.upload, about=about
        )
    except evaluate.Stopped as reason:
        print(f"Stopped: {reason}.")
        if args.upload:
            print("The experiment in LangSmith is not complete: delete it there.")
        sys.exit(
            f"{len(answers.runs)} answers are kept in {path}. Run the script again to go on."
        )
    except LangSmithError as error:
        sys.exit(str(error))
    finally:
        # Traces are sent in the background. Without this, the last could be lost.
        tracing.client().flush(timeout=30)
    show(rows)
    if args.ask:
        print(f"\nThe answers cost ${answers.spent_usd:.4f}, and are kept in {path}.")


if __name__ == "__main__":
    main()

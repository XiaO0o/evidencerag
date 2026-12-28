"""Compare the agent's answers with those of the fixed flow to the same questions.

Usage:
    python scripts/compare_agent.py experiments/<id>            # compare and record
    python scripts/compare_agent.py experiments/<id> --verify   # compare again, write nothing

Nothing is asked here, so this is free. The folder's config.json says what is compared:
- `sample`: the papers whose questions were asked (experiments/samples/);
- `answers`: the agent's answers, data/agent-runs/<answers>.json, which
  scripts/evaluate_agent.py --ask has written;
- `compare_with`: recorded experiments of the fixed flow. Their stored answers must still
  give their recorded results.

The answers are scored with QASPER's definitions (evidencerag.answer_scoring), and compared
question by question (evidencerag.agent.compare).

Recording adds results.json and run.json to the folder, with scores, counts and costs. The
answers can quote paper text, so they go to data/experiments/<id>/predictions.jsonl, which
is not committed. A recorded comparison is not overwritten. Run from the repository root.
LangChain is not needed.
"""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from evidencerag import answer_runs, samples
from evidencerag import answer_scoring as scoring
from evidencerag import evaluation as ev
from evidencerag.agent import compare
from evidencerag.provenance import git_state
from evidencerag.qasper_source import VERSION, sha256_of
from evidencerag.retrieval import load_corpus

KEYS = {
    "description",
    "prediction",
    "split",
    "sample",
    "answers",
    "compare_with",
    "bootstrap",
}


def read_json(path: Path) -> dict:
    if not path.exists():
        sys.exit(f"{path} not found")
    return json.loads(path.read_text(encoding="utf-8"))


def read_config(folder: Path) -> dict:
    config = read_json(folder / "config.json")
    if set(config) != KEYS:
        sys.exit(f"{folder / 'config.json'}: its keys must be {sorted(KEYS)}")
    if config["split"] != "train":
        sys.exit("the agent is only compared on train (docs/data_notes.md)")
    return config


def percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def points(metric: dict) -> str:
    low, high = metric["ci95"]
    return (
        f"{100 * metric['difference']:+.1f} [{100 * low:+.1f}, {100 * high:+.1f}], "
        f"{metric['outcome']}"
    )


def show(results: dict) -> None:
    """Print the results as two tables in markdown."""
    print("| | Answer-F1 | Evidence-F1 | Evidence found | Declined | $ a question |")
    print("| --- | --- | --- | --- | --- | --- |")
    agent = {name: results["metrics"][name]["value"] for name in scoring.METRICS}
    rows = [("agent", agent, results)]
    for name, other in results["fixed_flow"].items():
        fixed = {key: other["metrics"][key]["fixed_flow"] for key in scoring.METRICS}
        rows.append((name, fixed, other))
    for name, scores, row in rows:
        given = row["evidence_given"]
        print(
            f"| {name} | {percent(scores['answer_f1'])} | {percent(scores['evidence_f1'])} "
            f"| {given['given']} of {given['questions']} | {row['refused']} "
            f"| {row['cost_usd_per_question']:.5f} |"
        )
    print("\n| The agent against | Answer-F1 | Evidence-F1 |")
    print("| --- | --- | --- |")
    for name, other in results["fixed_flow"].items():
        cells = [points(other["metrics"][key]) for key in scoring.METRICS]
        print(f"| {name} | {' | '.join(cells)} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", type=Path, help="folder containing config.json")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--processed", type=Path, default=Path("data/processed") / f"qasper-v{VERSION}"
    )
    args = parser.parse_args()
    experiment_id = args.experiment.resolve().name
    folder = args.experiment.resolve().parent
    results_path = args.experiment / "results.json"
    config = read_config(args.experiment)
    if results_path.exists() and not args.verify:
        sys.exit(f"{results_path} already exists, and a record is not overwritten")

    answers_path = Path("data/agent-runs") / f"{config['answers']}.json"
    answers = read_json(answers_path)
    corpus_path = args.processed / f"corpus-{config['split']}.jsonl"
    annotations_path = args.processed / f"annotations-{config['split']}.jsonl"
    units = {
        unit["paragraph_id"]: unit
        for paper in load_corpus(corpus_path).values()
        for unit in paper
    }
    sample = samples.load(config["sample"], folder / "samples")
    questions = samples.select(ev.load_annotations(annotations_path), sample)
    asked = {run["question_id"] for run in answers["runs"]}
    if missing := sum(question["question_id"] not in asked for question in questions):
        sys.exit(f"{missing} of {len(questions)} questions have no answer yet")

    records = compare.scored(answers["runs"], questions, units)
    of_sample = {record["question_id"] for record in records}
    runs = [run for run in answers["runs"] if run["question_id"] in of_sample]
    bootstrap = config["bootstrap"]["samples"], config["bootstrap"]["seed"]
    results = {"experiment": experiment_id, "split": config["split"]}
    results |= scoring.summarise(records, *bootstrap, split=config["split"])
    results |= {
        "evidence_given": compare.evidence_given(records),
        "refused": sum(record["refused"] for record in records),
        "requests_per_question": ev.mean([run["requests"] for run in runs]),
        "cost_usd": sum(run["cost_usd"] for run in runs),
        "cost_usd_per_question": ev.mean([run["cost_usd"] for run in runs]),
        "fixed_flow": {},
    }
    for name in config["compare_with"]:
        recorded = read_json(folder / name / "config.json")
        try:
            stored = answer_runs.recorded_predictions(folder / name, recorded)
        except ValueError as error:
            sys.exit(str(error))
        results["fixed_flow"][name] = compare.against(records, stored, *bootstrap)
    show(results)

    if args.verify:
        if found := ev.differences(read_json(results_path), results):
            sys.exit(f"DIFFERS from {results_path}:\n  " + "\n  ".join(found))
        print(f"\nIdentical to the recorded {results_path}.")
        return

    state = git_state()
    if state["uncommitted_code_changes"]:
        print("\nWARNING: code files have uncommitted changes; run.json says so.")
    run = {
        "experiment": experiment_id,
        "compared_at": datetime.now(UTC).isoformat(timespec="seconds"),
        **state,
        "answers": {
            "file": answers_path.as_posix(),
            "sha256": sha256_of(answers_path),
            "began": answers["began"],
        },
        # What the agent was when it answered: its model, its instructions and its search.
        "agent": answers["version"],
        "data": {
            "corpus_sha256": sha256_of(corpus_path),
            "annotations_sha256": sha256_of(annotations_path),
        },
    }
    output = Path("data/experiments") / experiment_id / "predictions.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(record, ensure_ascii=False) + "\n" for record in records]
    output.write_text("".join(lines), encoding="utf-8")
    for path, content in ((results_path, results), (args.experiment / "run.json", run)):
        path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    print(f"\nrecorded {results_path} and run.json; the answers are in {output}")


if __name__ == "__main__":
    main()

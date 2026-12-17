"""Pair an answer experiment with the run it is compared with, within groups of questions.

Usage:
    python scripts/compare_answer_groups.py experiments/<id>

The groups are those of the compared run, `compare_with` in the config: answerable
questions by whether that run's answerer was given an annotated evidence paragraph
(given, not given, or no text evidence), then unanswerable and disputed questions. A
question therefore stays in one group whatever this run gave it. Within each group the
two runs are paired as in results.json: the differences of Answer-F1 and Evidence-F1
with 95% intervals from resampling papers, and how many questions went up, went down
or stayed. Each group also counts the questions both runs gave the same paragraphs in
the same order, and its contribution: the points it adds to the difference over all
questions. The contributions of the groups sum to that difference.

Reads the stored predictions of both runs (data/experiments/<id>/predictions.jsonl).
Each must give its run's results.json, and together they must give the recorded
comparison. Writes comparison_by_group.json in the experiment folder; running it again
writes the same file. Costs nothing. Run from the repository root.
"""

import argparse
import json
import sys
from pathlib import Path

from evidencerag import answer_scoring as scoring
from evidencerag import claude_answers as claude
from evidencerag import evaluation as ev

STORED_DIR = Path("data/experiments")
METRIC_NAMES = {"answer_f1": "Answer-F1", "evidence_f1": "Evidence-F1"}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def stored_run(folder: Path) -> tuple[dict, list[dict], dict | None]:
    """A recorded run's config, its stored predictions and its recorded comparison.

    Stops unless the stored predictions give the run's results.json.
    """
    experiment_id = folder.resolve().name
    results_path = folder / "results.json"
    if not results_path.exists():
        sys.exit(f"{results_path} not found: compare only recorded runs")
    path = STORED_DIR / experiment_id / "predictions.jsonl"
    if not path.exists():
        sys.exit(f"{path} not found; it is written when the run is recorded")
    config = read_json(folder / "config.json")
    with path.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    samples, seed = config["bootstrap"]["samples"], config["bootstrap"]["seed"]
    recomputed = {"experiment": experiment_id, "split": config["split"]}
    recomputed |= scoring.summarise(records, samples, seed, split=config["split"])
    generated = [r["generation"] for r in records if "generation" in r]
    if generated:
        recomputed["generation"] = claude.summarise_generation(generated)
    recorded = read_json(results_path)
    comparison = recorded.pop("comparison", None)
    found = ev.differences(recorded, recomputed)
    if found:
        sys.exit(
            f"the stored predictions of {experiment_id} do not give its results.json:"
            "\n  " + "\n  ".join(found)
        )
    return config, records, comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "experiment", type=Path, help="a recorded answer experiment with compare_with"
    )
    args = parser.parse_args()

    config, records, comparison = stored_run(args.experiment)
    if "compare_with" not in config or comparison is None:
        sys.exit(f"{args.experiment} is not compared with another run")
    baseline_id = config["compare_with"]
    _, baseline, _ = stored_run(args.experiment.parent / baseline_id)
    by_question = {r["question_id"]: r for r in baseline}
    if any(r["question_id"] not in by_question for r in records):
        sys.exit(f"{baseline_id} did not answer every question of this run")
    paired = [by_question[r["question_id"]] for r in records]
    samples, seed = config["bootstrap"]["samples"], config["bootstrap"]["seed"]
    overall = {"with": baseline_id} | scoring.recorded_comparison(
        records, paired, samples, seed, split=config["split"]
    )
    found = ev.differences(comparison, overall)
    if found:
        sys.exit(
            "the stored predictions do not give the recorded comparison:\n  "
            + "\n  ".join(found)
        )

    groups = scoring.compare_by_group(records, paired, samples, seed)
    experiment_id = args.experiment.resolve().name
    result = {"experiment": experiment_id, "compared_with": baseline_id}
    result["groups"] = groups
    path = args.experiment / "comparison_by_group.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(f"{experiment_id} against {baseline_id}, in the groups of {baseline_id}:")
    for name, group in groups.items():
        if not group["questions"]:
            print(f"  {name}: no questions")
            continue
        print(
            f"  {name}: {group['questions']:,} questions, "
            f"{group['same_context']:,} given the same paragraphs"
        )
        for metric, label in METRIC_NAMES.items():
            values, paired_metric = group["values"][metric], group["metrics"][metric]
            low, high = paired_metric["ci95"]
            print(
                f"    {label:<11} {100 * values['baseline']:5.1f} -> "
                f"{100 * values['here']:5.1f}  "
                f"{100 * paired_metric['difference']:+5.1f} "
                f"[{100 * low:+.1f}, {100 * high:+.1f}]  "
                f"adds {100 * group['contribution'][metric]:+.1f}"
            )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

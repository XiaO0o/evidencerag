"""Score a recorded answer experiment with the official QASPER evaluator, and compare.

Usage:
    python scripts/check_official_scores.py experiments/<id>

Runs qasper_evaluator.py --text_evidence_only, as downloaded and verified by
scripts/download_qasper.py, in a separate isolated Python process. It reads the
experiment's data/experiments/<id>/official_predictions.jsonl and the released split
file. Its Answer F1, Evidence F1 and Answer F1 by type are compared with the
experiment's results.json, and both sets of numbers are written to official_check.json
in the experiment folder. Exits with an error if a number differs by more than 1e-9.

The official evaluator scores every question of the file it is given, and a question
without a prediction scores 0. For an experiment on a sample of papers it is therefore
given a copy of the released file that holds only those papers
(data/experiments/<id>/official_gold.json). Run from the repository root.
"""

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from evidencerag import evaluation as ev
from evidencerag import samples
from evidencerag.qasper_source import ARCHIVES, VERSION, verify

RAW_DIR = Path("data/raw") / f"qasper-v{VERSION}"
EVALUATOR = "qasper_evaluator.py"
TOLERANCE = 1e-9


def recorded_digest(name: str) -> str:
    return next(a.members[name] for a in ARCHIVES if name in a.members)


def ours(results: dict) -> dict:
    """Our numbers, under the official names. An empty type scores 0 there."""
    return {
        "Answer F1": results["metrics"]["answer_f1"]["value"],
        "Answer F1 by type": {
            kind: 0.0 if group["value"] is None else group["value"]
            for kind, group in results["answer_f1_by_type"].items()
        },
        "Evidence F1": results["metrics"]["evidence_f1"]["value"],
        "Missing predictions": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", type=Path, help="a recorded answer experiment")
    args = parser.parse_args()

    experiment_id = args.experiment.resolve().name
    results_path = args.experiment / "results.json"
    if not results_path.exists():
        sys.exit(f"{results_path} not found: check only a recorded run")
    results = json.loads(results_path.read_text(encoding="utf-8"))
    predictions = (
        Path("data/experiments") / experiment_id / "official_predictions.jsonl"
    )
    if not predictions.exists():
        sys.exit(f"{predictions} not found; it is written when the run is recorded")
    evaluator = RAW_DIR / EVALUATOR
    gold = RAW_DIR / f"qasper-{results['split']}-v{VERSION}.json"
    for path in (evaluator, gold):
        # Only the file whose content was recorded and read is run.
        verify(path, recorded_digest(path.name))
    config = json.loads((args.experiment / "config.json").read_text(encoding="utf-8"))
    if "sample" in config:
        sample = samples.load(config["sample"])
        released = json.loads(gold.read_text(encoding="utf-8"))
        gold = predictions.parent / "official_gold.json"
        gold.write_text(
            json.dumps({paper: released[paper] for paper in sample["paper_ids"]}),
            encoding="utf-8",
        )

    arguments = [
        evaluator.as_posix(),
        "--predictions",
        predictions.as_posix(),
        "--gold",
        gold.as_posix(),
        "--text_evidence_only",
    ]
    completed = subprocess.run(
        [sys.executable, "-I", *arguments], capture_output=True, text=True, check=False
    )
    if completed.returncode != 0:
        sys.exit(f"the official evaluator failed:\n{completed.stderr}")
    official = json.loads(completed.stdout)
    mine = ours(results)
    found = ev.differences(official, mine, TOLERANCE)

    check = {
        "experiment": experiment_id,
        "checked_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "command": " ".join(["python -I", *arguments]),
        "evaluator_sha256": recorded_digest(EVALUATOR),
        "tolerance": TOLERANCE,
        "official": official,
        "ours": mine,
        "equal": not found,
    }
    (args.experiment / "official_check.json").write_text(
        json.dumps(check, indent=2) + "\n", encoding="utf-8"
    )
    for name in ("Answer F1", "Evidence F1"):
        print(f"  {name:<12} official {official[name]:.6f}   ours {mine[name]:.6f}")
    if found:
        print("DIFFERS from the official evaluator:")
        for line in found:
            print(f"  {line}")
        sys.exit(1)
    print(
        f"Equal to the official evaluator, by type too, within {TOLERANCE:g}; "
        f"wrote {args.experiment / 'official_check.json'}"
    )


if __name__ == "__main__":
    main()

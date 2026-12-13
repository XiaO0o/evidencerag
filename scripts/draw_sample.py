"""Draw a fixed sample of a split's papers, to be committed and named by answer experiments.

Usage:
    python scripts/draw_sample.py --split train --papers 100 --seed 0 --name train-100-papers

Writes experiments/samples/<name>.json. The file holds the paper IDs, drawn once as
evidencerag.samples.METHOD says, and the number of questions they hold by group. An
existing sample is not replaced. Run from the repository root.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from evidencerag import answer_scoring as scoring
from evidencerag import evaluation as ev
from evidencerag import samples
from evidencerag.qasper_source import VERSION


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", default="train")
    parser.add_argument("--papers", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", required=True)
    parser.add_argument(
        "--processed", type=Path, default=Path("data/processed") / f"qasper-v{VERSION}"
    )
    args = parser.parse_args()

    out = samples.path(args.name)
    if out.exists():
        sys.exit(f"{out} already exists; samples are not replaced")
    annotations_path = args.processed / f"annotations-{args.split}.jsonl"
    if not annotations_path.exists():
        sys.exit(f"{annotations_path} not found; run scripts/process_qasper.py first")
    annotations = ev.load_annotations(annotations_path)
    paper_ids = samples.draw(
        [q["paper_id"] for q in annotations], args.papers, args.seed
    )
    sample = {
        "description": (
            f"{args.papers} {args.split} papers, drawn once, on which answer settings "
            f"are chosen before a single run on all of {args.split}."
        ),
        "split": args.split,
        "papers": args.papers,
        "seed": args.seed,
        "method": samples.METHOD,
        "questions": {},
        "paper_ids": paper_ids,
    }
    selected = samples.select(annotations, sample)
    groups = Counter(scoring.question_group(q["answers"]) for q in selected)
    sample["questions"] = {"total": len(selected)} | {
        group: groups.get(group, 0) for group in scoring.GROUPS
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sample, indent=2) + "\n", encoding="utf-8")
    print(
        f"wrote {out}: {args.papers} papers, "
        + ", ".join(f"{count:,} {name}" for name, count in sample["questions"].items())
        + " questions"
    )


if __name__ == "__main__":
    main()

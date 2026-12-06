"""Store, for every question of a split, the paragraphs a recorded retrieval experiment ranks first.

Usage:
    python scripts/build_contexts.py experiments/<retrieval experiment> [--depth 20] [--force]

Runs the experiment's retriever on every question of its split, unanswerable ones
included, and keeps the first `depth` paragraph IDs. Before anything is written, the
rankings are compared with the experiment's recorded per-question output
(data/experiments/<id>/per_question.jsonl) over the ranks it holds; any difference stops
the build. Writes
    data/contexts/<id>/<split>.jsonl          question and paper ID, ranked paragraph IDs
    data/contexts/<id>/<split>.manifest.json  depth, data and code versions, time, the check
Nothing here is committed. Existing contexts are kept unless --force is given.
Run from the repository root.
"""

import argparse
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

from evidencerag import contexts as ctx
from evidencerag import evaluation as ev
from evidencerag.provenance import git_state
from evidencerag.qasper_source import VERSION, sha256_of
from evidencerag.retrieval import load_corpus, make_retriever


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", type=Path, help="a recorded retrieval experiment")
    parser.add_argument("--depth", type=int, default=20)
    parser.add_argument(
        "--force", action="store_true", help="rebuild existing contexts"
    )
    parser.add_argument(
        "--processed", type=Path, default=Path("data/processed") / f"qasper-v{VERSION}"
    )
    args = parser.parse_args()

    experiment_id = args.experiment.resolve().name
    if not (args.experiment / "results.json").exists():
        sys.exit(f"{args.experiment} is not a recorded experiment (no results.json)")
    config = json.loads((args.experiment / "config.json").read_text(encoding="utf-8"))
    if "retriever" not in config:
        sys.exit(f"{args.experiment} is not a retrieval experiment")
    split = config["split"]
    recorded_path = Path("data/experiments") / experiment_id / "per_question.jsonl"
    if not recorded_path.exists():
        sys.exit(
            f"{recorded_path} not found: run the experiment once with "
            "scripts/evaluate_retrieval.py so that its rankings can be checked"
        )
    path, manifest_path = ctx.paths(experiment_id, split)
    if manifest_path.exists() and not args.force:
        print(f"{manifest_path} already exists; use --force to rebuild")
        return

    corpus_path = args.processed / f"corpus-{split}.jsonl"
    annotations_path = args.processed / f"annotations-{split}.jsonl"
    corpus = load_corpus(corpus_path)
    annotations = ev.load_annotations(annotations_path)
    with recorded_path.open(encoding="utf-8") as f:
        recorded = [json.loads(line) for line in f]

    state = git_state()
    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    print(
        f"ranking {len(annotations):,} {split} questions with {experiment_id}, "
        f"keeping the first {args.depth} paragraphs"
    )
    retriever = make_retriever(config["retriever"])
    contexts = ctx.build(annotations, corpus, retriever, args.depth)

    found = ctx.differences_from_record(contexts, recorded)
    compared_ranks = max(len(record["retrieved"]) for record in recorded)
    if found:
        print(
            f"{len(found)} of {len(recorded):,} questions differ from {recorded_path}; "
            "nothing written:"
        )
        for line in found[:20]:
            print(f"  {line}")
        sys.exit(1)
    print(
        f"identical to {recorded_path} on all {len(recorded):,} recorded questions, "
        f"over their first {compared_ranks} ranks"
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in contexts:
            f.write(json.dumps(record) + "\n")
    seconds = [record["retrieval_seconds"] for record in contexts]
    manifest = {
        "retrieval_experiment": experiment_id,
        "split": split,
        "depth": args.depth,
        "questions": len(contexts),
        "built_at": started_at,
        **state,
        "python": platform.python_version(),
        "data": {
            "qasper_version": VERSION,
            "corpus_sha256": sha256_of(corpus_path),
            "annotations_sha256": sha256_of(annotations_path),
        },
        "contexts_sha256": sha256_of(path),
        "retrieval_seconds_total": sum(seconds),
        "check": {
            "recorded_questions": len(recorded),
            "compared_ranks": compared_ranks,
            "differences": 0,
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if state["uncommitted_code_changes"]:
        print("WARNING: code files have uncommitted changes; the manifest says so.")
    print(
        f"wrote {path} and its manifest in {sum(seconds) / 60:.1f} min "
        f"of retrieval ({1000 * ev.mean(seconds):.0f} ms per question)"
    )


if __name__ == "__main__":
    main()

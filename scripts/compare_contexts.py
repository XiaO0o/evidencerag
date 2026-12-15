"""Compare retrieval here with the stored contexts, for the questions of a fixed sample.

Usage:
    python scripts/compare_contexts.py experiments/2026-12-11_answers-opus-v1-k10 --device cpu
    python scripts/compare_contexts.py experiments/<id> --sample experiments/samples/<name>.json

The answer experiment's retriever ranks the paragraphs of every train question of the
sample's papers, by default the fixed sample of 100 papers (291 questions), read from
PostgreSQL as the API reads them. Its first k paragraphs (the experiment's k, 10) are
compared, in order, with the stored contexts (data/contexts/). Where they differ, the
request differs from the recorded one, and offline the API cannot answer the question.
The models run on the recorded device, or on --device, such as the CPU of a container;
the paragraph vectors stay the recorded ones.

Writes contexts_comparison.json, or contexts_comparison_<device>.json with --device, to
the experiment folder: the counts, each question that differs with the first rank that
differs, by IDs only, and the retrieval times. Neither the Claude API nor the query log
is used. Needs the db and dense extras. Run from the repository root.
"""

import argparse
import json
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from evidencerag import ask
from evidencerag import contexts as ctx
from evidencerag import evaluation as ev
from evidencerag.provenance import git_state, platform_state
from evidencerag.qasper_source import VERSION
from evidencerag.retrieval import RETRIEVERS

SAMPLE = Path("experiments/samples/train-100-papers.json")
EXTRAS = 'python -m pip install -e ".[db,dense]"'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", type=Path, help="a recorded answer experiment")
    parser.add_argument("--sample", type=Path, default=SAMPLE, help="a sample of train")
    parser.add_argument(
        "--device",
        choices=RETRIEVERS["dense"].options["device"],
        help="where the retriever's models run (default: as recorded)",
    )
    parser.add_argument(
        "--processed", type=Path, default=Path("data/processed") / f"qasper-v{VERSION}"
    )
    parser.add_argument("--database-url", help="default: DATABASE_URL, else local")
    args = parser.parse_args()

    sample = json.loads(args.sample.read_text(encoding="utf-8"))
    if sample["split"] != "train":
        sys.exit(
            f"{args.sample} samples {sample['split']}; contexts are stored for train"
        )
    papers = set(sample["paper_ids"])
    questions = [
        question
        for question in ev.load_annotations(args.processed / "annotations-train.jsonl")
        if question["paper_id"] in papers
    ]
    if len(questions) != sample["questions"]["total"]:
        sys.exit(
            f"{args.sample} counts {sample['questions']['total']} questions, and the "
            f"annotations have {len(questions)} for its papers"
        )
    try:
        from evidencerag import database as db

        service = ask.load_service(
            args.experiment,
            database_url=db.database_url(args.database_url),
            budget_usd=0,
            offline=True,
            device=args.device,
        )
    except ImportError as error:
        sys.exit(f"{error}; install the extras: {EXTRAS}")
    except (FileNotFoundError, ValueError, db.DatabaseError) as error:
        sys.exit(str(error))
    stored, _ = ctx.load(service.setting.retrieval, "train")
    k = service.setting.k

    rows = []
    for question in questions:
        units = service.papers.get(question["paper_id"])
        started = time.perf_counter()
        ranked = service.retriever(units, question["question"], top_k=k)
        seconds = time.perf_counter() - started
        given = [result["paragraph_id"] for result in ranked]
        recorded = stored[question["question_id"]][:k]
        rows.append(
            {
                "question_id": question["question_id"],
                "paper_id": question["paper_id"],
                "first_rank_differing": ctx.first_difference(given, recorded),
                "same_paragraphs": sorted(given) == sorted(recorded),
                "retrieval_seconds": seconds,
            }
        )
    service.database.close()

    differing = [row for row in rows if row["first_rank_differing"] is not None]
    times = [row["retrieval_seconds"] for row in rows]
    comparison = {
        "experiment": service.setting.experiment,
        "checked_at": datetime.now(UTC).isoformat(timespec="seconds"),
        **git_state(),
        "database": service.database.describe(),
        "devices": service.devices,
        "platform": platform_state(),
        "sample": args.sample.name,
        "papers": len(papers),
        "questions": len(rows),
        "k": k,
        "equal": len(rows) - len(differing),
        "other_order": sum(row["same_paragraphs"] for row in differing),
        "other_paragraphs": sum(not row["same_paragraphs"] for row in differing),
        "retrieval_seconds": {
            "median": statistics.median(times),
            "mean": statistics.mean(times),
            "max": max(times),
        },
        "differing": [
            {name: row[name] for name in row if name != "retrieval_seconds"}
            for row in differing
        ],
    }
    name = (
        "contexts_comparison.json"
        if args.device is None
        else f"contexts_comparison_{args.device}.json"
    )
    path = args.experiment / name
    path.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    print(
        f"{comparison['experiment']}: {len(rows)} train questions of {len(papers)} "
        f"papers ({args.sample.name}), models on {', '.join(service.devices)}: "
        f"{comparison['equal']} equal to the stored contexts, "
        f"{comparison['other_order']} in another order, "
        f"{comparison['other_paragraphs']} with other paragraphs"
    )
    print(
        f"  retrieval: median {comparison['retrieval_seconds']['median']:.2f} s, "
        f"max {comparison['retrieval_seconds']['max']:.2f} s"
    )
    for row in differing:
        print(
            f"  {row['question_id']} ({row['paper_id']}): differs from rank "
            f"{row['first_rank_differing']}"
            + ("" if row["same_paragraphs"] else ", other paragraphs")
        )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

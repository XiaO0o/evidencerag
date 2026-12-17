"""Run one retrieval experiment and record it, or re-run it and compare with the record.

Usage:
    python scripts/evaluate_retrieval.py experiments/<id>            # run and record
    python scripts/evaluate_retrieval.py experiments/<id> --verify   # re-run, compare, write nothing

An experiment is a folder holding `config.json`. Recording adds two files to it:
    results.json   metrics, intervals and counts; a pure function of code, data and config
    run.json       code version, data checksums, time and speed of this run
Per-question output goes to data/experiments/<id>/per_question.jsonl (not committed).

A config may name a recorded experiment in `compare_with`. That experiment is re-run
first and must reproduce its own record; results.json then also holds the paired
difference between the two. A config may also hold a `prediction`, written before
the run.

Dev only confirms what was chosen on train (docs/data_notes.md). A dev config must name
the recorded train experiment it repeats in `confirms`, and is refused unless its
retriever, cut-offs and bootstrap settings are identical to that experiment's and its
`compare_with` mirrors the train one.

Test is used once, for the final run of the configuration confirmed on dev. A test
config names in `confirms` the recorded dev experiment it repeats, unchanged, and is
compared with nothing or with the test run of that experiment's baseline. A second
test run of the same dev experiment is refused (evaluation.final_run_problems).

A recorded experiment is not overwritten. Run from the repository root.
"""

import argparse
import json
import platform
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from evidencerag import evaluation as ev
from evidencerag.provenance import git_state
from evidencerag.qasper_source import VERSION, sha256_of
from evidencerag.retrieval import configs_within, load_corpus, make_retriever

CONFIG_KEYS = {"description", "split", "retriever", "ks", "bootstrap"}
OPTIONAL_CONFIG_KEYS = {"prediction", "compare_with", "confirms"}
ALLOWED_SPLITS = ("train", "dev", "test")


def read_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    if not CONFIG_KEYS <= set(config) <= CONFIG_KEYS | OPTIONAL_CONFIG_KEYS:
        sys.exit(
            f"{path}: keys must be {sorted(CONFIG_KEYS)}, optionally with "
            f"{sorted(OPTIONAL_CONFIG_KEYS)}; got {sorted(config)}"
        )
    if config["split"] not in ALLOWED_SPLITS:
        sys.exit(f"{path}: split must be one of {ALLOWED_SPLITS}")
    if ev.PRIMARY_K not in config["ks"]:
        sys.exit(f"{path}: ks must include {ev.PRIMARY_K}")
    if set(config["bootstrap"]) != {"samples", "seed"}:
        sys.exit(f"{path}: bootstrap must have exactly the keys ['samples', 'seed']")
    return config


def milliseconds(records: list[dict]) -> dict:
    ordered = sorted(1000 * record["retrieval_seconds"] for record in records)
    return {
        "mean": ev.mean(ordered),
        "p50": ev.quantile(ordered, 0.5),
        "p95": ev.quantile(ordered, 0.95),
    }


def percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def headline(results: dict) -> str:
    lines = []
    for name in (f"hit@{ev.PRIMARY_K}", f"recall@{ev.PRIMARY_K}"):
        metric = results["metrics"][name]
        low, high = metric["ci95"]
        lines.append(
            f"  {name:<10} {percent(metric['value'])}  (95% interval {percent(low)} to {percent(high)})"
        )
    questions = results["questions"]
    lines.append(
        f"  scored {questions['scored']:,} of {questions['total']:,} questions "
        f"from {results['papers_scored']} papers"
    )
    comparison = results.get("comparison")
    if comparison:
        lines.append(f"  compared with {comparison['with']}:")
        for name in (f"hit@{ev.PRIMARY_K}", f"recall@{ev.PRIMARY_K}"):
            metric = comparison["metrics"][name]
            low, high = metric["ci95"]
            lines.append(
                f"    {name:<10} {points(metric['difference'])} points "
                f"(95% interval {points(low)} to {points(high)})"
            )
        changes = comparison[f"hit@{ev.PRIMARY_K}_changes"]
        lines.append(
            f"    hit@{ev.PRIMARY_K} gained on {changes['gained']:,} questions, "
            f"lost on {changes['lost']:,}"
        )
        if results["split"] == "dev":
            lines.append(
                f"    outcome on dev: {ev.step_outcome(comparison['metrics'])}"
            )
        else:
            rule = "met" if comparison["meets_keep_rule"] else "not met"
            lines.append(f"    keep rule: {rule}")
    return "\n".join(lines)


def packages(retriever: dict) -> dict:
    """Versions of the libraries that can change this method's numbers."""
    names = ["snowballstemmer"]
    if any(c["method"] in ("dense", "rerank") for c in configs_within(retriever)):
        names += ["torch", "sentence-transformers", "transformers", "numpy"]
    return {name: version(name) for name in names}


def embedding_store(retriever: dict, split: str) -> dict | None:
    """For dense retrieval, alone or fused: which stored paragraph vectors were used."""
    # The same dense config may appear more than once; it uses one store.
    dense_configs = list(
        {
            json.dumps(c, sort_keys=True): c
            for c in configs_within(retriever)
            if c["method"] == "dense"
        }.values()
    )
    if not dense_configs:
        return None
    if len(dense_configs) > 1:
        raise NotImplementedError("recording several embedding stores")
    from evidencerag import dense

    parameters = {
        k: v
        for k, v in dense_configs[0].items()
        if k not in ("method", "rank_abstract")
    }
    settings = dense.Settings(**parameters)
    directory = dense.EMBEDDINGS_DIR / settings.store_name()
    manifest = json.loads(
        (directory / f"{split}.manifest.json").read_text(encoding="utf-8")
    )
    return {"directory": directory.as_posix()} | {
        key: manifest[key]
        for key in (
            "built_at",
            "git_commit",
            "uncommitted_code_changes",
            "corpus_sha256",
            "units_truncated",
            "seconds",
        )
    }


def points(value: float) -> str:
    return f"{100 * value:+.1f}"


def check_confirmation(config: dict, experiments_dir: Path) -> None:
    """Stop unless a dev config repeats, unchanged, the train experiment it confirms."""
    if "confirms" not in config:
        sys.exit(
            "A dev experiment only confirms a recorded train experiment, unchanged "
            "(docs/data_notes.md). Name it in `confirms`."
        )
    confirmed_dir = experiments_dir / config["confirms"]
    if not (confirmed_dir / "results.json").exists():
        sys.exit(
            f"{confirmed_dir / 'results.json'} not found: confirm only a recorded run"
        )
    confirmed = read_config(confirmed_dir / "config.json")
    baseline = None
    if "compare_with" in config:
        baseline = read_config(experiments_dir / config["compare_with"] / "config.json")
    problems = ev.confirmation_problems(config, confirmed, baseline)
    if problems:
        sys.exit(
            f"This run does not repeat {config['confirms']} unchanged:\n  "
            + "\n  ".join(problems)
        )
    print(
        f"Confirms {config['confirms']}: same retriever, cut-offs and bootstrap "
        "settings, and the same paired comparison."
    )


def check_final_run(config: dict, experiments_dir: Path, experiment_id: str) -> None:
    """Stop unless a test config is the one final run of a dev confirmation, unchanged."""
    name = config.get("confirms")
    repeated = None
    if name is not None and (experiments_dir / name / "results.json").exists():
        repeated = read_config(experiments_dir / name / "config.json")
    baseline = None
    if "compare_with" in config:
        baseline = read_config(experiments_dir / config["compare_with"] / "config.json")
    others = ev.other_final_runs(experiments_dir, name, experiment_id) if name else []
    problems = ev.final_run_problems(config, repeated, baseline, others)
    if problems:
        sys.exit(
            "Test is used once, for the configuration confirmed on dev "
            "(docs/data_notes.md):\n  " + "\n  ".join(problems)
        )
    print(
        f"Repeats {name} on test: same retriever, cut-offs and bootstrap settings; "
        "the only run on test of that experiment."
    )


def compare_with_baseline(
    config: dict, experiments_dir: Path, annotations: list[dict], corpus: dict, records
) -> dict:
    """Re-run the experiment named in `compare_with`, check it, and compare with it."""
    baseline_id = config["compare_with"]
    baseline_dir = experiments_dir / baseline_id
    baseline_config = read_config(baseline_dir / "config.json")
    baseline_results_path = baseline_dir / "results.json"
    if not baseline_results_path.exists():
        sys.exit(f"{baseline_results_path} not found: compare only with a recorded run")
    for key in ("split", "ks", "bootstrap"):
        if baseline_config[key] != config[key]:
            sys.exit(f"{baseline_id} has a different {key}; the runs cannot be paired")

    baseline_records, not_scored = ev.evaluate(
        annotations, corpus, make_retriever(baseline_config["retriever"]), config["ks"]
    )
    recomputed = {"experiment": baseline_id, "split": config["split"]} | ev.summarise(
        baseline_records,
        not_scored,
        config["ks"],
        config["bootstrap"]["samples"],
        config["bootstrap"]["seed"],
    )
    recorded = json.loads(baseline_results_path.read_text(encoding="utf-8"))
    recorded.pop("comparison", None)
    found = ev.differences(recorded, recomputed)
    if found:
        sys.exit(
            f"{baseline_id} no longer reproduces its record, so it cannot be compared:\n  "
            + "\n  ".join(found)
        )
    return {"with": baseline_id} | ev.compare(
        records,
        baseline_records,
        config["ks"],
        config["bootstrap"]["samples"],
        config["bootstrap"]["seed"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", type=Path, help="folder containing config.json")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="re-run and compare with the recorded results.json; write nothing",
    )
    parser.add_argument(
        "--processed", type=Path, default=Path("data/processed") / f"qasper-v{VERSION}"
    )
    args = parser.parse_args()

    experiment_id = args.experiment.resolve().name
    config_path = args.experiment / "config.json"
    results_path = args.experiment / "results.json"
    if not config_path.exists():
        sys.exit(f"{config_path} not found")
    config = read_config(config_path)

    if args.verify and not results_path.exists():
        sys.exit(f"{results_path} not found: nothing to verify against")
    if not args.verify and results_path.exists():
        sys.exit(
            f"{results_path} already exists. Recorded experiments are not overwritten.\n"
            "Use --verify to re-run and compare, or create a new experiment folder."
        )

    split = config["split"]
    if split == "test":
        check_final_run(config, args.experiment.resolve().parent, experiment_id)
    elif split == "dev" or "confirms" in config:
        check_confirmation(config, args.experiment.resolve().parent)
    corpus_path = args.processed / f"corpus-{split}.jsonl"
    annotations_path = args.processed / f"annotations-{split}.jsonl"
    for path in (corpus_path, annotations_path):
        if not path.exists():
            sys.exit(f"{path} not found; run scripts/process_qasper.py first")

    state = git_state()
    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    corpus = load_corpus(corpus_path)
    annotations = ev.load_annotations(annotations_path)
    retriever = make_retriever(config["retriever"])

    records, not_scored = ev.evaluate(annotations, corpus, retriever, config["ks"])
    results = {"experiment": experiment_id, "split": split} | ev.summarise(
        records,
        not_scored,
        config["ks"],
        config["bootstrap"]["samples"],
        config["bootstrap"]["seed"],
    )
    if "compare_with" in config:
        results["comparison"] = compare_with_baseline(
            config, args.experiment.resolve().parent, annotations, corpus, records
        )

    print(f"{experiment_id} ({split})")
    print(headline(results))

    if args.verify:
        recorded = json.loads(results_path.read_text(encoding="utf-8"))
        found = ev.differences(recorded, results)
        if found:
            print(f"DIFFERS from {results_path}:")
            for line in found:
                print(f"  {line}")
            sys.exit(1)
        print(f"Identical to the recorded {results_path}.")
        return

    if state["uncommitted_code_changes"]:
        print(
            "WARNING: code files have uncommitted changes, so this record does not "
            "correspond to a commit. Commit the code first for a result you intend to keep."
        )

    per_question_path = Path("data/experiments") / experiment_id / "per_question.jsonl"
    per_question_path.parent.mkdir(parents=True, exist_ok=True)
    with per_question_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    run = {
        "experiment": experiment_id,
        "started_at": started_at,
        **state,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages(config["retriever"]),
        "data": {
            "qasper_version": VERSION,
            "corpus_file": corpus_path.name,
            "corpus_sha256": sha256_of(corpus_path),
            "annotations_file": annotations_path.name,
            "annotations_sha256": sha256_of(annotations_path),
        },
        "retrieval_seconds_total": sum(
            record["retrieval_seconds"] for record in records
        ),
        "retrieval_ms_per_question": milliseconds(records),
        "per_question_output": per_question_path.as_posix(),
    }
    store = embedding_store(config["retriever"], split)
    if store is not None:
        run["embeddings"] = store
    results_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (args.experiment / "run.json").write_text(
        json.dumps(run, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"recorded {results_path} and run.json; per-question output in {per_question_path}"
    )


if __name__ == "__main__":
    main()

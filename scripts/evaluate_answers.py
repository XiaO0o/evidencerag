"""Run one answer experiment and record it, or re-run it and compare with the record.

Usage:
    python scripts/evaluate_answers.py experiments/<id>            # run and record
    python scripts/evaluate_answers.py experiments/<id> --verify   # re-run, compare, write nothing

An answer experiment gives each question some paragraphs of its paper, and the paper's
abstract (evidencerag.answer_runs). The paragraphs are the first k of a recorded
retrieval experiment's ranking, built by scripts/build_contexts.py, optionally with the
annotated evidence moved to the top. An answerer returns an answer with citations,
or a refusal. Every question of the experiment is then scored against every annotator
with the official QASPER definitions (evidencerag.answer_scoring). The questions are
all of the split, or those of a committed sample of papers.

A Claude answerer reads its answers from the responses stored by
scripts/generate_answers.py and never calls the API, so a run or a --verify costs
nothing. The script stops if a response is missing. The results of such a run also
hold the outcomes, token usage and cost of its responses.

Recording adds results.json and run.json to the experiment folder. Predictions can
quote paper text, so they go to data/experiments/<id>/ and are not committed:
    predictions.jsonl            one record per question: answer, citations, scores
    official_predictions.jsonl   the same answers in the format qasper_evaluator.py reads

A config may name a recorded answer experiment in `compare_with`. That experiment's
stored predictions are scored again and must reproduce its record. The two are then
paired on this experiment's questions, and results.json also holds the paired
difference. A config may also hold a `prediction`, written before the run.

Settings are chosen on train. On dev, an experiment only confirms a recorded train
experiment, named in `confirms`, and is refused unless it repeats it unchanged
(evidencerag.answer_runs.confirmation_problems). Its results then also hold the outcome
of the paired comparison on dev, and every group's refused share with an interval. Test
is used once, for the final run: a test experiment repeats a recorded dev confirmation,
named in `confirms`, unchanged, and a second test run of the same dev experiment is
refused (evidencerag.answer_runs.final_run_problems, docs/data_notes.md). A recorded
experiment is not overwritten. Run from the repository root.
"""

import argparse
import json
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from evidencerag import answer_runs as runs
from evidencerag import answer_scoring as scoring
from evidencerag import claude_answers as claude
from evidencerag import evaluation as ev
from evidencerag.answerers import make_answerer
from evidencerag.provenance import git_state
from evidencerag.qasper_source import ARCHIVES, VERSION, sha256_of, verify
from evidencerag.responses import RESPONSES_DIR, ResponseStore

RAW_DIR = Path("data/raw") / f"qasper-v{VERSION}"
TYPE_NAMES = {
    "extractive": "extractive",
    "abstractive": "abstractive",
    "boolean": "yes/no",
    "none": "unanswerable",
}


def read_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    problems = runs.config_problems(config)
    if not problems and config["split"] == "dev":
        problems = runs.confirmation_problems(config, path.resolve().parent.parent)
    elif not problems and config["split"] == "test":
        problems = runs.final_run_problems(
            config, path.resolve().parent.parent, path.resolve().parent.name
        )
    if problems:
        sys.exit(f"{path}: " + "\n  ".join(problems))
    return config


def released_split(split: str) -> tuple[Path, dict]:
    """The released split file, checked against its recorded SHA-256, and its content."""
    name = f"qasper-{split}-v{VERSION}.json"
    path = RAW_DIR / name
    verify(path, next(a.members[name] for a in ARCHIVES if name in a.members))
    return path, json.loads(path.read_text(encoding="utf-8"))


def score_answer(
    question_id: str,
    refused: bool,
    answer: str,
    cited: list[str],
    units: dict[str, dict],
    references: dict[str, list[dict]],
) -> dict:
    """Official scores of one answer; a refusal is "Unanswerable" with no evidence."""
    if refused:
        return scoring.score(scoring.REFUSAL, [], references[question_id])
    evidence = [units[paragraph_id]["text"] for paragraph_id in cited]
    return scoring.score(answer, evidence, references[question_id])


def answer_all(
    inputs: runs.RunInputs, answerer, references: dict[str, list[dict]]
) -> list[dict]:
    """Answer and score every question of the run; one record per question."""
    records = []
    for question in inputs.questions:
        question_id, paper_id = question["question_id"], question["paper_id"]
        context_ids = inputs.contexts[question_id]
        abstract = inputs.abstract(question)
        started = time.perf_counter()
        answer = answerer(question["question"], abstract, inputs.context(question))
        seconds = time.perf_counter() - started
        citable = set(context_ids) | ({abstract["paragraph_id"]} if abstract else set())
        outside = [i for i in answer.evidence if i not in citable]
        if outside:
            raise ValueError(f"{question_id}: cites {outside}, which it was not given")
        result = score_answer(
            question_id,
            answer.refused,
            answer.text,
            list(answer.evidence),
            inputs.units,
            references,
        )
        sets = ev.gold_sets(question)
        record = {
            "question_id": question_id,
            "paper_id": paper_id,
            "group": scoring.question_group(question["answers"]),
            "context": context_ids,
            "evidence_in_context": any(gold & set(context_ids) for gold in sets)
            if sets
            else None,
            "refused": answer.refused,
            "answer": answer.text,
            "evidence": list(answer.evidence),
            "answer_type": result["answer_type"],
            "scores": {name: result[name] for name in scoring.METRICS},
            "answer_seconds": seconds,
        }
        if answer.details:
            record["generation"] = answer.details
        records.append(record)
    return records


def rescore(
    stored: list[dict], units: dict[str, dict], references: dict[str, list[dict]]
) -> list[dict]:
    """Stored predictions scored again with the current scorer."""
    records = []
    for record in stored:
        result = score_answer(
            record["question_id"],
            record["refused"],
            record["answer"],
            record["evidence"],
            units,
            references,
        )
        records.append(
            record
            | {
                "answer_type": result["answer_type"],
                "scores": {name: result[name] for name in scoring.METRICS},
            }
        )
    return records


def compare_with_baseline(
    config: dict,
    experiments_dir: Path,
    records: list[dict],
    units: dict[str, dict],
    references: dict[str, list[dict]],
) -> dict:
    """Score the stored predictions of `compare_with` again, check them, and pair."""
    baseline_id = config["compare_with"]
    baseline_dir = experiments_dir / baseline_id
    results_path = baseline_dir / "results.json"
    if not results_path.exists():
        sys.exit(f"{results_path} not found: compare only with a recorded run")
    baseline_config = read_config(baseline_dir / "config.json")
    for key in ("split", "bootstrap"):
        if baseline_config[key] != config[key]:
            sys.exit(f"{baseline_id} has a different {key}; the runs cannot be paired")
    stored_path = Path("data/experiments") / baseline_id / "predictions.jsonl"
    if not stored_path.exists():
        sys.exit(f"{stored_path} not found: the stored predictions are needed to pair")
    with stored_path.open(encoding="utf-8") as f:
        baseline = rescore([json.loads(line) for line in f], units, references)
    samples, seed = config["bootstrap"]["samples"], config["bootstrap"]["seed"]
    recomputed = {"experiment": baseline_id, "split": config["split"]}
    recomputed |= scoring.summarise(baseline, samples, seed, split=config["split"])
    generated = [r["generation"] for r in baseline if "generation" in r]
    if generated:
        recomputed["generation"] = claude.summarise_generation(generated)
    recorded = json.loads(results_path.read_text(encoding="utf-8"))
    recorded.pop("comparison", None)
    found = ev.differences(recorded, recomputed)
    if found:
        sys.exit(
            f"{baseline_id} no longer reproduces its record, so it cannot be compared:\n  "
            + "\n  ".join(found)
        )
    by_question = {record["question_id"]: record for record in baseline}
    if any(record["question_id"] not in by_question for record in records):
        sys.exit(f"{baseline_id} did not answer every question of this run")
    paired = [by_question[record["question_id"]] for record in records]
    return {"with": baseline_id} | scoring.recorded_comparison(
        records, paired, samples, seed, split=config["split"]
    )


def percent(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def points(value: float) -> str:
    return f"{100 * value:+.1f}"


def headline(results: dict) -> str:
    lines = []
    for name, label in (("answer_f1", "Answer-F1"), ("evidence_f1", "Evidence-F1")):
        metric = results["metrics"][name]
        low, high = metric["ci95"]
        lines.append(
            f"  {label:<12} {percent(metric['value'])}  "
            f"(95% interval {percent(low)} to {percent(high)})"
        )
    by_type = ", ".join(
        f"{TYPE_NAMES[kind]} {percent(group['value'])} ({group['questions']:,})"
        for kind, group in results["answer_f1_by_type"].items()
    )
    lines.append(f"  Answer-F1 by type of the best reference: {by_type}")
    refusals = results["refusals"]

    def refused(group: dict) -> str:
        share = group["refused"]
        return percent(None if share is None else share["value"])

    disputed = refusals["disputed"]
    lines.append(
        f"  refused {refused(refusals['unanswerable'])} of "
        f"{refusals['unanswerable']['questions']:,} unanswerable and "
        f"{refused(refusals['answerable'])} of {refusals['answerable']['questions']:,} "
        "answerable questions; "
        + (
            f"{refused(disputed)} of {disputed['questions']:,} disputed"
            if "refused" in disputed
            else f"{disputed['questions']:,} disputed left out"
        )
    )
    lines.append(
        f"  scored {results['questions']['total']:,} questions "
        f"from {results['papers']} papers"
    )
    generation = results.get("generation")
    if generation:
        outcomes = generation["outcomes"]
        failures = generation["failures"]
        lines.append(
            f"  responses: {outcomes['answered']:,} answered with citations, "
            f"{outcomes['answered_uncited']:,} without, {outcomes['declined']:,} "
            f"declined, {failures['count']:,} unusable ({percent(failures['share'])})"
        )
        per_question = generation["tokens"]["per_question"]
        thinking = per_question["thinking_tokens"]
        lines.append(
            f"  tokens per question: {per_question['input_tokens']:,.0f} in, "
            f"{per_question['output_tokens']:,.0f} out"
            + ("" if thinking is None else f" ({thinking:,.0f} of them thinking)")
            + f"; cost ${generation['cost_usd']:.2f}"
        )
    comparison = results.get("comparison")
    if comparison:
        lines.append(f"  compared with {comparison['with']}:")
        for name, label in (("answer_f1", "Answer-F1"), ("evidence_f1", "Evidence-F1")):
            metric = comparison["metrics"][name]
            low, high = metric["ci95"]
            lines.append(
                f"    {label:<12} {points(metric['difference'])} points "
                f"(95% interval {points(low)} to {points(high)})"
            )
        changes = comparison["answer_f1_changes"]
        lines.append(
            f"    Answer-F1 higher on {changes['higher']:,} questions, "
            f"lower on {changes['lower']:,}"
        )
        outcome = comparison.get("outcome_on_dev")
        if outcome:
            lines.append(
                f"    outcome on dev: Answer-F1 {outcome['answer_f1']}, "
                f"Evidence-F1 {outcome['evidence_f1']}"
            )
    return "\n".join(lines)


def milliseconds(records: list[dict]) -> dict:
    ordered = sorted(1000 * record["answer_seconds"] for record in records)
    return {
        "mean": ev.mean(ordered),
        "p50": ev.quantile(ordered, 0.5),
        "p95": ev.quantile(ordered, 0.95),
    }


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
    parser.add_argument(
        "--responses",
        type=Path,
        default=RESPONSES_DIR,
        help="where scripts/generate_answers.py stored the responses",
    )
    args = parser.parse_args()

    experiment_id = args.experiment.resolve().name
    config_path = args.experiment / "config.json"
    results_path = args.experiment / "results.json"
    if not config_path.exists():
        sys.exit(f"{config_path} not found")
    config = read_config(config_path)
    if "confirms" in config:
        print(
            f"Confirms {config['confirms']}: same answerer, contexts and bootstrap "
            "settings, and the same paired comparison."
        )
    if args.verify and not results_path.exists():
        sys.exit(f"{results_path} not found: nothing to verify against")
    if not args.verify and results_path.exists():
        sys.exit(
            f"{results_path} already exists. Recorded experiments are not overwritten.\n"
            "Use --verify to re-run and compare, or create a new experiment folder."
        )

    split = config["split"]
    try:
        inputs = runs.load_inputs(config, args.processed)
    except (FileNotFoundError, ValueError) as error:
        sys.exit(str(error))

    state = git_state()
    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    released_path, released = released_split(split)
    references = scoring.references_by_question(released)
    if {q["question_id"] for q in inputs.split_questions} != set(references):
        sys.exit("the annotations and the released file do not hold the same questions")
    responses = ResponseStore(args.responses)
    try:
        answerer = make_answerer(config["answerer"], responses, inputs.max_paragraphs)
    except ValueError as error:
        sys.exit(f"{config_path}: {error}")
    if isinstance(answerer, claude.ClaudeAnswerer):
        missing = sum(
            answerer.key(q["question"], inputs.abstract(q), inputs.context(q))
            not in responses
            for q in inputs.questions
        )
        if missing:
            sys.exit(
                f"{missing:,} of the {len(inputs.questions):,} responses are not stored "
                f"in {args.responses}; send them with "
                f"python scripts/generate_answers.py {args.experiment}"
            )

    records = answer_all(inputs, answerer, references)
    samples, seed = config["bootstrap"]["samples"], config["bootstrap"]["seed"]
    results = {"experiment": experiment_id, "split": split}
    results |= scoring.summarise(records, samples, seed, split=split)
    generated = [r["generation"] for r in records if "generation" in r]
    if generated:
        results["generation"] = claude.summarise_generation(generated)
    if "compare_with" in config:
        results["comparison"] = compare_with_baseline(
            config, args.experiment.resolve().parent, records, inputs.units, references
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

    output_dir = Path("data/experiments") / experiment_id
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    official_path = output_dir / "official_predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    with official_path.open("w", encoding="utf-8") as f:
        for record in records:
            refused = record["refused"]
            official = {
                "question_id": record["question_id"],
                "predicted_answer": scoring.REFUSAL if refused else record["answer"],
                "predicted_evidence": []
                if refused
                else [inputs.units[i]["text"] for i in record["evidence"]],
            }
            f.write(json.dumps(official, ensure_ascii=False) + "\n")

    run = {
        "experiment": experiment_id,
        "started_at": started_at,
        **state,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "data": {
            "qasper_version": VERSION,
            "released_file": released_path.name,
            "released_sha256": sha256_of(released_path),
            "corpus_file": inputs.corpus_path.name,
            "corpus_sha256": sha256_of(inputs.corpus_path),
            "annotations_file": inputs.annotations_path.name,
            "annotations_sha256": sha256_of(inputs.annotations_path),
        },
        "contexts": inputs.contexts_record,
        "answer_seconds_total": sum(record["answer_seconds"] for record in records),
        "answer_ms_per_question": milliseconds(records),
        "predictions": predictions_path.as_posix(),
        "official_predictions": official_path.as_posix(),
    }
    if generated:
        run["responses"] = {
            "directory": args.responses.as_posix(),
            "batch_ids": sorted({d["batch_id"] for d in generated if d["batch_id"]}),
        }
    results_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (args.experiment / "run.json").write_text(
        json.dumps(run, indent=2) + "\n", encoding="utf-8"
    )
    print(f"recorded {results_path} and run.json; predictions in {output_dir}")


if __name__ == "__main__":
    main()

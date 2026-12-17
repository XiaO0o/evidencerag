"""Score retrieval against annotated evidence.

The rules are fixed in docs/data_notes.md ("Evaluation rules"):

- A question is scored if at least one annotator gave text evidence that maps to a
  paragraph. Figure/table evidence and section names are not retrieval targets.
- With several annotators, each metric is computed against every annotator's evidence
  and the best value is kept, separately for each metric.
- Questions that are not scored are counted by reason, never dropped silently.

For one annotator's evidence set `gold` and the ranked list `retrieved`:

    Hit@k     1 if any of the first k retrieved paragraphs is in gold, else 0
    Recall@k  share of gold found among the first k retrieved paragraphs

A retriever is only ever given the question text, never the question record.
"""

import json
import math
import random
import time
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path

from evidencerag.qasper_process import abstract_id

PRIMARY_K = 5
NOT_SCORED_REASONS = (
    "every annotator said unanswerable",
    "only figure/table evidence",
    "only section names as evidence",
    "answerable but no evidence given",
)
GOLD_SIZE_GROUPS = ("1", "2", "3-5", "6+")


def load_annotations(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def hit_at_k(retrieved: list[str], gold: set[str], k: int) -> bool:
    return any(paragraph_id in gold for paragraph_id in retrieved[:k])


def recall_at_k(retrieved: list[str], gold: set[str], k: int) -> float:
    return len(set(retrieved[:k]) & gold) / len(gold)


def gold_sets(question: dict) -> list[set[str]]:
    """One evidence set per annotator who gave mapped text evidence."""
    return [
        set(answer["evidence_paragraph_ids"])
        for answer in question["answers"]
        if answer["evidence_paragraph_ids"]
    ]


def not_scored_reason(question: dict) -> str:
    """Why a question without any gold set is not scored: the first reason that applies."""
    answers = question["answers"]
    if all(answer["unanswerable"] for answer in answers):
        return NOT_SCORED_REASONS[0]
    kinds = {entry["kind"] for answer in answers for entry in answer["evidence"]}
    if "figure_or_table" in kinds:
        return NOT_SCORED_REASONS[1]
    if "section_name" in kinds:
        return NOT_SCORED_REASONS[2]
    return NOT_SCORED_REASONS[3]


def gold_size_group(sets: list[set[str]]) -> str:
    """Group by the smallest evidence set any annotator gave.

    The smallest set is used because it does not depend on what a system retrieved.
    """
    smallest = min(len(gold) for gold in sets)
    if smallest <= 2:
        return str(smallest)
    return "3-5" if smallest <= 5 else "6+"


def score_question(
    retrieved: list[str], sets: list[set[str]], ks: Iterable[int]
) -> dict[str, float]:
    """Best value over annotators, taken separately for each metric and cut-off.

    `recall_ceiling@k` is the best Recall@k any system could reach: an evidence set
    larger than k cannot be fully contained in k results.
    """
    scores = {}
    for k in ks:
        scores[f"hit@{k}"] = float(any(hit_at_k(retrieved, gold, k) for gold in sets))
        scores[f"recall@{k}"] = max(recall_at_k(retrieved, gold, k) for gold in sets)
        scores[f"recall_ceiling@{k}"] = max(
            min(k, len(gold)) / len(gold) for gold in sets
        )
    return scores


def evaluate(
    annotations: list[dict],
    corpus: dict[str, list[dict]],
    retriever: Callable[..., list[dict]],
    ks: Iterable[int] = (1, 3, 5, 10),
) -> tuple[list[dict], dict[str, int]]:
    """Run the retriever on every scored question.

    Returns one record per scored question and the number of questions not scored,
    by reason. The retriever receives the paper's units and the question text only.
    """
    ks = tuple(ks)
    depth = max(ks)
    records = []
    not_scored = Counter()
    for question in annotations:
        sets = gold_sets(question)
        if not sets:
            not_scored[not_scored_reason(question)] += 1
            continue
        paper_id = question["paper_id"]
        started = time.perf_counter()
        results = retriever(corpus[paper_id], question["question"], top_k=depth)
        seconds = time.perf_counter() - started
        retrieved = [result["paragraph_id"] for result in results]
        abstract = abstract_id(paper_id)
        records.append(
            {
                "question_id": question["question_id"],
                "paper_id": paper_id,
                "question": question["question"],
                "retrieved": retrieved,
                "gold": [sorted(gold) for gold in sets],
                "gold_size_group": gold_size_group(sets),
                "abstract_rank": retrieved.index(abstract) + 1
                if abstract in retrieved
                else None,
                "scores": score_question(retrieved, sets, ks),
                "retrieval_seconds": seconds,
            }
        )
    return records, {reason: not_scored.get(reason, 0) for reason in NOT_SCORED_REASONS}


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def quantile(ordered: list[float], q: float) -> float:
    """Value at fraction q of a sorted list, interpolating between neighbours."""
    position = q * (len(ordered) - 1)
    low, high = math.floor(position), math.ceil(position)
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def paper_totals(
    records: list[dict], names: list[str]
) -> tuple[list[int], dict[str, list[float]]]:
    """Per paper, in order of paper ID: scored questions, and the sum of each score."""
    papers = sorted({record["paper_id"] for record in records})
    position = {paper_id: i for i, paper_id in enumerate(papers)}
    counts = [0] * len(papers)
    sums = {name: [0.0] * len(papers) for name in names}
    for record in records:
        i = position[record["paper_id"]]
        counts[i] += 1
        for name in names:
            sums[name][i] += record["scores"][name]
    return counts, sums


def bootstrap_means(
    counts: list[int], sums: dict[str, list[float]], samples: int, seed: int
) -> dict[str, list[float]]:
    """Resample papers with replacement and recompute each mean, `samples` times.

    Papers are resampled, not questions: questions about the same paper share its
    difficulty, so treating them as independent would make the intervals too narrow.
    All metrics use the same resamples.
    """
    rng = random.Random(seed)
    n_papers = len(counts)
    means = {name: [] for name in sums}
    for _ in range(samples):
        drawn = rng.choices(range(n_papers), k=n_papers)
        questions = sum(counts[i] for i in drawn)
        for name, per_paper in sums.items():
            means[name].append(sum(per_paper[i] for i in drawn) / questions)
    return means


def interval(values: list[float], level: float = 0.95) -> list[float]:
    """Central interval holding `level` of the values (percentile bootstrap interval)."""
    ordered = sorted(values)
    tail = (1 - level) / 2
    return [quantile(ordered, tail), quantile(ordered, 1 - tail)]


def summarise(
    records: list[dict],
    not_scored: dict[str, int],
    ks: Iterable[int],
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> dict:
    """Aggregate per-question records into the content of results.json.

    Everything here is a deterministic function of the records and the seed.
    """
    ks = tuple(ks)
    names = [f"{metric}@{k}" for metric in ("hit", "recall") for k in ks]
    counts, sums = paper_totals(records, names)
    resampled = bootstrap_means(counts, sums, bootstrap_samples, bootstrap_seed)

    by_group = {}
    for group in GOLD_SIZE_GROUPS:
        members = [record for record in records if record["gold_size_group"] == group]
        by_group[group] = {"questions": len(members)} | {
            name: mean([record["scores"][name] for record in members])
            if members
            else None
            for name in names
        }

    ranks = [record["abstract_rank"] for record in records]
    returned = [len(record["retrieved"]) for record in records]
    n = len(records)
    return {
        "questions": {
            "total": n + sum(not_scored.values()),
            "scored": n,
            "not_scored": not_scored,
        },
        "papers_scored": len(counts),
        "metrics": {
            name: {
                "value": mean([record["scores"][name] for record in records]),
                "ci95": interval(resampled[name]),
            }
            for name in names
        },
        "recall_ceiling": {
            f"recall@{k}": mean(
                [record["scores"][f"recall_ceiling@{k}"] for record in records]
            )
            for k in ks
        },
        "by_gold_size": by_group,
        "abstract": {
            f"in_top_{PRIMARY_K}": sum(r is not None and r <= PRIMARY_K for r in ranks)
            / n,
            "at_rank_1": sum(r == 1 for r in ranks) / n,
        },
        "returned": {
            f"fewer_than_{PRIMARY_K}": sum(count < PRIMARY_K for count in returned) / n,
            "none": sum(count == 0 for count in returned) / n,
        },
    }


def meets_keep_rule(metrics: dict) -> bool:
    """Whether a change is kept, by the rule fixed before the BM25 variants were run.

    Decided 2026-11-17 (docs/retrieval_notes.md): keep a change when the 95% interval
    of its Hit@5 difference lies above zero and the interval of its Recall@5
    difference does not lie entirely below zero.
    """
    hit_low = metrics[f"hit@{PRIMARY_K}"]["ci95"][0]
    recall_high = metrics[f"recall@{PRIMARY_K}"]["ci95"][1]
    return hit_low > 0 and recall_high >= 0


def interval_outcome(ci95: list[float]) -> str:
    """How a paired difference found on train reads on dev, from its 95% interval.

    Confirmed when the interval lies above zero, reversed when it lies below zero, and
    not resolved when it includes zero.
    """
    low, high = ci95
    if low > 0:
        return "confirmed"
    if high < 0:
        return "reversed"
    return "not resolved"


def step_outcome(metrics: dict) -> str:
    """How one step of the train ranking reads on dev, by the rule fixed before the runs.

    Decided 2026-12-05 (docs/retrieval_notes.md): the outcome of the Hit@5 difference
    (`interval_outcome`).
    """
    return interval_outcome(metrics[f"hit@{PRIMARY_K}"]["ci95"])


def confirmation_problems(
    config: dict, confirmed: dict, baseline: dict | None = None
) -> list[str]:
    """Why a dev config does not repeat, unchanged, the train config it confirms.

    `config` names the train experiment in `confirms`; `confirmed` is that experiment's
    config and `baseline` the config named in `config["compare_with"]`, if any. The
    paired comparison must mirror the train one: the baseline confirms the experiment
    the train config was compared with. An empty list means nothing differs.
    """
    name = config["confirms"]
    problems = []
    if config["split"] != "dev":
        problems.append(f"split is {config['split']}; a confirmation runs on dev")
    if confirmed["split"] != "train":
        problems.append(
            f"{name} is on {confirmed['split']}; confirm a train experiment"
        )
    for key in ("retriever", "ks", "bootstrap"):
        if config[key] != confirmed[key]:
            problems.append(f"{key} differs from {name}")
    expected = confirmed.get("compare_with")
    found = None if baseline is None else baseline.get("confirms")
    if found != expected:
        if expected is None:
            problems.append(f"{name} is compared with nothing, so this run must not be")
        else:
            problems.append(
                f"{name} is compared with {expected}, so this run must be compared "
                f"with the dev experiment that confirms {expected}"
            )
    return problems


def other_final_runs(
    experiments_dir: Path, dev_experiment: str, besides: str
) -> list[str]:
    """The recorded test experiments other than `besides` that repeat `dev_experiment`.

    Test is used once (docs/data_notes.md): a configuration confirmed on dev is run on
    test by one experiment only, and a second one is refused.
    """
    found = []
    for path in sorted(experiments_dir.glob("*/config.json")):
        if path.parent.name == besides or not (path.parent / "results.json").exists():
            continue
        config = json.loads(path.read_text(encoding="utf-8"))
        if config.get("split") == "test" and config.get("confirms") == dev_experiment:
            found.append(path.parent.name)
    return found


def final_run_problems(
    config: dict,
    repeated: dict | None,
    baseline: dict | None = None,
    other_runs: Iterable[str] = (),
) -> list[str]:
    """Why a test config is not the one final run of a configuration confirmed on dev.

    `config` names in `confirms` the recorded dev experiment it repeats; `repeated` is
    that experiment's config, or None if it is not recorded. It must be a dev
    confirmation of a train experiment, with the same retriever, cut-offs and
    bootstrap. A test run is compared with nothing, or with the test run that repeats
    the dev experiment's baseline: `baseline` is the config named in
    `config["compare_with"]`, if any. `other_runs` are the other recorded test
    experiments that repeat the same dev experiment (`other_final_runs`); there may
    be none. An empty list means the run may go ahead.
    """
    if config["split"] != "test":
        return [f"split is {config['split']}; a final run is on test"]
    name = config.get("confirms")
    if name is None:
        return ["a test experiment names in `confirms` the dev experiment it repeats"]
    if repeated is None:
        return [f"{name} is not a recorded experiment; repeat only a recorded dev run"]
    problems = []
    if repeated.get("split") != "dev" or "confirms" not in repeated:
        problems.append(f"{name} is not a dev confirmation of a train experiment")
    for key in ("retriever", "ks", "bootstrap"):
        if config.get(key) != repeated.get(key):
            problems.append(f"{key} differs from {name}")
    if baseline is not None:
        expected = repeated.get("compare_with")
        if expected is None:
            problems.append(f"{name} is compared with nothing, so this run must not be")
        elif baseline.get("split") != "test" or baseline.get("confirms") != expected:
            problems.append(
                f"{name} is compared with {expected}, so this run may only be compared "
                f"with the test experiment that repeats {expected}"
            )
    others = sorted(other_runs)
    if others:
        problems.append(
            f"{name} was already run on test, in {', '.join(others)}: test is used once"
        )
    return problems


def compare(
    records: list[dict],
    baseline: list[dict],
    ks: Iterable[int],
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> dict:
    """Paired comparison of two runs on the same questions.

    Each question contributes the difference of its two scores. Papers are resampled
    as in `summarise`, and each resample draws the same papers for both runs, so the
    interval is that of the difference itself. Two runs whose separate intervals
    overlap can still differ clearly, because most questions are easy or hard for both.
    """
    if [r["question_id"] for r in records] != [r["question_id"] for r in baseline]:
        raise ValueError("the two runs must score the same questions in the same order")
    names = [f"{metric}@{k}" for metric in ("hit", "recall") for k in tuple(ks)]
    paired = [
        {
            "paper_id": new["paper_id"],
            "scores": {
                name: new["scores"][name] - old["scores"][name] for name in names
            },
        }
        for new, old in zip(records, baseline, strict=True)
    ]
    counts, sums = paper_totals(paired, names)
    resampled = bootstrap_means(counts, sums, bootstrap_samples, bootstrap_seed)
    metrics = {
        name: {
            "difference": mean([p["scores"][name] for p in paired]),
            "ci95": interval(resampled[name]),
        }
        for name in names
    }
    primary = f"hit@{PRIMARY_K}"
    pairs = [
        (old["scores"][primary], new["scores"][primary])
        for new, old in zip(records, baseline, strict=True)
    ]
    return {
        "metrics": metrics,
        f"{primary}_changes": {
            "gained": sum(old == 0 and new == 1 for old, new in pairs),
            "lost": sum(old == 1 and new == 0 for old, new in pairs),
            "hit_in_both": sum(old == 1 and new == 1 for old, new in pairs),
            "missed_in_both": sum(old == 0 and new == 0 for old, new in pairs),
        },
        "meets_keep_rule": meets_keep_rule(metrics),
    }


def differences(
    recorded, recomputed, tolerance: float = 1e-9, path: str = ""
) -> list[str]:
    """Where two result structures differ; numbers may differ by at most `tolerance`."""
    if isinstance(recorded, dict) and isinstance(recomputed, dict):
        found = []
        for key in sorted(set(recorded) | set(recomputed)):
            where = f"{path}.{key}" if path else str(key)
            if key not in recorded or key not in recomputed:
                found.append(f"{where}: present on one side only")
            else:
                found += differences(recorded[key], recomputed[key], tolerance, where)
        return found
    if isinstance(recorded, list) and isinstance(recomputed, list):
        if len(recorded) != len(recomputed):
            return [f"{path}: lengths {len(recorded)} and {len(recomputed)}"]
        found = []
        for i, (a, b) in enumerate(zip(recorded, recomputed, strict=True)):
            found += differences(a, b, tolerance, f"{path}[{i}]")
        return found
    numbers = (int, float)
    if (
        isinstance(recorded, numbers)
        and isinstance(recomputed, numbers)
        and not isinstance(recorded, bool)
        and not isinstance(recomputed, bool)
    ):
        return (
            []
            if abs(recorded - recomputed) <= tolerance
            else [f"{path}: {recorded} != {recomputed}"]
        )
    return [] if recorded == recomputed else [f"{path}: {recorded!r} != {recomputed!r}"]

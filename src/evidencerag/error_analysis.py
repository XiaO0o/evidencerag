"""Describe where retrieval fails, for one experiment.

Everything here can be computed without judgement: where the evidence was ranked,
whether question and evidence share a content word, what filled the top results.
Reading and labelling failures by hand is a separate step; `draw_sample` only
chooses which failures are read.
"""

import json
import random
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from evidencerag.bm25 import tokenize
from evidencerag.evaluation import (
    PRIMARY_K,
    gold_sets,
    load_annotations,
    mean,
    quantile,
)
from evidencerag.qasper_process import abstract_id
from evidencerag.retrieval import load_corpus, make_retriever

# Function words and question words. A token outside this list counts as a content word.
STOPWORDS = frozenset(
    [
        "a",
        "about",
        "above",
        "after",
        "again",
        "all",
        "also",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "may",
        "me",
        "might",
        "more",
        "most",
        "my",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "out",
        "over",
        "own",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    ]
)
SHORT_UNIT_TOKENS = 20
RANK_BUCKETS = ("1-5", "6-10", "11-20", "21+", "not returned")
NEAR, FAR = "near miss (evidence at rank 6-10)", "far miss (evidence below rank 10)"


def content_words(text: str) -> set[str]:
    return {token for token in tokenize(text) if token not in STOPWORDS}


def rank_bucket(rank: int | None) -> str:
    if rank is None:
        return "not returned"
    if rank <= 5:
        return "1-5"
    if rank <= 10:
        return "6-10"
    return "11-20" if rank <= 20 else "21+"


def describe_question(
    question: dict, units: list[dict], retriever: Callable[..., list[dict]]
) -> dict:
    """Facts about one scored question, from a ranking of every unit of its paper."""
    ranking = [
        r["paragraph_id"]
        for r in retriever(units, question["question"], top_k=len(units))
    ]
    position = {paragraph_id: i + 1 for i, paragraph_id in enumerate(ranking)}
    text = {unit["paragraph_id"]: unit["text"] for unit in units}
    gold = sorted(set().union(*gold_sets(question)))
    gold_ranks = [position[g] for g in gold if g in position]
    best_rank = min(gold_ranks) if gold_ranks else None

    question_words = content_words(question["question"])
    top = ranking[:PRIMARY_K]
    return {
        "question_id": question["question_id"],
        "paper_id": question["paper_id"],
        "question": question["question"],
        "first_word": (tokenize(question["question"]) or [""])[0],
        "gold": gold,
        "best_gold_rank": best_rank,
        "bucket": rank_bucket(best_rank),
        "hit": best_rank is not None and best_rank <= PRIMARY_K,
        "question_has_content_words": bool(question_words),
        "shares_content_word": any(
            question_words & content_words(text[g]) for g in gold
        ),
        "gold_tokens": [len(tokenize(text[g])) for g in gold],
        "top": top,
        "abstract_in_top": abstract_id(question["paper_id"]) in top,
        "short_units_in_top": sum(
            len(tokenize(text[p])) < SHORT_UNIT_TOKENS for p in top
        ),
        "units_in_paper": len(units),
    }


def share(rows: list[dict], key: str) -> float | None:
    return sum(bool(row[key]) for row in rows) / len(rows) if rows else None


def summarise(rows: list[dict]) -> dict:
    """Compare questions whose evidence was in the top results with those where it was not."""
    hits = [row for row in rows if row["hit"]]
    misses = [row for row in rows if not row["hit"]]

    def side(group: list[dict]) -> dict:
        if not group:
            return {"questions": 0}
        lengths = sorted(n for row in group for n in row["gold_tokens"])
        return {
            "questions": len(group),
            "shares_content_word": share(group, "shares_content_word"),
            "question_has_content_words": share(group, "question_has_content_words"),
            "abstract_in_top": share(group, "abstract_in_top"),
            "mean_short_units_in_top": mean(
                [row["short_units_in_top"] for row in group]
            ),
            "any_short_unit_in_top": sum(row["short_units_in_top"] > 0 for row in group)
            / len(group),
            "gold_tokens_p50": quantile(lengths, 0.5),
            "gold_tokens_p10": quantile(lengths, 0.1),
            "median_units_in_paper": quantile(
                sorted(r["units_in_paper"] for r in group), 0.5
            ),
        }

    buckets = Counter(row["bucket"] for row in rows)
    by_word = {}
    for word, n in Counter(row["first_word"] for row in rows).most_common():
        group = [row for row in rows if row["first_word"] == word]
        by_word[word] = {"questions": n, "hit": share(group, "hit")}
    return {
        "questions": len(rows),
        "buckets": {bucket: buckets.get(bucket, 0) for bucket in RANK_BUCKETS},
        "hits": side(hits),
        "misses": side(misses),
        "by_first_word": by_word,
    }


def draw_sample(rows: list[dict], per_group: int, seed: int) -> list[dict]:
    """Choose failures to read: `per_group` near misses and `per_group` far misses.

    Questions are sorted by ID before drawing, so the sample depends only on the seed.
    """
    rng = random.Random(seed)
    sample = []
    for label, wanted in ((NEAR, {"6-10"}), (FAR, {"11-20", "21+", "not returned"})):
        pool = sorted(
            (row for row in rows if row["bucket"] in wanted),
            key=lambda row: row["question_id"],
        )
        for row in rng.sample(pool, min(per_group, len(pool))):
            sample.append(
                {
                    "question_id": row["question_id"],
                    "paper_id": row["paper_id"],
                    "group": label,
                    "best_gold_rank": row["best_gold_rank"],
                }
            )
    return sample


class RecordMismatch(ValueError):
    """A re-run does not reproduce the recorded experiment."""


def recorded_rows(experiment: Path, processed: Path) -> dict:
    """Describe every scored question of a recorded experiment, from full rankings.

    Stops with RecordMismatch unless the re-run finds the recorded number of scored
    questions and misses, so the analysis describes the run that was recorded.
    """
    config = json.loads((experiment / "config.json").read_text(encoding="utf-8"))
    results_path = experiment / "results.json"
    if not results_path.exists():
        raise RecordMismatch(f"{results_path} not found: record the experiment first")
    results = json.loads(results_path.read_text(encoding="utf-8"))

    split = config["split"]
    corpus = load_corpus(processed / f"corpus-{split}.jsonl")
    annotations = load_annotations(processed / f"annotations-{split}.jsonl")
    retriever = make_retriever(config["retriever"])
    scored = [q for q in annotations if gold_sets(q)]
    rows = [describe_question(q, corpus[q["paper_id"]], retriever) for q in scored]

    recorded_scored = results["questions"]["scored"]
    recorded_misses = round(
        (1 - results["metrics"][f"hit@{PRIMARY_K}"]["value"]) * recorded_scored
    )
    misses = sum(not row["hit"] for row in rows)
    if len(rows) != recorded_scored or misses != recorded_misses:
        raise RecordMismatch(
            f"This analysis finds {len(rows)} scored questions and {misses} misses, but "
            f"{results_path} records {recorded_scored} and {recorded_misses}. "
            "Code or data differ from the recorded run."
        )
    return {
        "config": config,
        "split": split,
        "corpus": corpus,
        "scored": scored,
        "rows": rows,
        "misses": misses,
    }


def improved(new: int | None, old: int | None) -> bool:
    """Whether a best evidence rank got better; never returned counts as worst."""
    if new is None:
        return False
    return old is None or new < old


def track(
    labels: list[dict], ranks: dict[str, dict[str, int | None]], categories: list[str]
) -> dict:
    """Follow labelled misses through later experiments.

    `labels` are the entries of an error_labels.json; `ranks` maps each experiment,
    the labelled one first, to {question_id: best evidence rank}.
    """
    experiments = list(ranks)
    reference = experiments[0]
    questions = [
        {
            "number": item["number"],
            "question_id": item["question_id"],
            "category": item["category"],
            "ranks": {e: ranks[e][item["question_id"]] for e in experiments},
        }
        for item in labels
    ]
    by_category = {}
    for category in categories:
        members = [q for q in questions if q["category"] == category]
        if not members:
            continue
        by_category[category] = {"labelled": len(members)} | {
            e: {
                f"in_top_{PRIMARY_K}": sum(
                    q["ranks"][e] is not None and q["ranks"][e] <= PRIMARY_K
                    for q in members
                ),
                "rank_improved": sum(
                    improved(q["ranks"][e], q["ranks"][reference]) for q in members
                ),
            }
            for e in experiments[1:]
        }
    return {"questions": questions, "by_category": by_category}


def outcomes(rows_a: list[dict], rows_b: list[dict]) -> dict[str, list[str]]:
    """Question IDs by which of two runs put evidence in the top results."""
    hit_b = {row["question_id"]: row["hit"] for row in rows_b}
    if set(hit_b) != {row["question_id"] for row in rows_a}:
        raise ValueError("the two runs must score the same questions")
    groups = {"a only": [], "b only": [], "both": [], "neither": []}
    for row in rows_a:
        a, b = row["hit"], hit_b[row["question_id"]]
        key = "both" if a and b else "a only" if a else "b only" if b else "neither"
        groups[key].append(row["question_id"])
    return {key: sorted(ids) for key, ids in groups.items()}


def outcomes_under(
    rows_a: list[dict], rows_b: list[dict], rows_c: list[dict]
) -> dict[str, dict]:
    """For each outcome group of runs a and b, how many questions run c gets."""
    groups = outcomes(rows_a, rows_b)
    hit_c = {row["question_id"]: row["hit"] for row in rows_c}
    if set(hit_c) != {row["question_id"] for row in rows_a}:
        raise ValueError("the three runs must score the same questions")
    return {
        group: {"questions": len(ids), "hit": sum(hit_c[q] for q in ids)}
        for group, ids in groups.items()
    }


def draw_disagreements(
    rows_a: list[dict], rows_b: list[dict], per_side: int, seed: int
) -> list[dict]:
    """Choose questions to read: `per_side` hit only by a, and `per_side` hit only by b.

    IDs are sorted before drawing, so the sample depends only on the seed.
    """
    groups = outcomes(rows_a, rows_b)
    rank_a = {row["question_id"]: row["best_gold_rank"] for row in rows_a}
    rank_b = {row["question_id"]: row["best_gold_rank"] for row in rows_b}
    paper = {row["question_id"]: row["paper_id"] for row in rows_a}
    rng = random.Random(seed)
    sample = []
    for side in ("a only", "b only"):
        pool = groups[side]
        for question_id in rng.sample(pool, min(per_side, len(pool))):
            sample.append(
                {
                    "question_id": question_id,
                    "paper_id": paper[question_id],
                    "side": side,
                    "rank_a": rank_a[question_id],
                    "rank_b": rank_b[question_id],
                }
            )
    return sample


def none_found_bound(n: int) -> float:
    """The exact one-sided 95% upper bound on a share when none of n questions has it.

    The share at which reading n questions finds none 5% of the time:
    1 - 0.05 ** (1 / n), about 3 / n.
    """
    return 1 - 0.05 ** (1 / n)


def estimate_shares(
    labels: dict[str, list[str]],
    group_sizes: dict[str, int],
    categories: list[str],
    samples: int = 1000,
    seed: int = 0,
) -> dict[str, dict]:
    """Estimate each category's share of all misses from a sample stratified by group.

    `labels` maps a group to the categories given to its sampled questions;
    `group_sizes` maps a group to the number of misses it has in total. Each group's
    proportions are weighted by its size, because the sample takes the same number
    from groups of different size. The interval resamples labels within each group.

    Resampling can only give zero for a category no sampled question has, so its
    interval would be [0, 0]. Its upper end is instead each group's none_found_bound,
    weighted like the estimate: exact with one group, on the wide side with several.
    A category found in some groups but not others keeps the resampled interval,
    which leaves out the uncertainty of the groups without it.
    """
    total = sum(group_sizes.values())
    weights = {group: group_sizes[group] / total for group in labels}
    unseen = sum(
        weights[group] * none_found_bound(len(items)) for group, items in labels.items()
    )

    def shares(drawn: dict[str, list[str]]) -> dict[str, float]:
        return {
            category: sum(
                weights[group] * items.count(category) / len(items)
                for group, items in drawn.items()
            )
            for category in categories
        }

    point = shares(labels)
    rng = random.Random(seed)
    resampled = {category: [] for category in categories}
    for _ in range(samples):
        drawn = {
            group: rng.choices(items, k=len(items)) for group, items in labels.items()
        }
        for category, value in shares(drawn).items():
            resampled[category].append(value)

    def interval(category: str) -> list[float]:
        if not any(category in items for items in labels.values()):
            return [0.0, unseen]
        ordered = sorted(resampled[category])
        return [quantile(ordered, 0.025), quantile(ordered, 0.975)]

    return {
        category: {"estimate": point[category], "ci95": interval(category)}
        for category in categories
    }

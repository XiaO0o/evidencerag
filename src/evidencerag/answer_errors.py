"""Reading the misses of an answer experiment: which questions are read, and how they are labelled.

A miss is a question whose Answer-F1 is below THRESHOLD: a wrong or partly wrong answer,
a refusal of an answerable question, or an answer to an unanswerable one. Disputed
questions are left out, because their annotators disagree on whether they can be
answered. A fixed number of misses is drawn with a seed and read with the paragraphs
given, the references and the stored reply. Each gets one category, fixed before
reading (docs/answer_notes.md): the one nearest the cause of the lost points.
"""

import random

from evidencerag.error_analysis import estimate_shares

THRESHOLD = 0.5
# Nearest the cause first: a questionable reference, then missing evidence, then the reply.
CATEGORIES = {
    "reference questionable": (
        "The references disagree with the paper or with each other, or the question is "
        "unclear."
    ),
    "evidence not given": (
        "No annotated evidence paragraph was given, and the paragraphs given do not hold "
        "the answer: retrieval missed it, or it is only in a figure or table."
    ),
    "answered the unanswerable": "Every annotator said unanswerable, but Claude answered.",
    "declined with evidence given": "The evidence was given, but Claude declined.",
    "wrong yes/no": "A yes/no question answered with the opposite of the reference.",
    "wrong with evidence given": (
        "The evidence was given, but the answer is wrong or incomplete: misread, or "
        "taken from another paragraph."
    ),
    "right but too long": (
        "The answer holds the reference answer but adds explanation or detail."
    ),
    "right in other words": (
        "A reader would accept the answer, but its words differ from every reference."
    ),
}
CONTEXT_KINDS = ("evidence given", "evidence not given", "no text evidence")
LABEL_FILE_KEYS = {"labelled_by", "reviewed_by_author", "how", "labels"}


def context_kind(record: dict) -> str:
    """Whether an annotated evidence paragraph was among the paragraphs given."""
    given = record["evidence_in_context"]
    if given is None:
        return "no text evidence"
    return "evidence given" if given else "evidence not given"


def misses(records: list[dict], threshold: float = THRESHOLD) -> list[dict]:
    """The questions scoring Answer-F1 below the threshold, disputed ones left out, by ID."""
    return sorted(
        (
            r
            for r in records
            if r["group"] != "disputed" and r["scores"]["answer_f1"] < threshold
        ),
        key=lambda r: r["question_id"],
    )


def describe(pool: list[dict]) -> dict:
    """How the misses split: by reply, by question group, and by what was given."""
    return {
        "total": len(pool),
        "declined": sum(r["refused"] for r in pool),
        "answered": sum(not r["refused"] for r in pool),
        "by_group": {
            group: sum(r["group"] == group for r in pool)
            for group in ("answerable", "unanswerable")
        },
        "by_context": {
            kind: sum(context_kind(r) == kind for r in pool) for kind in CONTEXT_KINDS
        },
    }


def draw(pool: list[dict], size: int, seed: int) -> list[dict]:
    """`size` misses, numbered from 1 in the order drawn.

    The pool is sorted by question ID first, so the sample depends only on the
    questions and the seed.
    """
    if not 0 < size <= len(pool):
        raise ValueError(f"cannot draw {size} of {len(pool)} misses")
    ordered = sorted(pool, key=lambda r: r["question_id"])
    chosen = random.Random(seed).sample(ordered, size)
    return [
        {
            "number": number,
            "question_id": r["question_id"],
            "paper_id": r["paper_id"],
            "group": r["group"],
            "context": context_kind(r),
            "refused": r["refused"],
            "answer_type": r["answer_type"],
            "answer_f1": r["scores"]["answer_f1"],
            "evidence_f1": r["scores"]["evidence_f1"],
        }
        for number, r in enumerate(chosen, start=1)
    ]


def label_problems(labels: dict, sample: list[dict]) -> list[str]:
    """What is wrong with a labels file for this sample; empty if nothing is.

    Claude may label the misses, and the author review them. A label the author
    changed keeps Claude's category in `claude_category`, and its `category` is the
    author's; the file then says `"reviewed_by_author": true`.
    """
    if set(labels) != LABEL_FILE_KEYS:
        return [f"keys must be {sorted(LABEL_FILE_KEYS)}"]
    problems = []
    if not isinstance(labels["reviewed_by_author"], bool):
        problems.append("reviewed_by_author must be true or false")
    expected = {item["number"]: item["question_id"] for item in sample}
    numbers = [item.get("number") for item in labels["labels"]]
    if sorted(numbers, key=str) != sorted(expected, key=str):
        problems.append(
            f"labels must cover the {len(expected)} sampled questions once each"
        )
    for item in labels["labels"]:
        number = item.get("number")
        if number in expected and item.get("question_id") != expected[number]:
            problems.append(f"label {number}: not the question drawn as {number}")
        if item.get("category") not in CATEGORIES:
            problems.append(
                f"label {number}: {item.get('category')!r} is not a category"
            )
        if not isinstance(item.get("borderline"), bool):
            problems.append(f"label {number}: borderline must be true or false")
        if not item.get("note"):
            problems.append(f"label {number}: a note is needed")
        if "claude_category" in item:
            if labels["reviewed_by_author"] is not True:
                problems.append(
                    f"label {number}: claude_category records a change by the author, "
                    "so reviewed_by_author must be true"
                )
            if item["claude_category"] not in CATEGORIES:
                problems.append(
                    f"label {number}: {item['claude_category']!r} is not a category"
                )
            elif item["claude_category"] == item.get("category"):
                problems.append(
                    f"label {number}: claude_category is the same as the category"
                )
    return problems


def count_labels(
    labels: dict, pool_size: int, samples: int = 1000, seed: int = 0
) -> dict:
    """Each category's labels, and its estimated share of all misses with an interval.

    The interval resamples the labels and reflects sampling only. A category with no
    labels gets the exact upper bound for finding none instead (estimate_shares).
    """
    items = labels["labels"]
    categories = list(CATEGORIES)
    shares = estimate_shares(
        {"misses": [item["category"] for item in items]},
        {"misses": pool_size},
        categories,
        samples,
        seed,
    )
    return {
        "labelled_by": labels["labelled_by"],
        "reviewed_by_author": labels["reviewed_by_author"],
        "changed_by_author": sorted(
            item["number"] for item in items if "claude_category" in item
        ),
        "categories": {
            category: {
                "count": sum(item["category"] == category for item in items),
                "borderline": sum(
                    item["category"] == category and item["borderline"]
                    for item in items
                ),
                "questions": sorted(
                    item["number"] for item in items if item["category"] == category
                ),
                "share": shares[category]["estimate"],
                "ci95": shares[category]["ci95"],
            }
            for category in categories
        },
    }

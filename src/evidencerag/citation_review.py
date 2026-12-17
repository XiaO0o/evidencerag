"""A review of citations by hand: a fixed sample of answered questions, and the author's labels.

The metrics compare an answer with the annotators': Evidence-F1 counts a cited
paragraph as wrong whenever no annotator marked it, and Answer-F1 counts shared words.
Here the author judges a sample of answers against the paper instead. For each answered
question drawn:
- each cited paragraph is labelled S if it supports the answer, P if it supports part
  of it or only suggests it, and N if it does not;
- the answer is labelled R if it is right by the paper, P if it is partly right, and W
  if it is wrong.

The author writes one line a question, such as "3: S P | R" or "3: S P | R | a note".
Shares come with 95% intervals from resampling the questions drawn: a question's
citations stay together, as they were judged together.
"""

import random
import re
from collections import defaultdict

from evidencerag.error_analysis import none_found_bound
from evidencerag.evaluation import quantile

CITATION_LABELS = {
    "S": "supports the answer",
    "P": "supports part of the answer, or only suggests it",
    "N": "does not support the answer",
}
ANSWER_LABELS = {
    "R": "right by the paper",
    "P": "partly right: incomplete, or partly wrong",
    "W": "wrong",
}
LABEL_FILE_KEYS = {"labelled_by", "how", "labels"}
_LINE = re.compile(
    r"^\s*(\d+)\s*:\s*([SPN](?:\s+[SPN])*)\s*\|\s*([RPW])\s*(?:\|\s*(.*?))?\s*$"
)


def draw(records: list[dict], size: int, seed: int) -> list[dict]:
    """`size` answered questions, numbered from 1 in the order drawn.

    Questions Claude declined are left out: they cite nothing. The pool is sorted by
    question ID first, so the sample depends only on the questions and the seed.
    """
    pool = sorted(
        (r for r in records if not r["refused"]), key=lambda r: r["question_id"]
    )
    if not 0 < size <= len(pool):
        raise ValueError(f"cannot draw {size} of {len(pool)} answered questions")
    chosen = random.Random(seed).sample(pool, size)
    return [
        {
            "number": number,
            "question_id": r["question_id"],
            "paper_id": r["paper_id"],
            "group": r["group"],
            "cited": list(r["evidence"]),
            "answer_f1": r["scores"]["answer_f1"],
            "evidence_f1": r["scores"]["evidence_f1"],
        }
        for number, r in enumerate(chosen, start=1)
    ]


def parse_lines(text: str) -> list[dict]:
    """The author's labels, one line a question; blank lines and # comments are skipped.

    Raises ValueError naming the first line that does not read as
    "<number>: <S, P or N for each citation> | <R, P or W> [| note]".
    """
    labels = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = _LINE.match(line)
        if match is None:
            raise ValueError(
                f"line {line_number} does not read as '<number>: <S, P or N for each "
                f"citation> | <R, P or W> [| note]': {line!r}"
            )
        labels.append(
            {
                "number": int(match[1]),
                "citations": match[2].split(),
                "answer": match[3],
                "note": match[4] or "",
            }
        )
    return labels


def label_problems(labels: dict, sample: list[dict]) -> list[str]:
    """What is wrong with a labels file for this sample; empty if nothing is."""
    if set(labels) != LABEL_FILE_KEYS:
        return [f"keys must be {sorted(LABEL_FILE_KEYS)}"]
    problems = []
    expected = {item["number"]: item for item in sample}
    numbers = [item.get("number") for item in labels["labels"]]
    if sorted(numbers, key=str) != sorted(expected, key=str):
        problems.append(
            f"labels must cover the {len(expected)} sampled questions once each"
        )
    for item in labels["labels"]:
        number = item.get("number")
        drawn = expected.get(number)
        if drawn is not None and item.get("question_id") != drawn["question_id"]:
            problems.append(f"label {number}: not the question drawn as {number}")
        citations = item.get("citations")
        if not isinstance(citations, list) or any(
            c not in CITATION_LABELS for c in citations
        ):
            problems.append(
                f"label {number}: citations must be a list of "
                f"{', '.join(CITATION_LABELS)}"
            )
        elif drawn is not None and len(citations) != len(drawn["cited"]):
            problems.append(
                f"label {number}: {len(citations)} citation labels for "
                f"{len(drawn['cited'])} cited paragraphs"
            )
        if item.get("answer") not in ANSWER_LABELS:
            problems.append(
                f"label {number}: the answer must be one of {', '.join(ANSWER_LABELS)}"
            )
        if not isinstance(item.get("note"), str):
            problems.append(f"label {number}: the note must be text, empty if none")
    return problems


def count_labels(
    labels: dict,
    sample: list[dict],
    marked: dict[int, list[bool]],
    samples: int = 1000,
    seed: int = 0,
) -> dict:
    """Shares of each label with 95% intervals, and how the labels meet the metrics.

    `marked` gives, for each question number, one flag per cited paragraph: whether an
    annotator gave that paragraph as evidence. Citation shares pool the citations of
    all questions. Intervals resample the questions with their citations. A label never
    given would always resample to zero, so its upper end is the exact bound for
    finding none among the answers, or among the citations (which ignores that an
    answer's citations go together).
    """
    drawn = {item["number"]: item for item in sample}
    rows = [
        (
            item["citations"],
            item["answer"],
            marked[item["number"]],
            drawn[item["number"]]["answer_f1"],
        )
        for item in sorted(labels["labels"], key=lambda item: item["number"])
    ]

    def shares(rows: list[tuple]) -> dict[str, float] | None:
        citations = [c for row in rows for c in row[0]]
        if not citations:
            return None
        answers = [row[1] for row in rows]
        return {
            f"citation {k}": citations.count(k) / len(citations)
            for k in CITATION_LABELS
        } | {f"answer {k}": answers.count(k) / len(answers) for k in ANSWER_LABELS}

    point = shares(rows)
    if point is None:
        raise ValueError("the labelled answers cite nothing")
    rng = random.Random(seed)
    resampled = defaultdict(list)
    for _ in range(samples):
        found = shares(rng.choices(rows, k=len(rows)))
        if found is not None:
            for name, value in found.items():
                resampled[name].append(value)
    citations = [c for row in rows for c in row[0]]
    answers = [row[1] for row in rows]

    def summary(name: str, count: int, n: int) -> dict:
        if count == 0:
            ci95 = [0.0, none_found_bound(n)]
        else:
            ordered = sorted(resampled[name])
            ci95 = [quantile(ordered, 0.025), quantile(ordered, 0.975)]
        return {"count": count, "share": point[name], "ci95": ci95}

    supporting = [
        flag
        for row in rows
        for label, flag in zip(row[0], row[2], strict=True)
        if label == "S"
    ]
    right = [row[3] for row in rows if row[1] == "R"]
    return {
        "labelled_by": labels["labelled_by"],
        "answers": len(rows),
        "citations": len(citations),
        "citation_labels": {
            k: summary(f"citation {k}", citations.count(k), len(citations))
            for k in CITATION_LABELS
        },
        "answer_labels": {
            k: summary(f"answer {k}", answers.count(k), len(answers))
            for k in ANSWER_LABELS
        },
        "against_the_metrics": {
            "supporting_citations": len(supporting),
            "supporting_citations_no_annotator_marked": sum(not f for f in supporting),
            "right_answers": len(right),
            "right_answers_with_answer_f1_below_half": sum(f < 0.5 for f in right),
        },
    }

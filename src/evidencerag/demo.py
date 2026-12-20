"""The questions of the demo video, chosen from the records of an answer run.

The video shows three kinds of question, each answered as the annotators would have it:
- cited: answerable, with its evidence among the paragraphs given, answered with
  Answer-F1 and Evidence-F1 of 1 where its best reference is extractive or abstractive;
- declined: called unanswerable by every annotator, and declined;
- yes/no: its best reference is yes or no, answered with Answer-F1 and Evidence-F1 of 1.

A paper qualifies when it has the kinds required: all three by default, or fewer when
the kinds are shown on different papers. They are examples chosen to show what the
system does, not a measure of how well it does it.
"""

ROLES = ("cited", "declined", "yes/no")


def role(record: dict) -> str | None:
    """The kind of demo question a prediction can show, or None."""
    if record["refused"]:
        return "declined" if record["group"] == "unanswerable" else None
    scores = record["scores"]
    perfect = scores["answer_f1"] == 1.0 and scores["evidence_f1"] == 1.0
    if record["group"] != "answerable" or not perfect:
        return None
    if record["answer_type"] == "boolean":
        return "yes/no"
    if record["answer_type"] in ("extractive", "abstractive"):
        return "cited" if record["evidence_in_context"] else None
    return None


def _order(record: dict) -> tuple:
    """Fewer citations first, then shorter answers, then by question ID."""
    return (
        len(record["evidence"]),
        len(record["answer"].split()),
        record["question_id"],
    )


def _summary(record: dict | None) -> dict | None:
    if record is None:
        return None
    return {
        "question_id": record["question_id"],
        "citations": len(record["evidence"]),
        "words": len(record["answer"].split()),
    }


def _rank(entry: dict) -> tuple:
    present = [entry[kind] for kind in ("cited", "yes/no") if entry[kind]]
    return (
        sum(entry[kind] is None for kind in ROLES),
        sum(found["citations"] for found in present),
        entry["cited"]["words"] if entry["cited"] else 0,
        entry["paper_id"],
    )


def candidates(records: list[dict], required: tuple[str, ...] = ROLES) -> list[dict]:
    """The papers that have a question of each kind required, best first.

    An entry holds the paper's best question of every kind it has, required or not,
    and None for a kind it lacks. For each kind, the best question has the fewest
    citations, then the shortest answer; a declined question has neither, so the first
    by question ID is kept. Papers come in order of the kinds they lack, fewest first,
    then of the citations of their cited and yes/no questions, then of the length of
    the cited answer, then by paper ID.
    """
    unknown = set(required) - set(ROLES)
    if unknown:
        raise ValueError(f"unknown kinds: {', '.join(sorted(unknown))}")
    by_paper: dict[str, dict[str, dict]] = {}
    for record in sorted(records, key=_order):
        kind = role(record)
        if kind is not None:
            by_paper.setdefault(record["paper_id"], {}).setdefault(kind, record)
    found = [
        {"paper_id": paper_id} | {kind: _summary(chosen.get(kind)) for kind in ROLES}
        for paper_id, chosen in by_paper.items()
        if set(required) <= set(chosen)
    ]
    return sorted(found, key=_rank)

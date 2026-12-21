import random

import pytest

from evidencerag import demo


def record(
    question_id: str,
    paper_id: str = "p1",
    group: str = "answerable",
    refused: bool = False,
    answer_type: str = "extractive",
    answer: str = "a short answer",
    evidence: tuple[str, ...] = ("p1:s01:p000",),
    evidence_in_context: bool = True,
    answer_f1: float = 1.0,
    evidence_f1: float = 1.0,
) -> dict:
    return {
        "question_id": question_id,
        "paper_id": paper_id,
        "group": group,
        "refused": refused,
        "answer_type": answer_type,
        "answer": "" if refused else answer,
        "evidence": [] if refused else list(evidence),
        "evidence_in_context": evidence_in_context,
        "scores": {"answer_f1": answer_f1, "evidence_f1": evidence_f1},
    }


def three_kinds(paper_id: str, words: int = 3, citations: int = 1) -> list[dict]:
    cited = tuple(f"{paper_id}:s01:p{i:03d}" for i in range(citations))
    return [
        record(
            f"{paper_id}-a", paper_id, answer=" ".join(["w"] * words), evidence=cited
        ),
        record(f"{paper_id}-b", paper_id, group="unanswerable", refused=True),
        record(f"{paper_id}-c", paper_id, answer_type="boolean", answer="Yes"),
    ]


def test_each_kind_of_demo_question_is_recognised():
    assert demo.role(record("q")) == "cited"
    assert demo.role(record("q", answer_type="abstractive")) == "cited"
    assert demo.role(record("q", group="unanswerable", refused=True)) == "declined"
    assert demo.role(record("q", answer_type="boolean", answer="No")) == "yes/no"


@pytest.mark.parametrize(
    "changes",
    [
        {"refused": True},  # an answerable question declined
        {"group": "unanswerable", "answer_type": "none"},  # unanswerable but answered
        {"group": "disputed"},
        {"answer_f1": 0.8},
        {"evidence_f1": 0.5},
        {"evidence_in_context": False},
        {"answer_type": "none"},
    ],
)
def test_a_question_answered_otherwise_shows_no_kind(changes):
    assert demo.role(record("q", **changes)) is None


def test_a_paper_needs_all_three_kinds():
    records = three_kinds("p1") + three_kinds("p2")[:2]
    assert [c["paper_id"] for c in demo.candidates(records)] == ["p1"]


def test_a_paper_keeps_its_question_with_fewest_citations_then_shortest_answer():
    records = three_kinds("p1", words=2, citations=2) + [
        record("p1-d", answer="one two three four", evidence=("p1:s02:p000",)),
        record("p1-e", answer="one two", evidence=("p1:s03:p000",)),
    ]
    [found] = demo.candidates(records)
    assert found["cited"] == {"question_id": "p1-e", "citations": 1, "words": 2}
    assert found["declined"]["question_id"] == "p1-b"
    assert found["yes/no"] == {"question_id": "p1-c", "citations": 1, "words": 1}


def test_papers_come_by_citations_then_by_length_of_the_cited_answer_then_by_id():
    records = (
        three_kinds("p4", words=5)
        + three_kinds("p3", words=2, citations=2)
        + three_kinds("p2", words=2)
        + three_kinds("p1", words=5)
    )
    assert [c["paper_id"] for c in demo.candidates(records)] == ["p2", "p1", "p4", "p3"]


def test_fewer_kinds_can_be_required_and_a_paper_keeps_the_others_it_has():
    records = [
        record("p1-a", "p1"),
        record("p1-c", "p1", answer_type="boolean", answer="No"),
        record("p2-a", "p2"),
        record("p3-b", "p3", group="unanswerable", refused=True),
    ]
    found = {c["paper_id"]: c for c in demo.candidates(records, ("cited",))}
    assert set(found) == {"p1", "p2"}
    assert found["p1"]["yes/no"]["question_id"] == "p1-c"
    assert found["p1"]["declined"] is None
    assert found["p2"]["yes/no"] is None and found["p2"]["declined"] is None


def test_papers_that_lack_fewer_kinds_come_first():
    records = [
        record("p1-a", "p1", answer="a much longer answer than the other one"),
        record("p1-c", "p1", answer_type="boolean", answer="Yes"),
        record("p2-a", "p2", answer="short"),
    ]
    assert [c["paper_id"] for c in demo.candidates(records, ("cited",))] == ["p1", "p2"]


def test_with_no_kind_required_every_paper_with_a_demo_question_is_listed():
    records = three_kinds("p1")[:1] + [
        record("p2-b", "p2", group="unanswerable", refused=True),
        record("p3-x", "p3", answer_f1=0.5),
    ]
    assert {c["paper_id"] for c in demo.candidates(records, ())} == {"p1", "p2"}


def test_an_unknown_kind_is_refused():
    with pytest.raises(ValueError, match="unknown kinds: quoted"):
        demo.candidates([], ("quoted",))


def test_the_choice_does_not_depend_on_the_order_of_the_records():
    records = (
        three_kinds("p1")
        + three_kinds("p2", words=1)
        + [
            record("p1-d", answer="x", evidence=("p1:s02:p000",)),
            record("p2-d", group="unanswerable", refused=True),
        ]
    )
    expected = demo.candidates(records)
    shuffled = records[:]
    random.Random(0).shuffle(shuffled)
    assert demo.candidates(shuffled) == expected

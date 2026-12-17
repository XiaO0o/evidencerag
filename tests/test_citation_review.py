"""Tests for the review of citations by hand: the sample, the author's lines and the counts."""

import random

import pytest

from evidencerag import citation_review as cr


def record(question_id, refused=False, evidence=("p1",), answer_f1=0.5):
    return {
        "question_id": question_id,
        "paper_id": "paper",
        "group": "answerable",
        "refused": refused,
        "evidence": [] if refused else list(evidence),
        "scores": {"answer_f1": answer_f1, "evidence_f1": 0.5},
    }


RECORDS = [record(f"q{i:02d}", refused=i % 4 == 0) for i in range(20)]


def test_draw_takes_answered_questions_only_and_numbers_them():
    sample = cr.draw(RECORDS, 5, seed=0)
    assert [item["number"] for item in sample] == [1, 2, 3, 4, 5]
    answered = {r["question_id"] for r in RECORDS if not r["refused"]}
    assert {item["question_id"] for item in sample} <= answered
    assert set(sample[0]) == {
        "number",
        "question_id",
        "paper_id",
        "group",
        "cited",
        "answer_f1",
        "evidence_f1",
    }


def test_draw_depends_only_on_the_questions_and_the_seed():
    shuffled = RECORDS[:]
    random.Random(1).shuffle(shuffled)
    assert cr.draw(shuffled, 5, seed=0) == cr.draw(RECORDS, 5, seed=0)
    assert cr.draw(RECORDS, 5, seed=1) != cr.draw(RECORDS, 5, seed=0)


@pytest.mark.parametrize("size", [0, 16])
def test_draw_refuses_sizes_it_cannot_draw(size):
    with pytest.raises(ValueError):
        cr.draw(RECORDS, size, seed=0)


def test_parse_lines():
    text = (
        "# one line a question\n"
        "\n"
        "1: S P | R\n"
        "2: N | W | the paragraph is about another dataset\n"
        "  3:S|P\n"
    )
    assert cr.parse_lines(text) == [
        {"number": 1, "citations": ["S", "P"], "answer": "R", "note": ""},
        {
            "number": 2,
            "citations": ["N"],
            "answer": "W",
            "note": "the paragraph is about another dataset",
        },
        {"number": 3, "citations": ["S"], "answer": "P", "note": ""},
    ]


@pytest.mark.parametrize(
    "line", ["1: ? | ?", "1: S P R", "1: S | X", "one: S | R", "1: s | r", "1: | R"]
)
def test_parse_lines_names_the_line_that_does_not_read(line):
    with pytest.raises(ValueError, match="line 2 does not read"):
        cr.parse_lines("1: S | R\n" + line)


SAMPLE = [
    {"number": 1, "question_id": "q1", "cited": ["a", "b"], "answer_f1": 0.9},
    {"number": 2, "question_id": "q2", "cited": ["c"], "answer_f1": 0.1},
    {"number": 3, "question_id": "q3", "cited": ["d", "e"], "answer_f1": 0.3},
]


def labels(*changes):
    items = [
        {
            "number": 1,
            "question_id": "q1",
            "citations": ["S", "S"],
            "answer": "R",
            "note": "",
        },
        {
            "number": 2,
            "question_id": "q2",
            "citations": ["N"],
            "answer": "W",
            "note": "off topic",
        },
        {
            "number": 3,
            "question_id": "q3",
            "citations": ["S", "P"],
            "answer": "R",
            "note": "",
        },
    ]
    for number, change in changes:
        items[number - 1] = items[number - 1] | change
    return {"labelled_by": "The author, 2026-12-17", "how": "By hand.", "labels": items}


def test_complete_labels_have_no_problems():
    assert cr.label_problems(labels(), SAMPLE) == []


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ([(2, {"question_id": "q9"})], "label 2: not the question drawn as 2"),
        (
            [(1, {"citations": ["S"]})],
            "label 1: 1 citation labels for 2 cited paragraphs",
        ),
        (
            [(2, {"citations": ["X"]})],
            "label 2: citations must be a list of S, P, N",
        ),
        ([(3, {"answer": "S"})], "label 3: the answer must be one of R, P, W"),
        ([(3, {"note": None})], "label 3: the note must be text, empty if none"),
    ],
)
def test_label_problems(changes, problem):
    assert cr.label_problems(labels(*changes), SAMPLE) == [problem]


def test_labels_must_cover_the_sample_once_each():
    incomplete = labels()
    incomplete["labels"] = incomplete["labels"][:2]
    assert cr.label_problems(incomplete, SAMPLE) == [
        "labels must cover the 3 sampled questions once each"
    ]
    twice = labels((3, {"number": 2, "question_id": "q2", "citations": ["N"]}))
    assert "labels must cover the 3 sampled questions once each" in cr.label_problems(
        twice, SAMPLE
    )
    assert cr.label_problems({"labels": []}, SAMPLE) == [
        "keys must be ['how', 'labelled_by', 'labels']"
    ]


MARKED = {1: [True, False], 2: [False], 3: [False, True]}


def test_count_labels_by_hand():
    counted = cr.count_labels(labels(), SAMPLE, MARKED)
    assert (counted["answers"], counted["citations"]) == (3, 5)
    citations = counted["citation_labels"]
    assert {k: v["count"] for k, v in citations.items()} == {"S": 3, "P": 1, "N": 1}
    assert citations["S"]["share"] == pytest.approx(3 / 5)
    answers = counted["answer_labels"]
    assert {k: v["count"] for k, v in answers.items()} == {"R": 2, "P": 0, "W": 1}
    assert answers["R"]["share"] == pytest.approx(2 / 3)
    for entry in (*citations.values(), *answers.values()):
        low, high = entry["ci95"]
        assert 0 <= low <= entry["share"] <= high <= 1
    # Never given: the upper end is where 3 answers would show none 5% of the time.
    assert answers["P"]["ci95"] == [0, pytest.approx(1 - 0.05 ** (1 / 3))]
    assert counted["against_the_metrics"] == {
        "supporting_citations": 3,
        "supporting_citations_no_annotator_marked": 2,
        "right_answers": 2,
        "right_answers_with_answer_f1_below_half": 1,
    }


def test_count_labels_is_repeatable_and_depends_on_the_seed():
    one = cr.count_labels(labels(), SAMPLE, MARKED, seed=0)
    assert cr.count_labels(labels(), SAMPLE, MARKED, seed=0) == one
    other = cr.count_labels(labels(), SAMPLE, MARKED, seed=1)
    assert (
        other["citation_labels"]["S"]["share"] == one["citation_labels"]["S"]["share"]
    )

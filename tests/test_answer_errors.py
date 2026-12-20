"""Tests for reading an answer experiment's misses: which are drawn, and how labels count."""

import pytest

from evidencerag import answer_errors as ae


def record(question_id, answer_f1, group="answerable", refused=False, given=True):
    return {
        "question_id": question_id,
        "paper_id": f"paper-{question_id}",
        "group": group,
        "evidence_in_context": given,
        "refused": refused,
        "answer_type": "extractive",
        "scores": {"answer_f1": answer_f1, "evidence_f1": 0.0},
    }


RECORDS = [
    record("q1", 0.0, refused=True),
    record("q2", 0.49, given=False),
    record("q3", 0.5),
    record("q4", 1.0),
    record("q5", 0.0, group="unanswerable", given=None),
    record("q6", 0.0, group="disputed", refused=True),
    record("q7", 0.2, given=None),
]


def test_a_miss_scores_below_the_threshold_and_is_not_disputed():
    assert [r["question_id"] for r in ae.misses(RECORDS)] == ["q1", "q2", "q5", "q7"]
    assert [r["question_id"] for r in ae.misses(list(reversed(RECORDS)))] == [
        "q1",
        "q2",
        "q5",
        "q7",
    ]


def test_context_kind():
    kinds = [ae.context_kind(r) for r in RECORDS[:2]] + [ae.context_kind(RECORDS[4])]
    assert kinds == ["evidence given", "evidence not given", "no text evidence"]


def test_describe_the_misses():
    assert ae.describe(ae.misses(RECORDS)) == {
        "total": 4,
        "declined": 1,
        "answered": 3,
        "by_group": {"answerable": 3, "unanswerable": 1},
        "by_context": {
            "evidence given": 1,
            "evidence not given": 1,
            "no text evidence": 2,
        },
    }


def test_draw_depends_only_on_the_questions_and_the_seed():
    pool = [record(f"q{i:02d}", 0.0) for i in range(20)]
    sample = ae.draw(pool, 5, seed=0)
    assert ae.draw(list(reversed(pool)), 5, seed=0) == sample
    assert [s["number"] for s in sample] == [1, 2, 3, 4, 5]
    assert len({s["question_id"] for s in sample}) == 5
    assert sample[0] == {
        "number": 1,
        "question_id": sample[0]["question_id"],
        "paper_id": f"paper-{sample[0]['question_id']}",
        "group": "answerable",
        "context": "evidence given",
        "refused": False,
        "answer_type": "extractive",
        "answer_f1": 0.0,
        "evidence_f1": 0.0,
    }


@pytest.mark.parametrize("size", [0, 21])
def test_draw_refuses_sizes_it_cannot_draw(size):
    pool = [record(f"q{i:02d}", 0.0) for i in range(20)]
    with pytest.raises(ValueError):
        ae.draw(pool, size, seed=0)


SAMPLE = [
    {"number": 1, "question_id": "q1"},
    {"number": 2, "question_id": "q2"},
    {"number": 3, "question_id": "q5"},
]


def labels(*changes):
    items = [
        {
            "number": 1,
            "question_id": "q1",
            "category": "declined with evidence given",
            "borderline": False,
            "note": "The first paragraph states it.",
        },
        {
            "number": 2,
            "question_id": "q2",
            "category": "evidence not given",
            "borderline": True,
            "note": "Only a table has it.",
        },
        {
            "number": 3,
            "question_id": "q5",
            "category": "declined with evidence given",
            "borderline": False,
            "note": "The method section states it.",
        },
    ]
    for number, change in changes:
        items[number - 1] = items[number - 1] | change
    return {
        "labelled_by": "Claude (AI assistant), 2026-12-06",
        "reviewed_by_author": False,
        "how": "One category per miss.",
        "labels": items,
    }


def test_complete_labels_have_no_problems():
    assert ae.label_problems(labels(), SAMPLE) == []


@pytest.mark.parametrize(
    "changes",
    [
        [(2, {"question_id": "q9"})],
        [(2, {"number": 1})],
        [(3, {"category": "retrieval"})],
        [(1, {"borderline": "no"})],
        [(1, {"note": ""})],
    ],
)
def test_label_problems(changes):
    assert ae.label_problems(labels(*changes), SAMPLE)


def test_labels_must_cover_the_sample():
    incomplete = labels()
    incomplete["labels"] = incomplete["labels"][:2]
    assert ae.label_problems(incomplete, SAMPLE)
    assert ae.label_problems({"labels": []}, SAMPLE)


def test_count_labels():
    counted = ae.count_labels(labels(), pool_size=12)
    assert counted["labelled_by"] == "Claude (AI assistant), 2026-12-06"
    assert counted["reviewed_by_author"] is False
    assert list(counted["categories"]) == list(ae.CATEGORIES)
    declined = counted["categories"]["declined with evidence given"]
    assert (declined["count"], declined["borderline"]) == (2, 0)
    assert declined["questions"] == [1, 3]
    assert declined["share"] == pytest.approx(2 / 3)
    low, high = declined["ci95"]
    assert 0 <= low <= 2 / 3 <= high <= 1
    missing = counted["categories"]["evidence not given"]
    assert (missing["count"], missing["borderline"]) == (1, 1)
    assert sum(c["count"] for c in counted["categories"].values()) == 3
    # No labels: the upper end is where reading 3 questions finds none 5% of the time.
    unseen = counted["categories"]["wrong yes/no"]
    assert (unseen["count"], unseen["share"]) == (0, 0)
    assert unseen["ci95"] == [0, pytest.approx(1 - 0.05 ** (1 / 3))]


def test_the_author_review_keeps_claudes_category_of_each_changed_label():
    reviewed = labels(
        (
            2,
            {
                "category": "wrong with evidence given",
                "claude_category": "evidence not given",
            },
        )
    )
    reviewed["reviewed_by_author"] = True
    assert ae.label_problems(reviewed, SAMPLE) == []
    counted = ae.count_labels(reviewed, pool_size=12)
    assert counted["reviewed_by_author"] is True
    assert counted["changed_by_author"] == [2]
    assert counted["categories"]["wrong with evidence given"]["questions"] == [2]
    assert counted["categories"]["evidence not given"]["count"] == 0
    assert ae.count_labels(labels(), pool_size=12)["changed_by_author"] == []


@pytest.mark.parametrize(
    ("reviewed", "change", "problem"),
    [
        (
            False,
            {"category": "wrong yes/no", "claude_category": "evidence not given"},
            (
                "label 2: claude_category records a change by the author, so "
                "reviewed_by_author must be true"
            ),
        ),
        (
            True,
            {"claude_category": "retrieval"},
            "label 2: 'retrieval' is not a category",
        ),
        (
            True,
            {"claude_category": "evidence not given"},
            "label 2: claude_category is the same as the category",
        ),
    ],
)
def test_a_change_by_the_author_must_be_recorded_as_one(reviewed, change, problem):
    changed = labels((2, change))
    changed["reviewed_by_author"] = reviewed
    assert ae.label_problems(changed, SAMPLE) == [problem]

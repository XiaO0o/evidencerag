"""Tests for answer scoring: the official QASPER definitions, the refusal groups and the
summaries. Expected values are worked out by hand from the definitions."""

import pytest

from evidencerag import answer_scoring as sc


def released_answer(**changes) -> dict:
    """An answer object as in the released JSON, with no answer until one is given."""
    answer = {
        "unanswerable": False,
        "extractive_spans": [],
        "yes_no": None,
        "free_form_answer": "",
        "evidence": [],
        "highlighted_evidence": [],
    }
    return answer | changes


@pytest.mark.parametrize(
    ("text", "normalised"),
    [
        ("The Cat's hat!", "cats hat"),
        ("an apple and a pear", "apple and pear"),
        ("another theory", "another theory"),  # articles only as whole words
        ("BERT-base,  ELMo", "bertbase elmo"),
        ("", ""),
    ],
)
def test_normalize_answer(text, normalised):
    assert sc.normalize_answer(text) == normalised


@pytest.mark.parametrize(
    ("prediction", "reference", "expected"),
    [
        ("Yes, it does", "Yes", 0.5),  # precision 1/3, recall 1
        ("The BERT model", "BERT model", 1.0),
        ("cat cat dog", "cat dog dog", 2 / 3),  # each word counted as often as shared
        ("BERT", "ELMo", 0.0),
        ("", "Yes", 0.0),
        ("the", "a", 0.0),  # both normalise to nothing
    ],
)
def test_token_f1(prediction, reference, expected):
    assert sc.token_f1(prediction, reference) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("prediction", "reference", "expected"),
    [
        ([], [], 1.0),  # nothing to cite, nothing cited
        (["p"], [], 0.0),
        ([], ["p"], 0.0),
        (["p"], ["p", "q"], 2 / 3),
        (["p", "q"], ["p"], 2 / 3),
        (["p"], ["p", "p"], 2 / 3),  # a repeated reference entry counts twice
        (["p", "p"], ["p"], 2 / 3),
    ],
)
def test_evidence_f1(prediction, reference, expected):
    assert sc.evidence_f1(prediction, reference) == pytest.approx(expected)


def test_an_unanswerable_reference_has_no_evidence():
    answer = released_answer(unanswerable=True, evidence=["A paragraph."])
    assert sc.reference(answer) == {
        "answer": "Unanswerable",
        "evidence": [],
        "type": "none",
    }


@pytest.mark.parametrize(
    ("changes", "text", "kind"),
    [
        ({"extractive_spans": ["BERT", "ELMo"]}, "BERT, ELMo", "extractive"),
        (
            {"extractive_spans": ["BERT"], "free_form_answer": "BERT is used"},
            "BERT",
            "extractive",
        ),
        ({"free_form_answer": "Two datasets"}, "Two datasets", "abstractive"),
        ({"yes_no": True}, "Yes", "boolean"),
        ({"yes_no": False}, "No", "boolean"),
    ],
)
def test_reference_answer_by_kind(changes, text, kind):
    ref = sc.reference(released_answer(**changes))
    assert (ref["answer"], ref["type"]) == (text, kind)


def test_reference_evidence_leaves_out_figures_and_tables_only():
    answer = released_answer(
        yes_no=True,
        evidence=[
            "A paragraph.",
            "FLOAT SELECTED: Table 1: Results.",
            "Experiments ::: Datasets",
            "See FLOAT SELECTED: Figure 2.",  # the mark counts anywhere in the entry
        ],
    )
    assert sc.reference(answer)["evidence"] == [
        "A paragraph.",
        "Experiments ::: Datasets",
    ]


def test_an_annotation_without_an_answer_is_an_error():
    with pytest.raises(ValueError):
        sc.reference(released_answer())


def test_references_by_question():
    split = {
        "1909.00694": {
            "qas": [
                {
                    "question_id": "q1",
                    "answers": [
                        {"annotation_id": "a1", "answer": released_answer(yes_no=True)},
                        {
                            "annotation_id": "a2",
                            "answer": released_answer(unanswerable=True),
                        },
                    ],
                }
            ]
        }
    }
    assert sc.references_by_question(split) == {
        "q1": [
            {"answer": "Yes", "evidence": [], "type": "boolean"},
            {"answer": "Unanswerable", "evidence": [], "type": "none"},
        ]
    }


def ref(answer: str, evidence: list[str], kind: str = "extractive") -> dict:
    return {"answer": answer, "evidence": evidence, "type": kind}


def test_score_takes_the_best_reference_and_its_type():
    references = [ref("a cat sat", [], "abstractive"), ref("cat", [])]
    result = sc.score("cat", [], references)
    assert result["answer_f1"] == 1.0
    assert result["answer_type"] == "extractive"


def test_score_keeps_the_first_reference_on_ties():
    references = [ref("Yes", [], "boolean"), ref("yes", [], "extractive")]
    assert sc.score("yes", [], references)["answer_type"] == "boolean"
    no_overlap = [ref("BERT", [], "abstractive"), ref("ELMo", [])]
    assert sc.score("GPT", [], no_overlap)["answer_type"] == "abstractive"


def test_score_takes_the_best_evidence_separately():
    references = [ref("cat", ["p1"]), ref("dog", ["p2"])]
    result = sc.score("cat", ["p2"], references)
    assert (result["answer_f1"], result["evidence_f1"]) == (1.0, 1.0)


def test_a_refusal_scores_full_marks_against_an_unanswerable_reference():
    references = [ref("Unanswerable", [], "none"), ref("BERT", ["p1"])]
    result = sc.score(sc.REFUSAL, [], references)
    assert result == {"answer_f1": 1.0, "evidence_f1": 1.0, "answer_type": "none"}


def test_a_question_needs_a_reference():
    with pytest.raises(ValueError):
        sc.score("cat", [], [])


@pytest.mark.parametrize(
    ("flags", "group"),
    [
        ([True], "unanswerable"),
        ([True, True], "unanswerable"),
        ([False, False], "answerable"),
        ([True, False], "disputed"),
    ],
)
def test_question_group(flags, group):
    assert sc.question_group([{"unanswerable": flag} for flag in flags]) == group


def record(
    question_id,
    paper_id,
    group,
    refused,
    answer_f1,
    evidence_f1,
    answer_type="extractive",
    evidence_in_context=True,
    answer="",
    evidence=(),
):
    return {
        "question_id": question_id,
        "paper_id": paper_id,
        "group": group,
        "evidence_in_context": evidence_in_context,
        "refused": refused,
        "answer": answer,
        "evidence": list(evidence),
        "answer_type": answer_type,
        "scores": {"answer_f1": answer_f1, "evidence_f1": evidence_f1},
    }


RECORDS = [
    record("q1", "p1", "unanswerable", True, 1.0, 1.0, "none", None),
    record(
        "q2", "p1", "answerable", False, 0.5, 0.0, answer="the cat sat", evidence=["a"]
    ),
    record("q3", "p2", "answerable", True, 0.0, 0.0, "boolean", False),
    record(
        "q4",
        "p2",
        "disputed",
        False,
        0.25,
        1.0,
        "abstractive",
        answer="Yes.",
        evidence=["a", "b"],
    ),
]


def test_summarise():
    result = sc.summarise(RECORDS, samples=50, seed=0, split="train")
    assert result["questions"] == {
        "total": 4,
        "answerable": 2,
        "unanswerable": 1,
        "disputed": 1,
    }
    assert result["papers"] == 2
    assert result["metrics"]["answer_f1"]["value"] == pytest.approx(0.4375)
    assert result["metrics"]["evidence_f1"]["value"] == pytest.approx(0.5)
    for metric in result["metrics"].values():
        low, high = metric["ci95"]
        assert low <= metric["value"] <= high
    assert result["answer_f1_by_type"] == {
        "extractive": {"questions": 1, "value": 0.5},
        "abstractive": {"questions": 1, "value": 0.25},
        "boolean": {"questions": 1, "value": 0.0},
        "none": {"questions": 1, "value": 1.0},
    }
    assert result["answered"] == {
        "share": 0.5,
        "mean_answer_words": 1.5,  # "cat sat" and "yes"
        "mean_cited_paragraphs": 1.5,
    }


def test_refusals_by_group():
    refusals = sc.summarise(RECORDS, samples=50, seed=0, split="train")["refusals"]
    assert refusals["all_questions"] == 0.5
    assert refusals["unanswerable"]["questions"] == 1
    assert refusals["unanswerable"]["refused"]["value"] == 1.0
    assert refusals["answerable"]["questions"] == 2
    assert refusals["answerable"]["refused"]["value"] == 0.5
    assert refusals["answerable"]["by_context"] == {
        "evidence_in_context": {"questions": 1, "refused": 0.0},
        "evidence_not_in_context": {"questions": 1, "refused": 1.0},
        "no_text_evidence": {"questions": 0, "refused": None},
    }
    assert refusals["disputed"] == {"questions": 1}


def test_on_dev_every_refusal_group_has_a_share_with_an_interval():
    on_train = sc.summarise(RECORDS, samples=50, seed=0, split="train")["refusals"]
    on_dev = sc.summarise(RECORDS, samples=50, seed=0, split="dev")["refusals"]
    for group in ("all_questions", "unanswerable"):
        assert on_dev[group] == on_train[group]
    by_context = on_dev["answerable"]["by_context"]
    assert by_context["evidence_in_context"]["refused"]["value"] == 0.0
    assert by_context["evidence_not_in_context"]["refused"]["value"] == 1.0
    assert by_context["no_text_evidence"] == {"questions": 0, "refused": None}
    assert on_dev["disputed"]["questions"] == 1
    assert on_dev["disputed"]["refused"]["value"] == 0.0
    for group in (by_context["evidence_in_context"], on_dev["disputed"]):
        low, high = group["refused"]["ci95"]
        assert low <= group["refused"]["value"] <= high
    test = sc.summarise(RECORDS, samples=50, seed=0, split="test")["refusals"]
    assert test == on_dev


def test_an_empty_group_has_no_share():
    answered = [r for r in RECORDS if r["group"] != "unanswerable"]
    refusals = sc.summarise(answered, samples=20, seed=0, split="train")["refusals"]
    assert refusals["unanswerable"] == {"questions": 0, "refused": None}


def test_summarise_is_repeatable():
    for split in ("train", "dev"):
        first = sc.summarise(RECORDS, 50, 0, split=split)
        assert first == sc.summarise(RECORDS, 50, 0, split=split)


def test_compare_pairs_the_same_questions():
    baseline = [r | {"refused": True} for r in RECORDS]
    better = [
        r
        | {"scores": {"answer_f1": r["scores"]["answer_f1"] + 0.1, "evidence_f1": 0.0}}
        for r in RECORDS[:3]
    ] + [RECORDS[3]]
    result = sc.compare(better, baseline, samples=50, seed=0)
    assert result["metrics"]["answer_f1"]["difference"] == pytest.approx(0.075)
    assert result["metrics"]["evidence_f1"]["difference"] == pytest.approx(-0.25)
    assert result["answer_f1_changes"] == {"higher": 3, "lower": 0, "same": 1}
    assert result["refusal_changes"] == {
        "refused_in_both": 2,
        "refused_only_here": 0,
        "refused_only_in_baseline": 2,
        "answered_in_both": 0,
    }


def test_compare_refuses_different_questions():
    with pytest.raises(ValueError):
        sc.compare(RECORDS, RECORDS[::-1], samples=10, seed=0)


def test_the_recorded_comparison_adds_an_outcome_on_dev_only():
    shifted = [
        r
        | {
            "scores": {
                "answer_f1": r["scores"]["answer_f1"] + 0.1,
                "evidence_f1": r["scores"]["evidence_f1"] - 0.1,
            }
        }
        for r in RECORDS
    ]
    on_train = sc.recorded_comparison(shifted, RECORDS, 50, 0, split="train")
    assert on_train == sc.compare(shifted, RECORDS, samples=50, seed=0)
    on_dev = sc.recorded_comparison(shifted, RECORDS, 50, 0, split="dev")
    assert on_dev.pop("outcome_on_dev") == {
        "answer_f1": "confirmed",
        "evidence_f1": "reversed",
    }
    assert on_dev == on_train


def test_question_group_given():
    assert [sc.question_group_given(r) for r in RECORDS] == [
        "unanswerable",
        "evidence_in_context",
        "evidence_not_in_context",
        "disputed",
    ]
    no_text = record(
        "q5", "p3", "answerable", False, 0.0, 1.0, evidence_in_context=None
    )
    assert sc.question_group_given(no_text) == "no_text_evidence"


def test_compare_by_group_uses_the_groups_of_the_baseline():
    baseline = [r | {"context": ["a"]} for r in RECORDS]
    # q3 now gets the evidence and answers; in its own record it would be in another
    # group, but it stays in the group the baseline gave it.
    here = [dict(r) for r in baseline]
    here[2] = here[2] | {
        "context": ["b"],
        "evidence_in_context": True,
        "refused": False,
        "scores": {"answer_f1": 0.8, "evidence_f1": 1.0},
    }
    groups = sc.compare_by_group(here, baseline, samples=50, seed=0)

    assert list(groups) == list(sc.QUESTION_GROUPS)
    assert groups["no_text_evidence"] == {"questions": 0}
    gained = groups["evidence_not_in_context"]
    assert gained["questions"] == 1
    assert gained["same_context"] == 0
    assert gained["values"]["answer_f1"] == {"baseline": 0.0, "here": 0.8}
    assert gained["metrics"]["answer_f1"]["difference"] == pytest.approx(0.8)
    assert gained["refusal_changes"]["refused_only_in_baseline"] == 1
    assert gained["contribution"]["answer_f1"] == pytest.approx(0.2)
    unchanged = groups["evidence_in_context"]
    assert unchanged["same_context"] == 1
    assert unchanged["metrics"]["answer_f1"] == {"difference": 0.0, "ci95": [0.0, 0.0]}
    # The contributions sum to the difference over all questions.
    overall = sc.compare(here, baseline, samples=50, seed=0)["metrics"]
    for metric in sc.METRICS:
        total = sum(
            g["contribution"][metric] for g in groups.values() if g["questions"]
        )
        assert total == pytest.approx(overall[metric]["difference"])


def test_compare_by_group_refuses_different_questions():
    with pytest.raises(ValueError):
        sc.compare_by_group(RECORDS, RECORDS[::-1], samples=10, seed=0)

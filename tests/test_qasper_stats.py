"""Tests for the statistics, on a hand-built split whose answers can be counted by eye."""

import pytest

from evidencerag import qasper_stats as qs


def answer(*, spans=(), free="", yes_no=None, unanswerable=False, evidence=()):
    return {
        "answer": {
            "unanswerable": unanswerable,
            "extractive_spans": list(spans),
            "yes_no": yes_no,
            "free_form_answer": free,
            "evidence": list(evidence),
            "highlighted_evidence": [],
        }
    }


@pytest.fixture
def split():
    return {
        "p1": {
            "title": "T1",
            "abstract": "An abstract.",
            "full_text": [
                {
                    "section_name": "Intro",
                    "paragraphs": ["one two three", "", "same same"],
                },
                {
                    "section_name": "Method ::: Loss",
                    "paragraphs": ["same same", "see BIBREF0 "],
                },
                {
                    "section_name": None,
                    "paragraphs": ["a $x$ b INLINEFORM0 c INLINEFORM1"],
                },
            ],
            "figures_and_tables": [{"file": "t.png", "caption": "Table 1: Results."}],
            "qas": [
                {
                    "question": "q1",
                    "answers": [
                        answer(spans=["two"], evidence=["one two three"]),
                        answer(unanswerable=True),
                    ],
                },
                {
                    "question": "q2",
                    "answers": [
                        answer(
                            free="x",
                            evidence=[
                                "FLOAT SELECTED: Table 1: Results.",
                                "see BIBREF0",
                                "same same",
                                "An abstract.",
                            ],
                        )
                    ],
                },
                {
                    "question": "q3",
                    "answers": [answer(yes_no=False, evidence=["FLOAT SELECTED: x"])],
                },
            ],
        },
        "p2": {
            "title": "T2",
            "abstract": "Body abstract.",
            "full_text": [
                {"section_name": "Only", "paragraphs": ["Body  abstract.", "tail"]}
            ],
            "figures_and_tables": [],
            "qas": [
                {
                    "question": "q4",
                    "answers": [answer(free="y", evidence=["nowhere", "Only"])],
                }
            ],
        },
    }


def test_percentile_is_nearest_rank():
    values = list(range(1, 101))
    assert qs.percentile(values, 50) == 50
    assert qs.percentile(values, 99) == 99
    assert qs.percentile([5], 90) == 5
    assert qs.percentile([1, 2, 3], 90) == 3


def test_yes_no_false_is_an_answer():
    assert qs.answer_types(answer(yes_no=False)["answer"]) == ["yes_no"]
    assert qs.answer_types(answer()["answer"]) == []


def test_count_basic(split):
    assert qs.count_basic(split) == {"papers": 2, "questions": 4, "answers": 5}


def test_corpus_stats(split):
    c = qs.corpus_stats(split)
    assert c["paragraphs"] == 8
    assert c["empty_paragraphs"] == 1
    assert c["duplicate_nonempty_paragraphs"] == 1
    assert c["papers_with_duplicate_paragraphs"] == 1
    assert c["words_per_nonempty_paragraph"]["max"] == 6
    assert c["placeholder_occurrences"] == {"INLINEFORM": 2, "BIBREF": 1}
    assert c["papers_with_placeholder"]["$...$"] == 1
    assert c["null_section_names"] == 1
    assert c["hierarchical_section_names"] == 1
    assert c["papers_with_abstract_as_paragraph"] == 1


def test_annotation_stats(split):
    a = qs.annotation_stats(split)
    assert a["answers_per_question"] == {1: 3, 2: 1}
    assert a["answer_types"] == {
        "extractive": 1,
        "free_form": 2,
        "yes_no": 1,
        "unanswerable": 1,
    }
    assert a["questions_with_several_answers"] == 1
    assert a["questions_disagreeing_on_unanswerable"] == 1
    assert a["questions_any_unanswerable"] == 1
    assert a["questions_all_unanswerable"] == 0
    assert a["evidence_entries"] == 8
    assert a["evidence_entries_float"] == 2
    assert a["answerable_answers_by_evidence"] == {
        "text only": 2,
        "text and figure/table": 1,
        "figure/table only": 1,
    }
    # exact: "one two three" -> 1, "see BIBREF0" -> 0, "same same" -> 2,
    # "An abstract." -> 0, "nowhere" -> 0, "Only" (a section name) -> 0
    assert a["text_evidence_exact_matches"] == {0: 4, 1: 1, 2: 1}
    # normalised: "see BIBREF0" now matches the paragraph with a trailing space
    assert a["text_evidence_normalised_matches"] == {0: 3, 1: 2, 2: 1}
    assert a["unmatched_text_evidence"] == {
        "equals the abstract": 1,
        "equals a section name": 1,
        "not found": 1,
    }
    assert a["questions_with_matched_text_evidence"] == 2


def test_split_overlap():
    ids = {"train": {"a", "b"}, "dev": {"b", "c"}, "test": {"d"}}
    assert qs.split_overlap(ids) == {
        "dev & test": 0,
        "dev & train": 1,
        "test & train": 0,
    }


def test_question_stats(split):
    stats = qs.question_stats(split)
    # q1 and q2 have mapped text evidence; q3 cites only a table;
    # q4 cites "nowhere" and a section name, neither of which is a paragraph.
    assert stats["scorability"] == {
        "scorable": 2,
        "only figure/table evidence": 1,
        "only section names as evidence": 1,
    }
    assert stats["annotator_evidence_agreement"] == {}


def test_question_stats_compares_annotators():
    def paper(evidence_a, evidence_b):
        return {
            "abstract": "",
            "full_text": [{"section_name": "S", "paragraphs": ["p1", "p2", "p3"]}],
            "figures_and_tables": [],
            "qas": [
                {
                    "question": "q",
                    "answers": [
                        answer(free="x", evidence=evidence_a),
                        answer(free="x", evidence=evidence_b),
                    ],
                }
            ],
        }

    split = {
        "same": paper(["p1"], ["p1"]),
        "overlap": paper(["p1", "p2"], ["p2"]),
        "disjoint": paper(["p1"], ["p3"]),
        "unanswerable": {
            **paper([], []),
            "qas": [{"question": "q", "answers": [answer(unanswerable=True)]}],
        },
    }
    stats = qs.question_stats(split)
    assert stats["annotator_evidence_agreement"] == {
        "identical paragraph sets": 1,
        "overlapping but different": 1,
        "at least one pair with nothing in common": 1,
    }
    assert stats["scorability"] == {
        "scorable": 3,
        "every annotator said unanswerable": 1,
    }

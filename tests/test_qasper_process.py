"""Tests for corpus and annotation processing, on one hand-built paper."""

import json

import pytest

from evidencerag import qasper_process as qp


def answer(annotation_id, *, free="", unanswerable=False, evidence=()):
    return {
        "annotation_id": annotation_id,
        "answer": {
            "unanswerable": unanswerable,
            "extractive_spans": [],
            "yes_no": None,
            "free_form_answer": free,
            "evidence": list(evidence),
            "highlighted_evidence": ["a sentence"],
        },
    }


@pytest.fixture
def paper():
    return {
        "title": "A Title",
        "abstract": "The abstract.",
        "full_text": [
            {"section_name": "Intro", "paragraphs": ["first", "", "repeat"]},
            {"section_name": "Method", "paragraphs": ["", "repeat", "last one "]},
        ],
        "figures_and_tables": [{"file": "t.png", "caption": "Table 1: Results."}],
        "qas": [
            {
                "question_id": "q1",
                "question": "What?",
                "answers": [
                    answer(
                        "a1",
                        free="x",
                        evidence=[
                            "last one",
                            "repeat",
                            "FLOAT SELECTED: Table 1: Results.",
                            "Method",
                            "The abstract.",
                        ],
                    ),
                    answer("a2", unanswerable=True),
                ],
            }
        ],
    }


def test_ids_are_positions_in_the_raw_file(paper):
    corpus = qp.build_corpus("1234.56789", paper)
    assert [u["paragraph_id"] for u in corpus] == [
        "1234.56789:abs",
        "1234.56789:s00:p000",
        "1234.56789:s00:p002",
        "1234.56789:s01:p001",
        "1234.56789:s01:p002",
    ]
    for unit in corpus[1:]:
        raw = paper["full_text"][unit["section_index"]]["paragraphs"][
            unit["paragraph_index"]
        ]
        assert unit["text"] == raw


def test_empty_paragraphs_keep_their_index_but_are_not_in_the_corpus(paper):
    corpus = qp.build_corpus("p", paper)
    assert all(u["text"].strip() for u in corpus)
    assert "p:s00:p001" not in {u["paragraph_id"] for u in corpus}
    assert "p:s00:p002" in {u["paragraph_id"] for u in corpus}


def test_ids_do_not_depend_on_text(paper):
    before = [u["paragraph_id"] for u in qp.build_corpus("p", paper)]
    paper["full_text"][0]["paragraphs"][0] = "completely different text"
    assert [u["paragraph_id"] for u in qp.build_corpus("p", paper)] == before


def test_paper_without_abstract_has_no_abstract_unit(paper):
    paper["abstract"] = "  "
    assert all(u["section_index"] is not None for u in qp.build_corpus("p", paper))


def test_corpus_contains_no_annotation_content(paper):
    dumped = json.dumps(qp.build_corpus("p", paper))
    for forbidden in ("What?", "evidence", "answer", "q1", "a sentence"):
        assert forbidden not in dumped
    assert set(qp.build_corpus("p", paper)[0]) == {
        "paragraph_id",
        "paper_id",
        "section_index",
        "paragraph_index",
        "section_name",
        "text",
    }


def test_evidence_is_classified_and_mapped(paper):
    (question,) = qp.build_annotations("p", paper)
    first, second = question["answers"]
    assert [(e["kind"], e["paragraph_ids"]) for e in first["evidence"]] == [
        ("paragraph", ["p:s01:p002"]),  # matches despite the trailing space
        ("paragraph", ["p:s00:p002", "p:s01:p001"]),  # repeated paragraph: both
        ("figure_or_table", []),
        ("section_name", []),
        ("unmatched", []),  # the abstract is not an evidence target
    ]
    assert first["evidence_paragraph_ids"] == ["p:s00:p002", "p:s01:p001", "p:s01:p002"]
    assert first["answer_type"] == "free_form"
    assert second["answer_type"] == "unanswerable"
    assert second["evidence_paragraph_ids"] == []
    assert question["question_id"] == "q1"
    assert first["annotation_id"] == "a1"


def test_summary_counts(paper):
    split = {"p": paper}
    papers, corpus, annotations = qp.process_split(split)
    assert papers == [{"paper_id": "p", "title": "A Title", "units": 5}]
    summary = qp.summarise(split, corpus, annotations)
    assert summary["raw_paragraphs"] == 6
    assert summary["empty_paragraphs_skipped"] == 2
    assert summary["body_paragraphs"] == 4
    assert summary["abstracts"] == 1
    assert summary["evidence_by_kind"] == {
        "paragraph": 2,
        "figure_or_table": 1,
        "section_name": 1,
        "unmatched": 1,
    }
    assert summary["evidence_mapped_to_several_paragraphs"] == 1
    assert summary["scorable_questions"] == 1

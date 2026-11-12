"""Tests for single-paper retrieval."""

import json

import pytest

from evidencerag.retrieval import NotACorpusFile, load_corpus, search_bm25


def unit(paragraph_id, text, paper_id="p", section="S"):
    return {
        "paragraph_id": paragraph_id,
        "paper_id": paper_id,
        "section_index": 0,
        "paragraph_index": 0,
        "section_name": section,
        "text": text,
    }


@pytest.fixture
def units():
    return [
        unit("p:s00:p000", "We study sentiment in tweets."),
        unit(
            "p:s00:p001",
            "The seed lexicon consists of positive and negative predicates.",
        ),
        unit("p:s00:p002", "Results are shown in the table."),
        unit("p:s00:p003", "A lexicon is a list of words."),
    ]


def test_most_relevant_paragraph_is_first(units):
    results = search_bm25(units, "What is the seed lexicon?")
    assert results[0]["paragraph_id"] == "p:s00:p001"
    assert [r["rank"] for r in results] == list(range(1, len(results) + 1))
    assert results == sorted(results, key=lambda r: -r["score"])


def test_paragraphs_without_a_shared_term_are_not_returned(units):
    results = search_bm25(units, "seed")
    assert [r["paragraph_id"] for r in results] == ["p:s00:p001"]


def test_no_match_returns_nothing(units):
    assert search_bm25(units, "quantum chromodynamics") == []
    assert search_bm25(units, "???") == []
    assert search_bm25([], "anything") == []


def test_top_k_limits_the_result(units):
    assert len(search_bm25(units, "the lexicon is a table", top_k=2)) == 2


def test_ties_keep_the_order_of_the_paper():
    units = [unit("p:s00:p000", "alpha beta"), unit("p:s00:p001", "alpha beta")]
    results = search_bm25(units, "alpha")
    assert [r["paragraph_id"] for r in results] == ["p:s00:p000", "p:s00:p001"]


def test_rarity_is_relative_to_the_given_paper():
    # "sentiment" is in every paragraph of this paper, "lexicon" in one.
    units = [
        unit("p:s00:p000", "sentiment sentiment sentiment"),
        unit("p:s00:p001", "sentiment lexicon"),
        unit("p:s00:p002", "sentiment analysis"),
    ]
    assert search_bm25(units, "sentiment lexicon")[0]["paragraph_id"] == "p:s00:p001"


def test_load_corpus_groups_by_paper_in_file_order(tmp_path):
    path = tmp_path / "corpus.jsonl"
    records = [
        unit("a:s00:p000", "one", paper_id="a"),
        unit("b:s00:p000", "two", paper_id="b"),
        unit("a:s00:p001", "three", paper_id="a"),
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    corpus = load_corpus(path)
    assert list(corpus) == ["a", "b"]
    assert [u["paragraph_id"] for u in corpus["a"]] == ["a:s00:p000", "a:s00:p001"]


def test_load_corpus_rejects_an_annotation_file(tmp_path):
    path = tmp_path / "annotations.jsonl"
    path.write_text(
        json.dumps(
            {"question_id": "q", "paper_id": "p", "question": "?", "answers": []}
        )
        + "\n"
    )
    with pytest.raises(NotACorpusFile):
        load_corpus(path)

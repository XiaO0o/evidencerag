"""Tests for single-paper retrieval."""

import json

import pytest

from evidencerag.retrieval import (
    NotACorpusFile,
    load_corpus,
    make_retriever,
    search_bm25,
    search_random,
)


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


# --- parameters, the random baseline, building a retriever from a config ------------


def test_bm25_parameters_are_passed_through():
    units = [unit("p:s00:p000", "alpha"), unit("p:s00:p001", "alpha beta gamma delta")]
    with_penalty = search_bm25(units, "alpha", b=0.75)
    no_penalty = search_bm25(units, "alpha", b=0)
    # Without the length penalty both units score the same; with it the short one wins.
    assert no_penalty[0]["score"] == pytest.approx(no_penalty[1]["score"])
    assert with_penalty[0]["score"] > with_penalty[1]["score"]


def test_random_search_is_repeatable_and_stays_inside_the_paper(units):
    first = search_random(units, "any question", top_k=3, seed=0)
    assert first == search_random(units, "any question", top_k=3, seed=0)
    ids = [r["paragraph_id"] for r in first]
    assert len(ids) == len(set(ids)) == 3
    assert set(ids) <= {u["paragraph_id"] for u in units}
    assert [r["rank"] for r in first] == [1, 2, 3]


def test_random_search_returns_everything_when_the_paper_is_small(units):
    assert len(search_random(units, "q", top_k=10)) == len(units)
    assert search_random([], "q") == []


def test_random_search_does_not_look_at_the_question_words(units):
    # A question sharing no word with the paper still gets results, unlike BM25.
    assert search_bm25(units, "zzzz") == []
    assert len(search_random(units, "zzzz", top_k=2)) == 2


def test_make_retriever_builds_the_configured_method(units):
    retriever = make_retriever({"method": "bm25", "k1": 1.5, "b": 0.75})
    assert retriever(units, "seed lexicon", top_k=2) == search_bm25(
        units, "seed lexicon", top_k=2, k1=1.5, b=0.75
    )
    other = make_retriever({"method": "bm25", "k1": 1.5, "b": 0.0})
    assert other(units, "the lexicon", top_k=4) == search_bm25(
        units, "the lexicon", top_k=4, k1=1.5, b=0.0
    )


def test_make_retriever_rejects_incomplete_or_misspelt_configs():
    with pytest.raises(ValueError, match="unknown retriever method"):
        make_retriever({"method": "bm52", "k1": 1.5, "b": 0.75})
    with pytest.raises(ValueError, match="unknown retriever method"):
        make_retriever({"k1": 1.5, "b": 0.75})
    with pytest.raises(ValueError, match="exactly the parameters"):
        make_retriever({"method": "bm25", "k1": 1.5})  # b missing: no silent default
    with pytest.raises(ValueError, match="exactly the parameters"):
        make_retriever({"method": "bm25", "K1": 1.5, "b": 0.75})  # misspelt
    with pytest.raises(ValueError, match="exactly the parameters"):
        make_retriever({"method": "random", "seed": 0, "k1": 1.5})

"""BM25 tests. Expected scores are worked out by hand in the comments."""

import math

import pytest

from evidencerag.bm25 import BM25, tokenize


def test_tokenize_lowercases_and_drops_everything_but_letters_and_digits():
    assert tokenize("The Seed-Lexicon (BIBREF0) has 15 words!") == [
        "the",
        "seed",
        "lexicon",
        "bibref0",
        "has",
        "15",
        "words",
    ]
    assert tokenize("  ... ") == []


@pytest.fixture
def index():
    # Three documents, lengths 2, 3, 1 -> average length 2.
    return BM25([["a", "b"], ["a", "a", "c"], ["d"]])


def test_single_term_score_by_hand(index):
    # "b" is in 1 of 3 documents: idf = ln(1 + (3 - 1 + 0.5) / (1 + 0.5)) = ln(8/3)
    # Document 0: tf = 1, length 2 = average, so norm = 1.5 * (0.25 + 0.75 * 1) = 1.5
    # score = idf * 1 * 2.5 / (1 + 1.5) = idf
    scores = index.scores(["b"])
    assert scores[0] == pytest.approx(math.log(8 / 3))
    assert scores[0] == pytest.approx(0.980829, abs=1e-6)
    assert scores[1] == 0
    assert scores[2] == 0


def test_repeats_and_length_by_hand(index):
    # "a" is in 2 of 3 documents: idf = ln(1 + 1.5 / 2.5) = ln(1.6)
    # Document 0: tf = 1, norm = 1.5              -> idf * 2.5 / 2.5   = idf
    # Document 1: tf = 2, length 3, norm = 1.5 * (0.25 + 0.75 * 1.5) = 2.0625
    #                                             -> idf * 5 / 4.0625
    idf = math.log(1.6)
    scores = index.scores(["a"])
    assert scores[0] == pytest.approx(idf)
    assert scores[1] == pytest.approx(idf * 5 / 4.0625)
    # Two occurrences beat one, but by less than double, and despite the longer document.
    assert scores[0] < scores[1] < 2 * scores[0]


def test_scores_of_several_terms_add_up(index):
    both = index.scores(["a", "b"])
    assert both[0] == pytest.approx(index.scores(["a"])[0] + index.scores(["b"])[0])


def test_rarer_term_weighs_more(index):
    assert index.idf["b"] > index.idf["a"] > 0


def test_term_in_every_document_still_scores_above_zero():
    index = BM25([["x", "y"], ["x", "z"]])
    assert index.idf["x"] == pytest.approx(math.log(1 + 0.5 / 2.5))
    assert all(score > 0 for score in index.scores(["x"]))


def test_repeating_a_query_term_changes_nothing(index):
    assert index.scores(["a", "a", "a"]) == index.scores(["a"])


def test_unknown_terms_and_empty_queries_score_zero(index):
    assert index.scores(["zzz"]) == [0, 0, 0]
    assert index.scores([]) == [0, 0, 0]


def test_empty_documents_do_not_break_scoring():
    assert BM25([]).scores(["a"]) == []
    assert BM25([[], []]).scores(["a"]) == [0, 0]
    assert BM25([[], ["a"]]).scores(["a"])[1] > 0


def test_b_zero_turns_off_the_length_penalty():
    documents = [["a"], ["a", "x", "x", "x", "x"]]
    no_penalty = BM25(documents, b=0).scores(["a"])
    assert no_penalty[0] == pytest.approx(no_penalty[1])
    with_penalty = BM25(documents, b=0.75).scores(["a"])
    assert with_penalty[0] > with_penalty[1]

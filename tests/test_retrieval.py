"""Tests for single-paper retrieval."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest
import snowballstemmer

from evidencerag.retrieval import (
    NotACorpusFile,
    analyse,
    changed_options,
    configs_within,
    dense_settings,
    dense_stores,
    devices,
    indexed_text,
    load_corpus,
    make_retriever,
    models,
    on_device,
    search_bm25,
    search_random,
    stores_on_device,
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
    with pytest.raises(ValueError, match="needs the parameters"):
        make_retriever({"method": "bm25", "k1": 1.5})  # b missing: no silent default
    with pytest.raises(ValueError, match="needs the parameters"):
        make_retriever({"method": "bm25", "K1": 1.5, "b": 0.75})  # misspelt
    with pytest.raises(ValueError, match="needs the parameters"):
        make_retriever({"method": "random", "seed": 0, "k1": 1.5})
    with pytest.raises(ValueError, match="needs the parameters"):
        make_retriever({"method": "bm25", "k1": 1.5, "b": 0.75, "stemer": None})


# --- options: stemming, the abstract, section names ---------------------------------


def ids(results):
    return [r["paragraph_id"] for r in results]


def test_analyse_without_a_stemmer_is_tokenize():
    assert analyse("Datasets, outperforming!") == ["datasets", "outperforming"]


def test_snowball_reduces_word_forms_to_one_stem():
    assert analyse(
        "Datasets dataset, outperforming outperform", "snowball-english"
    ) == [
        "dataset",
        "dataset",
        "outperform",
        "outperform",
    ]
    with pytest.raises(ValueError, match="unknown stemmer"):
        analyse("words", "porter")


def test_searches_side_by_side_do_not_mix_up_their_words():
    # Claude can ask for several searches in one reply. LangChain runs them at once, each
    # in a thread of its own.
    beginnings = [f"{a}{b}t" for a in "bcdfghlmnprst" for b in "aeiou"]
    endings = ["s", "ed", "ing", "ization", "iveness", "fulness", "ational"]
    words = [beginning + ending for beginning in beginnings for ending in endings]
    text, stemmer = " ".join(words), "snowball-english"
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)  # The threads take turns as often as they can.
    try:
        with ThreadPoolExecutor(4) as pool:
            running = [pool.submit(analyse, text, stemmer) for _ in range(4)]
    finally:
        sys.setswitchinterval(interval)
    expected = snowballstemmer.stemmer("english").stemWords(words)
    assert [done.result() for done in running] == [expected] * 4


def test_stemming_finds_a_paragraph_that_uses_another_word_form():
    units = [
        unit("p:s00:p000", "The datasets were collected from news sites."),
        unit("p:s00:p001", "We report accuracy."),
    ]
    question = "Which dataset is used?"
    assert search_bm25(units, question) == []  # "datasets" is not "dataset"
    assert ids(search_bm25(units, question, stemmer="snowball-english")) == [
        "p:s00:p000"
    ]


def test_stemming_applies_to_the_question_as_well():
    units = [unit("p:s00:p000", "One dataset."), unit("p:s00:p001", "Other text.")]
    assert ids(search_bm25(units, "datasets", stemmer="snowball-english")) == [
        "p:s00:p000"
    ]


def with_abstract():
    return [
        unit("p:abs", "We release a seed lexicon and a corpus.", section="Abstract"),
        unit("p:s00:p000", "The seed lexicon has fifteen words."),
        unit("p:s00:p001", "The corpus is large."),
        unit("p:s00:p002", "Unrelated text about training."),
    ]


def test_abstract_can_be_left_out_of_the_ranking():
    units = with_abstract()
    assert "p:abs" in ids(search_bm25(units, "seed lexicon corpus"))
    without = search_bm25(units, "seed lexicon corpus", rank_abstract=False)
    assert "p:abs" not in ids(without)
    # Statistics are computed without the abstract too: the same as removing it.
    assert without == search_bm25(units[1:], "seed lexicon corpus")


def test_section_names_are_scored_but_not_shown():
    units = [
        unit("p:s00:p000", "We use two corpora.", section="Experiments ::: Datasets"),
        unit("p:s01:p000", "We use a large model.", section="Model"),
    ]
    assert search_bm25(units, "Which datasets?") == []
    found = search_bm25(units, "Which datasets?", index_section_names=True)
    assert ids(found) == ["p:s00:p000"]
    assert found[0]["text"] == "We use two corpora."  # the heading is not added
    assert found[0]["section_name"] == "Experiments ::: Datasets"


def test_empty_section_name_adds_nothing():
    plain = unit("p:s00:p000", "Text.", section="")
    assert indexed_text(plain, section_names=True) == "Text."
    assert indexed_text(unit("p:s00:p000", "Text.", section="A ::: B"), True) == (
        "A ::: B\nText."
    )


def test_default_options_are_the_baseline():
    units = with_abstract()
    for question in ("seed lexicon corpus", "training text", "large corpus"):
        assert search_bm25(units, question, top_k=10) == search_bm25(
            units,
            question,
            top_k=10,
            stemmer=None,
            rank_abstract=True,
            index_section_names=False,
        )


def test_make_retriever_accepts_options_with_allowed_values():
    units = with_abstract()
    config = {
        "method": "bm25",
        "k1": 1.5,
        "b": 0.75,
        "stemmer": "snowball-english",
        "rank_abstract": False,
        "index_section_names": True,
    }
    assert make_retriever(config)(units, "seed lexicons", top_k=3) == search_bm25(
        units,
        "seed lexicons",
        top_k=3,
        stemmer="snowball-english",
        rank_abstract=False,
        index_section_names=True,
    )


@pytest.mark.parametrize(
    "option",
    [
        {"stemmer": "porter"},
        {"rank_abstract": 0},  # 0 == False in Python, but it is not a flag
        {"rank_abstract": "false"},
        {"index_section_names": None},
    ],
)
def test_make_retriever_rejects_option_values_not_allowed(option):
    with pytest.raises(ValueError, match="must be one of"):
        make_retriever({"method": "bm25", "k1": 1.5, "b": 0.75} | option)


def test_changed_options():
    base = {"method": "bm25", "k1": 1.5, "b": 0.75}
    assert changed_options(base) == {}
    assert changed_options(base | {"stemmer": None, "rank_abstract": True}) == {}
    assert changed_options(base | {"rank_abstract": False}) == {"rank_abstract": False}
    assert changed_options({"method": "random", "seed": 0}) == {}


DENSE = {
    "method": "dense",
    "model": "fake/model",
    "revision": "abc123",
    "query_instruction": "Find the answer",
    "max_length": 8,
}


def test_dense_settings_take_search_dense_s_defaults():
    settings = dense_settings(DENSE)
    assert (settings.model, settings.max_length) == ("fake/model", 8)
    assert (settings.device, settings.dtype) == ("cpu", "float32")
    assert dense_settings(DENSE | {"device": "mps"}).device == "mps"


def test_dense_stores_are_those_of_every_dense_part():
    bm25 = {"method": "bm25", "k1": 1.5, "b": 0.75}
    fusion = {"method": "fusion", "components": [bm25, DENSE], "k": 60}
    rerank = {"method": "rerank", "first_stage": fusion, "depth": 20}
    name = dense_settings(DENSE).store_name()
    assert dense_stores(rerank) == dense_stores(fusion) == [name]
    assert dense_stores(bm25) == []
    other = fusion | {"components": [DENSE, DENSE | {"device": "mps"}]}
    assert len(dense_stores(other)) == 2  # another device can give other vectors


def served_like() -> dict:
    """A config shaped as the served one: a reranker over fused BM25 and dense, on mps."""
    bm25 = {"method": "bm25", "k1": 1.5, "b": 0.75}
    dense = DENSE | {"device": "mps"}
    fusion = {"method": "fusion", "components": [bm25, dense], "k": 60}
    return {
        "method": "rerank",
        "first_stage": fusion,
        "depth": 20,
        "model": "fake/reranker",
        "revision": "def456",
        "instruction": "Judge",
        "max_length": 8,
        "device": "mps",
    }


def without_devices(config: dict) -> list[dict]:
    return [
        {
            name: value
            for name, value in part.items()
            if name not in ("device", "components", "first_stage")
        }
        for part in configs_within(config)
    ]


def test_devices_are_those_the_models_run_on():
    config = served_like()
    assert devices(config) == ["mps"]
    assert devices(config["first_stage"]["components"][0]) == []  # BM25 has no model
    assert devices(DENSE) == ["cpu"]  # the default


def test_on_device_moves_the_models_and_changes_nothing_else():
    config = served_like()
    moved = on_device(config, "cpu")
    assert devices(moved) == ["cpu"]
    assert without_devices(moved) == without_devices(config)
    assert devices(config) == ["mps"]  # the recorded config is left as it was
    with pytest.raises(ValueError, match="device must be one of"):
        on_device(config, "tpu")


def test_on_device_keeps_the_recorded_paragraph_vectors():
    config = served_like()
    recorded = dense_stores(config)
    # On the CPU, the dense part would name a store of CPU vectors, which do not exist;
    # stores_on_device leads it back to the recorded store.
    on_cpu = dense_stores(on_device(config, "cpu"))
    assert on_cpu != recorded
    assert stores_on_device(config, "cpu") == {on_cpu[0]: recorded[0]}
    assert stores_on_device(config, "mps") == {recorded[0]: recorded[0]}


def test_models_lists_each_model_once_with_its_revision():
    config = served_like()
    assert models(config) == [
        {"method": "rerank", "model": "fake/reranker", "revision": "def456"},
        {"method": "dense", "model": "fake/model", "revision": "abc123"},
    ]
    twice = config | {
        "first_stage": config["first_stage"] | {"components": [DENSE, DENSE]}
    }
    assert len(models(twice)) == 2
    assert models({"method": "bm25", "k1": 1.5, "b": 0.75}) == []

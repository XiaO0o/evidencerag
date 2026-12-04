"""Tests for reciprocal rank fusion, with stand-in retrievers that return fixed orders."""

import json
from pathlib import Path

import pytest

from evidencerag import retrieval
from evidencerag.retrieval import (
    RETRIEVERS,
    Method,
    configs_within,
    make_retriever,
    reciprocal_rank_fusion,
)

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"


def unit(paragraph_id):
    return {
        "paragraph_id": paragraph_id,
        "paper_id": "p",
        "section_index": 0,
        "paragraph_index": 0,
        "section_name": "S",
        "text": paragraph_id,
    }


UNITS = [unit(f"p:s00:p00{i}") for i in range(5)]
U = [u["paragraph_id"] for u in UNITS]


def search_fixed(units, question, top_k=5, *, order):
    """Return the given IDs that are in the paper, in that order."""
    index = {u["paragraph_id"]: i for i, u in enumerate(units)}
    chosen = [index[p] for p in order if p in index][:top_k]
    return retrieval._results(units, chosen, [0.0] * len(units))


@pytest.fixture
def prepared(monkeypatch):
    """Register the stand-in method; count how often a component is prepared."""
    calls = []
    monkeypatch.setitem(
        RETRIEVERS,
        "fixed",
        Method(search_fixed, frozenset({"order"}), prepare=calls.append),
    )
    return calls


def fusion(*orders, k=60):
    return {
        "method": "fusion",
        "components": [{"method": "fixed", "order": list(o)} for o in orders],
        "k": k,
    }


def ids(results):
    return [r["paragraph_id"] for r in results]


def test_reciprocal_rank_fusion_by_hand():
    scores = reciprocal_rank_fusion([["a", "b", "c"], ["b", "x", "a"]], k=60)
    assert scores == pytest.approx(
        {"a": 1 / 61 + 1 / 63, "b": 1 / 62 + 1 / 61, "c": 1 / 63, "x": 1 / 62}
    )


def test_two_good_ranks_beat_one_first_place():
    # The example in the notes: A is 1st and 9th, B is 3rd and 2nd.
    first = ["A", "f1", "B"] + [f"f{i}" for i in range(2, 8)]
    second = ["s1", "B"] + [f"s{i}" for i in range(2, 8)] + ["A"]
    assert first.index("A") == 0 and second.index("A") == 8
    scores = reciprocal_rank_fusion([first, second], k=60)
    assert scores["A"] == pytest.approx(1 / 61 + 1 / 69)
    assert scores["B"] == pytest.approx(1 / 63 + 1 / 62)
    assert scores["B"] > scores["A"]


def test_fusion_orders_by_summed_reciprocal_ranks(prepared):
    retriever = make_retriever(fusion([U[0], U[1], U[2]], [U[2], U[1], U[3]]))
    results = retriever(UNITS, "q", top_k=10)
    # p002: 1/63 + 1/61, p001: 2/62, p000: 1/61, p003: 1/63; p004 is in neither.
    assert ids(results) == [U[2], U[1], U[0], U[3]]
    assert results[0]["score"] == pytest.approx(1 / 63 + 1 / 61)
    assert ids(retriever(UNITS, "q", top_k=2)) == [U[2], U[1]]


def test_fusion_ties_keep_the_order_of_the_paper(prepared):
    retriever = make_retriever(fusion([U[3], U[1]], [U[1], U[3]]))
    assert ids(retriever(UNITS, "q", top_k=5)) == [U[1], U[3]]


def test_fusion_builds_each_component_once(prepared):
    retriever = make_retriever(fusion([U[0]], [U[1]]))
    assert len(prepared) == 2
    retriever(UNITS, "q")
    retriever(UNITS, "another q")
    assert len(prepared) == 2  # not rebuilt for each question


@pytest.mark.parametrize(
    "config, message",
    [
        (fusion([U[0]]), "at least two"),
        (fusion([U[0]], [U[1]], k=0), "positive number"),
        (fusion([U[0]], [U[1]], k=True), "positive number"),
        (
            {"method": "fusion", "components": [{"method": "bm52"}] * 2, "k": 60},
            "unknown retriever method",
        ),
        ({"method": "fusion", "components": []}, "needs the parameters"),
    ],
)
def test_fusion_rejects_bad_configs(config, message, prepared):
    with pytest.raises(ValueError, match=message):
        make_retriever(config)


def test_configs_within_lists_every_component():
    config = fusion(["a"], ["b"])
    assert [c["method"] for c in configs_within(config)] == ["fusion", "fixed", "fixed"]
    assert configs_within({"method": "bm25"}) == [{"method": "bm25"}]


def test_recorded_fusion_uses_the_recorded_component_configs():
    config = json.loads(
        (EXPERIMENTS / "2026-11-21_fusion-rrf" / "config.json").read_text()
    )
    for component, source in zip(
        config["retriever"]["components"],
        ("2026-11-17_bm25-combined", "2026-11-17_dense-qwen3"),
        strict=True,
    ):
        recorded = json.loads((EXPERIMENTS / source / "config.json").read_text())
        assert component == recorded["retriever"]

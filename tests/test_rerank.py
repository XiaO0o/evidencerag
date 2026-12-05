"""Tests for reranking, with a stand-in first stage and a stand-in reranker."""

import json
from pathlib import Path

import pytest

from evidencerag import reranking, retrieval
from evidencerag.retrieval import RETRIEVERS, Method, configs_within, make_retriever

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"


def unit(i):
    return {
        "paragraph_id": f"p:s00:p00{i}",
        "paper_id": "p",
        "section_index": 0,
        "paragraph_index": i,
        "section_name": "S",
        "text": f"text {i}",
    }


UNITS = [unit(i) for i in range(6)]
U = [u["paragraph_id"] for u in UNITS]


def search_fixed(units, question, top_k=5, *, order):
    index = {u["paragraph_id"]: i for i, u in enumerate(units)}
    chosen = [index[p] for p in order if p in index][:top_k]
    return retrieval._results(units, chosen, [1.0] * len(units))


class FakeScorer:
    """Scores each text by a fixed table; records what it was asked."""

    def __init__(self, table):
        self.table = table
        self.calls = []

    def score(self, question, texts):
        self.calls.append((question, list(texts)))
        return [self.table.get(t, 0.0) for t in texts]


@pytest.fixture
def setup(monkeypatch):
    """Register the stand-in first stage and serve a stand-in reranker."""
    monkeypatch.setitem(RETRIEVERS, "fixed", Method(search_fixed, frozenset({"order"})))
    scorer = FakeScorer({})
    loads = []

    def load(settings):
        loads.append(settings)
        return scorer

    monkeypatch.setattr(reranking, "load_scorer", load)
    monkeypatch.setattr(reranking, "_SCORERS", {})
    return scorer, loads


def config(order, depth=3, **extra):
    return {
        "method": "rerank",
        "first_stage": {"method": "fixed", "order": list(order)},
        "depth": depth,
        "model": "fake/reranker",
        "revision": "abc123",
        "instruction": "Find the answer",
        "max_length": 64,
    } | extra


def ids(results):
    return [r["paragraph_id"] for r in results]


def test_only_the_first_results_are_reordered(setup):
    scorer, _ = setup
    scorer.table = {"text 2": 5.0, "text 0": 1.0, "text 1": 3.0, "text 3": 9.0}
    retriever = make_retriever(config([U[0], U[1], U[2], U[3], U[4]], depth=3))
    results = retriever(UNITS, "q", top_k=10)
    # The first three are reordered by score; p003 scores highest but is below depth.
    assert ids(results) == [U[2], U[1], U[0], U[3], U[4]]
    assert [r["score"] for r in results] == [5.0, 3.0, 1.0, None, None]
    assert [r["rank"] for r in results] == [1, 2, 3, 4, 5]
    assert scorer.calls == [("q", ["text 0", "text 1", "text 2"])]


def test_top_k_cuts_after_reranking(setup):
    scorer, _ = setup
    scorer.table = {"text 2": 5.0}
    retriever = make_retriever(config([U[0], U[1], U[2]], depth=3))
    assert ids(retriever(UNITS, "q", top_k=1)) == [U[2]]


def test_ties_keep_the_first_stage_order(setup):
    retriever = make_retriever(config([U[3], U[1], U[4]], depth=3))
    assert ids(retriever(UNITS, "q", top_k=3)) == [U[3], U[1], U[4]]


def test_fewer_candidates_than_depth(setup):
    scorer, _ = setup
    scorer.table = {"text 4": 2.0}
    retriever = make_retriever(config([U[1], U[4]], depth=20))
    assert ids(retriever(UNITS, "q")) == [U[4], U[1]]


def test_reranker_is_loaded_once_with_its_settings(setup):
    _, loads = setup
    retriever = make_retriever(config([U[0], U[1]], device="mps"))
    retriever(UNITS, "q")
    retriever(UNITS, "another q")
    assert len(loads) == 1
    assert loads[0] == reranking.Settings(
        "fake/reranker", "abc123", "Find the answer", 64, "mps", "float32"
    )


@pytest.mark.parametrize(
    "change, message",
    [
        ({"depth": 0}, "positive whole number"),
        ({"depth": 2.5}, "positive whole number"),
        ({"max_length": True}, "positive whole number"),
        ({"device": "gpu"}, "must be one of"),
        ({"revison": "x"}, "needs the parameters"),
        ({"first_stage": {"method": "bm52"}}, "unknown retriever method"),
    ],
)
def test_rerank_rejects_bad_configs(change, message, setup):
    with pytest.raises(ValueError, match=message):
        make_retriever(config([U[0]]) | change)


def test_configs_within_follows_the_first_stage():
    nested = config([U[0]]) | {
        "first_stage": {
            "method": "fusion",
            "components": [{"method": "a"}, {"method": "b"}],
            "k": 60,
        }
    }
    assert [c["method"] for c in configs_within(nested)] == [
        "rerank",
        "fusion",
        "a",
        "b",
    ]


def test_recorded_rerank_uses_the_recorded_fusion_config():
    config_path = EXPERIMENTS / "2026-12-05_rerank-qwen3" / "config.json"
    recorded = json.loads(config_path.read_text())["retriever"]["first_stage"]
    fusion = json.loads(
        (EXPERIMENTS / "2026-11-21_fusion-rrf" / "config.json").read_text()
    )
    assert recorded == fusion["retriever"]

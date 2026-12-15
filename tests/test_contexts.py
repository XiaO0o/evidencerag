"""Tests for contexts: built for every question, checked against recorded rankings, and
loaded only when they match their manifest."""

import json

import pytest

from evidencerag import contexts as ctx
from evidencerag.qasper_source import sha256_of

UNITS = [
    {"paragraph_id": f"p1:s00:p00{i}", "paper_id": "p1", "text": f"paragraph {i}"}
    for i in range(4)
]
ANNOTATIONS = [
    {"question_id": "q1", "paper_id": "p1", "question": "first?", "answers": []},
    # An unanswerable question gets a context too.
    {
        "question_id": "q2",
        "paper_id": "p1",
        "question": "second?",
        "answers": [{"unanswerable": True}],
    },
]


def reversed_order(units, question, top_k):
    """A retriever that ranks the paper backwards; it sees only units and question text."""
    assert isinstance(question, str)
    return [{"paragraph_id": u["paragraph_id"]} for u in reversed(units)][:top_k]


def test_build_ranks_every_question_to_the_depth():
    built = ctx.build(ANNOTATIONS, {"p1": UNITS}, reversed_order, depth=3)
    assert [c["question_id"] for c in built] == ["q1", "q2"]
    assert built[0]["retrieved"] == ["p1:s00:p003", "p1:s00:p002", "p1:s00:p001"]
    assert all(c["retrieval_seconds"] >= 0 for c in built)


def test_differences_from_record_compares_the_recorded_ranks():
    built = [{"question_id": "q1", "retrieved": ["a", "b", "c"]}]
    assert (
        ctx.differences_from_record(
            built, [{"question_id": "q1", "retrieved": ["a", "b"]}]
        )
        == []
    )
    assert ctx.differences_from_record(
        built, [{"question_id": "q1", "retrieved": ["b", "a"]}]
    ) == ["q1: the first 2 ranks differ"]
    assert ctx.differences_from_record(
        built, [{"question_id": "q9", "retrieved": ["a"]}]
    ) == ["q9: no context"]


def write_contexts(tmp_path, monkeypatch, **manifest_changes):
    monkeypatch.setattr(ctx, "CONTEXTS_DIR", tmp_path)
    path, manifest_path = ctx.paths("retrieval-run", "train")
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps({"question_id": "q1", "paper_id": "p1", "retrieved": ["a", "b"]})
        + "\n",
        encoding="utf-8",
    )
    manifest = {
        "split": "train",
        "depth": 2,
        "contexts_sha256": sha256_of(path),
        "check": {"recorded_questions": 1, "compared_ranks": 2, "differences": 0},
    } | manifest_changes
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_load_returns_the_rankings_and_the_manifest(tmp_path, monkeypatch):
    write_contexts(tmp_path, monkeypatch)
    ranked, manifest = ctx.load("retrieval-run", "train")
    assert ranked == {"q1": ["a", "b"]}
    assert manifest["depth"] == 2


@pytest.mark.parametrize(
    "changes",
    [
        {"split": "dev"},
        {"contexts_sha256": "0" * 64},
        {"check": {"recorded_questions": 1, "compared_ranks": 2, "differences": 3}},
    ],
)
def test_load_refuses_contexts_that_do_not_match(tmp_path, monkeypatch, changes):
    write_contexts(tmp_path, monkeypatch, **changes)
    with pytest.raises(ValueError):
        ctx.load("retrieval-run", "train")


def test_load_needs_built_contexts(tmp_path, monkeypatch):
    monkeypatch.setattr(ctx, "CONTEXTS_DIR", tmp_path)
    with pytest.raises(FileNotFoundError):
        ctx.load("retrieval-run", "train")


def test_first_difference_is_the_first_rank_that_differs():
    stored = ["a", "b", "c"]
    assert ctx.first_difference(["a", "b", "c"], stored) is None
    assert ctx.first_difference(["a", "c", "b"], stored) == 2  # another order
    assert ctx.first_difference(["x", "b", "c"], stored) == 1  # another paragraph
    assert ctx.first_difference(["a", "b"], stored) == 3  # one fewer
    assert ctx.first_difference([], []) is None

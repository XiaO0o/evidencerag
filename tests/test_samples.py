"""Tests for paper samples: drawn the same way every time, checked when loaded."""

import json
import re
from pathlib import Path

import pytest

from evidencerag import samples

IDS = [f"p{i:02d}" for i in range(10)]
COMMITTED = Path(__file__).resolve().parents[1] / "experiments" / "samples"


def test_draw_depends_only_on_the_papers_and_the_seed():
    drawn = samples.draw(IDS, 4, seed=0)
    # Order and repeats in the input do not matter: each paper is drawn once.
    assert samples.draw([*reversed(IDS), *IDS], 4, seed=0) == drawn
    assert drawn == sorted(set(drawn))
    assert len(drawn) == 4
    assert set(drawn) <= set(IDS)
    assert samples.draw(IDS, 10, seed=0) == IDS


@pytest.mark.parametrize("papers", [0, -1, 11])
def test_draw_refuses_sizes_it_cannot_draw(papers):
    with pytest.raises(ValueError):
        samples.draw(IDS, papers, seed=0)


def write(directory, **changes):
    sample = {
        "description": "Two papers.",
        "split": "train",
        "papers": 2,
        "seed": 0,
        "method": samples.METHOD,
        "questions": {"total": 3},
        "paper_ids": ["p01", "p02"],
    } | changes
    (directory / "two.json").write_text(json.dumps(sample), encoding="utf-8")
    return sample


def test_load_returns_a_checked_sample(tmp_path):
    sample = write(tmp_path)
    assert samples.load("two", tmp_path) == sample


@pytest.mark.parametrize(
    "changes",
    [
        {"paper_ids": ["p02", "p01"]},
        {"paper_ids": ["p01", "p01"]},
        {"paper_ids": ["p01"]},
        {"extra": True},
    ],
)
def test_load_refuses_a_sample_that_is_not_consistent(tmp_path, changes):
    write(tmp_path, **changes)
    with pytest.raises(ValueError):
        samples.load("two", tmp_path)


def test_load_needs_a_drawn_sample(tmp_path):
    with pytest.raises(FileNotFoundError):
        samples.load("two", tmp_path)


ANNOTATIONS = [
    {"question_id": "q1", "paper_id": "p02"},
    {"question_id": "q2", "paper_id": "p01"},
    {"question_id": "q3", "paper_id": "p03"},
    {"question_id": "q4", "paper_id": "p02"},
]


def test_select_keeps_every_question_of_the_papers_in_order():
    selected = samples.select(ANNOTATIONS, {"paper_ids": ["p01", "p02"]})
    assert [q["question_id"] for q in selected] == ["q1", "q2", "q4"]


def test_select_refuses_papers_without_questions():
    with pytest.raises(ValueError):
        samples.select(ANNOTATIONS, {"paper_ids": ["p01", "p09"]})


def test_the_committed_development_sample():
    sample = samples.load("train-100-papers", COMMITTED)
    assert (sample["split"], sample["papers"], sample["seed"]) == ("train", 100, 0)
    assert sample["method"] == samples.METHOD
    assert all(re.fullmatch(r"\d{4}\.\d{5}", i) for i in sample["paper_ids"])
    questions = sample["questions"]
    groups = ("answerable", "unanswerable", "disputed")
    assert questions["total"] == sum(questions[group] for group in groups)

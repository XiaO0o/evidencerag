"""Tests for confirming train results on dev: the outcome rule and the check that a dev
experiment repeats its train experiment unchanged."""

import json
from pathlib import Path

import pytest

from evidencerag import answer_runs as runs
from evidencerag import evaluation as ev

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"


def difference(low, high):
    return {"hit@5": {"difference": (low + high) / 2, "ci95": [low, high]}}


@pytest.mark.parametrize(
    ("low", "high", "outcome"),
    [
        (0.01, 0.05, "confirmed"),
        (0.0, 0.05, "not resolved"),  # the interval touches zero
        (-0.01, 0.03, "not resolved"),
        (-0.03, 0.0, "not resolved"),
        (-0.05, -0.01, "reversed"),
    ],
)
def test_step_outcome(low, high, outcome):
    assert ev.step_outcome(difference(low, high)) == outcome
    assert ev.interval_outcome([low, high]) == outcome


def train_config(compare_with=None):
    config = {
        "split": "train",
        "retriever": {"method": "bm25", "k1": 1.5, "b": 0.75},
        "ks": [1, 3, 5, 10],
        "bootstrap": {"samples": 1000, "seed": 0},
    }
    if compare_with:
        config["compare_with"] = compare_with
    return config


def dev_config(confirmed, **changes):
    """A dev config confirming the train experiment "t", with `changes` applied."""
    same = {k: v for k, v in confirmed.items() if k != "compare_with"}
    return same | {"split": "dev", "confirms": "t"} | changes


def test_an_unchanged_dev_config_has_no_problems():
    confirmed = train_config()
    assert ev.confirmation_problems(dev_config(confirmed), confirmed) == []


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("retriever", {"method": "bm25", "k1": 1.2, "b": 0.75}),
        ("ks", [1, 5]),
        ("bootstrap", {"samples": 1000, "seed": 1}),
    ],
)
def test_any_changed_setting_is_found(key, value):
    confirmed = train_config()
    config = dev_config(confirmed, **{key: value})
    assert ev.confirmation_problems(config, confirmed) == [f"{key} differs from t"]


def test_a_confirmation_runs_on_dev_and_confirms_a_train_experiment():
    confirmed = train_config()
    on_train = dev_config(confirmed, split="train")
    assert ev.confirmation_problems(on_train, confirmed) == [
        "split is train; a confirmation runs on dev"
    ]
    of_dev = confirmed | {"split": "dev"}
    assert ev.confirmation_problems(dev_config(confirmed), of_dev) == [
        "t is on dev; confirm a train experiment"
    ]


def test_the_paired_comparison_mirrors_the_train_one():
    confirmed = train_config(compare_with="train-before")
    config = dev_config(confirmed, compare_with="dev-before")
    must_mirror = [
        (
            "t is compared with train-before, so this run must be compared with the dev "
            "experiment that confirms train-before"
        )
    ]
    mirror = {"confirms": "train-before"}
    assert ev.confirmation_problems(config, confirmed, mirror) == []
    other = {"confirms": "train-other"}
    assert ev.confirmation_problems(config, confirmed, other) == must_mirror
    not_compared = dev_config(confirmed)
    assert ev.confirmation_problems(not_compared, confirmed) == must_mirror


def test_no_comparison_on_dev_where_there_was_none_on_train():
    confirmed = train_config()
    config = dev_config(confirmed, compare_with="dev-before")
    assert ev.confirmation_problems(config, confirmed, {"confirms": "x"}) == [
        "t is compared with nothing, so this run must not be"
    ]


def recorded(experiment_id):
    path = EXPERIMENTS / experiment_id / "config.json"
    return json.loads(path.read_text(encoding="utf-8"))


def dev_experiments(kind: str) -> list[str]:
    """The committed dev experiments whose config has `kind`: retriever or answerer."""
    return [
        path.parent.name
        for path in sorted(EXPERIMENTS.glob("*/config.json"))
        if recorded(path.parent.name)["split"] == "dev"
        and kind in recorded(path.parent.name)
    ]


def test_recorded_dev_answer_experiments_repeat_their_train_experiments():
    for experiment_id in dev_experiments("answerer"):
        problems = runs.confirmation_problems(recorded(experiment_id), EXPERIMENTS)
        assert problems == [], experiment_id


def test_recorded_dev_answer_comparisons_state_the_outcome_of_their_intervals():
    for experiment_id in dev_experiments("answerer"):
        path = EXPERIMENTS / experiment_id / "results.json"
        if "compare_with" not in recorded(experiment_id) or not path.exists():
            continue
        comparison = json.loads(path.read_text(encoding="utf-8"))["comparison"]
        assert comparison["outcome_on_dev"] == {
            name: ev.interval_outcome(metric["ci95"])
            for name, metric in comparison["metrics"].items()
        }, experiment_id


def test_recorded_dev_experiments_repeat_their_train_experiments():
    dev = dev_experiments("retriever")
    assert dev, "the dev confirmation has no experiments"
    for experiment_id in dev:
        config = recorded(experiment_id)
        assert "confirms" in config, experiment_id
        baseline = (
            recorded(config["compare_with"]) if "compare_with" in config else None
        )
        problems = ev.confirmation_problems(
            config, recorded(config["confirms"]), baseline
        )
        assert problems == [], experiment_id

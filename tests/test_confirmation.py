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


def final_config(repeated, **changes):
    """A test config repeating the dev experiment "d", whose config is `repeated`."""
    same = {k: v for k, v in repeated.items() if k not in ("compare_with", "confirms")}
    return same | {"split": "test", "confirms": "d"} | changes


def test_an_unchanged_final_run_has_no_problems():
    repeated = dev_config(train_config())
    assert ev.final_run_problems(final_config(repeated), repeated) == []


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("retriever", {"method": "bm25", "k1": 1.2, "b": 0.75}),
        ("ks", [1, 5]),
        ("bootstrap", {"samples": 1000, "seed": 1}),
    ],
)
def test_a_final_run_that_differs_is_refused(key, value):
    repeated = dev_config(train_config())
    config = final_config(repeated, **{key: value})
    assert ev.final_run_problems(config, repeated) == [f"{key} differs from d"]


def test_a_final_run_repeats_a_recorded_dev_confirmation():
    repeated = dev_config(train_config())
    config = final_config(repeated)
    unconfirmed = {k: v for k, v in repeated.items() if k != "confirms"}
    not_dev = ["d is not a dev confirmation of a train experiment"]
    assert ev.final_run_problems(config, None) == [
        "d is not a recorded experiment; repeat only a recorded dev run"
    ]
    assert ev.final_run_problems(config, train_config()) == not_dev
    assert ev.final_run_problems(config, unconfirmed) == not_dev
    del config["confirms"]
    assert ev.final_run_problems(config, repeated) == [
        "a test experiment names in `confirms` the dev experiment it repeats"
    ]
    assert ev.final_run_problems(final_config(repeated, split="dev"), repeated) == [
        "split is dev; a final run is on test"
    ]


def test_a_final_run_is_compared_with_nothing_or_the_test_run_of_the_baseline():
    repeated = dev_config(train_config(compare_with="tb"), compare_with="db")
    on_test = {"split": "test", "confirms": "db"}
    assert ev.final_run_problems(final_config(repeated), repeated) == []
    config = final_config(repeated, compare_with="b")
    assert ev.final_run_problems(config, repeated, on_test) == []
    assert ev.final_run_problems(config, repeated, on_test | {"split": "dev"}) == [
        (
            "d is compared with db, so this run may only be compared with the test "
            "experiment that repeats db"
        )
    ]
    plain = dev_config(train_config())
    assert ev.final_run_problems(
        final_config(plain, compare_with="b"), plain, on_test
    ) == ["d is compared with nothing, so this run must not be"]


def test_test_is_used_once(tmp_path):
    runs_on_test = {
        "this": ({"split": "test", "confirms": "d"}, True),
        "other": ({"split": "test", "confirms": "d"}, True),
        "not-run": ({"split": "test", "confirms": "d"}, False),
        "elsewhere": ({"split": "test", "confirms": "e"}, True),
        "on-dev": ({"split": "dev", "confirms": "d"}, True),
    }
    for name, (config, done) in runs_on_test.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.json").write_text(json.dumps(config))
        if done:
            (tmp_path / name / "results.json").write_text("{}")
    assert ev.other_final_runs(tmp_path, "d", besides="this") == ["other"]
    assert ev.other_final_runs(tmp_path, "d", besides="new") == ["other", "this"]
    repeated = dev_config(train_config())
    assert ev.final_run_problems(final_config(repeated), repeated, None, ["other"]) == [
        "d was already run on test, in other: test is used once"
    ]


def final_experiments(kind: str) -> list[str]:
    """The committed test experiments whose config has `kind`: retriever or answerer."""
    return [
        path.parent.name
        for path in sorted(EXPERIMENTS.glob("*/config.json"))
        if recorded(path.parent.name)["split"] == "test"
        and kind in recorded(path.parent.name)
    ]


def test_committed_test_experiments_are_each_the_one_final_run():
    for experiment_id in final_experiments("retriever"):
        config = recorded(experiment_id)
        baseline = (
            recorded(config["compare_with"]) if "compare_with" in config else None
        )
        others = ev.other_final_runs(EXPERIMENTS, config["confirms"], experiment_id)
        problems = ev.final_run_problems(
            config, recorded(config["confirms"]), baseline, others
        )
        assert problems == [], experiment_id
    for experiment_id in final_experiments("answerer"):
        problems = runs.final_run_problems(
            recorded(experiment_id), EXPERIMENTS, experiment_id
        )
        assert problems == [], experiment_id

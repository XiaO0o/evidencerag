"""Tests for an answer experiment's config and inputs: its questions, and the paragraphs
each one is given."""

import json

import pytest

from evidencerag import answer_runs as runs
from evidencerag import contexts as ctx
from evidencerag.qasper_source import sha256_of

CONFIG = {
    "description": "Answers on the first two ranked paragraphs.",
    "split": "train",
    "contexts": {"retrieval": "retrieval-run", "k": 2},
    "answerer": {"method": "refuse"},
    "bootstrap": {"samples": 1000, "seed": 0},
}


def test_a_complete_config_has_no_problems():
    assert runs.config_problems(CONFIG) == []
    optional = {
        "prediction": "Declining scores the floor.",
        "compare_with": "2026-12-05_refuse",
        "sample": "train-100-papers",
        "budget_usd": 20,
    }
    assert runs.config_problems(CONFIG | optional) == []
    first = {"retrieval": "retrieval-run", "k": 2, "annotated_first": True}
    assert runs.config_problems(CONFIG | {"contexts": first, "budget_usd": 2.5}) == []
    on_dev = {"split": "dev", "confirms": "train-run"}
    assert runs.config_problems(CONFIG | on_dev | {"compare_with": "dev-floor"}) == []


@pytest.mark.parametrize(
    "changes",
    [
        {"split": "dev"},  # without confirms
        {"split": "dev", "confirms": 3},
        {"split": "dev", "confirms": "train-run", "sample": "train-100-papers"},
        {"split": "test"},
        {"split": "test", "confirms": "train-run"},
        {"confirms": "train-run"},  # on train
        {"contexts": {"retrieval": "retrieval-run"}},
        {"contexts": {"retrieval": "retrieval-run", "k": 0}},
        {"contexts": {"retrieval": "retrieval-run", "k": True}},
        {"contexts": {"annotated_evidence": True}},
        {"contexts": {"retrieval": "retrieval-run", "k": 2, "annotated_first": False}},
        {"contexts": {"retrieval": "retrieval-run", "k": 2, "annotated_first": 1}},
        {"contexts": {"annotated_first": True, "k": 2}},
        {"bootstrap": {"samples": 1000}},
        {"budget_usd": 0},
        {"budget_usd": True},
        {"budget_usd": "20"},
        {"sample": 100},
        {"seed": 0},
    ],
)
def test_config_problems(changes):
    assert runs.config_problems(CONFIG | changes)


def test_a_config_needs_every_key():
    assert runs.config_problems({k: v for k, v in CONFIG.items() if k != "bootstrap"})


def unit(paragraph_id):
    return {
        "paragraph_id": paragraph_id,
        "paper_id": paragraph_id.split(":")[0],
        "section_index": None,
        "paragraph_index": None,
        "section_name": None,
        "text": f"Text of {paragraph_id}.",
    }


CORPUS = {
    "p1": [
        unit("p1:abs"),
        unit("p1:s00:p000"),
        unit("p1:s00:p001"),
        unit("p1:s01:p000"),
    ],
    "p2": [unit("p2:abs"), unit("p2:s00:p000")],
}


def question(question_id, paper_id, *evidence):
    """A question with one answer per annotator, each giving the paragraphs listed."""
    return {
        "question_id": question_id,
        "paper_id": paper_id,
        "question": f"Question {question_id}?",
        "answers": [
            {"unanswerable": not ids, "evidence_paragraph_ids": ids} for ids in evidence
        ],
    }


ANNOTATIONS = [
    question("q1", "p1", ["p1:s01:p000", "p1:s00:p000"], ["p1:s00:p000"], []),
    question("q2", "p2", []),
    question("q3", "p2", ["p2:s00:p000"]),
]


POSITION = {
    unit["paragraph_id"]: i for units in CORPUS.values() for i, unit in enumerate(units)
}


def test_annotated_first_moves_every_annotators_evidence_to_the_top():
    q1, q2, _ = ANNOTATIONS
    # q1's evidence, from two annotators, keeps its order in the ranking.
    ranked = ["p1:s01:p000", "p1:s00:p001", "p1:s00:p000"]
    assert runs.annotated_first(ranked, q1, POSITION) == [
        "p1:s01:p000",
        "p1:s00:p000",
        "p1:s00:p001",
    ]
    # Evidence the stored ranking does not hold follows in paper order.
    assert runs.annotated_first(["p1:s00:p001"], q1, POSITION) == [
        "p1:s00:p000",
        "p1:s01:p000",
        "p1:s00:p001",
    ]
    # Without text evidence, or with the evidence already first, nothing moves.
    assert runs.annotated_first(["p2:s00:p000"], q2, POSITION) == ["p2:s00:p000"]
    leading = ["p1:s00:p000", "p1:s01:p000", "p1:s00:p001"]
    assert runs.annotated_first(leading, q1, POSITION) == leading


def write_processed(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()
    corpus = [json.dumps(u) for units in CORPUS.values() for u in units]
    (processed / "corpus-train.jsonl").write_text(
        "\n".join(corpus) + "\n", encoding="utf-8"
    )
    (processed / "annotations-train.jsonl").write_text(
        "\n".join(json.dumps(q) for q in ANNOTATIONS) + "\n", encoding="utf-8"
    )
    return processed


def write_sample(directory, split="train"):
    directory.mkdir()
    sample = {
        "description": "Paper p2.",
        "split": split,
        "papers": 1,
        "seed": 0,
        "method": "by hand",
        "questions": {"total": 2},
        "paper_ids": ["p2"],
    }
    (directory / "p2-only.json").write_text(json.dumps(sample), encoding="utf-8")
    return directory


def write_contexts(tmp_path, monkeypatch):
    monkeypatch.setattr(ctx, "CONTEXTS_DIR", tmp_path / "contexts")
    path, manifest_path = ctx.paths("retrieval-run", "train")
    path.parent.mkdir(parents=True)
    ranked = {
        "q1": ["p1:s01:p000", "p1:s00:p001", "p1:s00:p000"],
        "q2": ["p2:s00:p000"],
        "q3": ["p2:s00:p000"],
    }
    path.write_text(
        "".join(
            json.dumps({"question_id": q, "retrieved": ids}) + "\n"
            for q, ids in ranked.items()
        ),
        encoding="utf-8",
    )
    manifest = {
        "split": "train",
        "depth": 3,
        "contexts_sha256": sha256_of(path),
        "check": {"differences": 0},
        "built_at": "2026-12-05T00:00:00+00:00",
        "git_commit": "0" * 40,
        "uncommitted_code_changes": False,
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return path, manifest


def test_load_inputs_with_the_first_k_ranked_paragraphs(tmp_path, monkeypatch):
    processed = write_processed(tmp_path)
    path, manifest = write_contexts(tmp_path, monkeypatch)
    inputs = runs.load_inputs(CONFIG, processed)

    assert inputs.questions == inputs.split_questions
    assert inputs.max_paragraphs == 2
    assert inputs.context(inputs.questions[0]) == [
        unit("p1:s01:p000"),
        unit("p1:s00:p001"),
    ]
    assert inputs.contexts_record == {
        "file": path.as_posix(),
        "sha256": manifest["contexts_sha256"],
        "built_at": manifest["built_at"],
        "git_commit": manifest["git_commit"],
        "uncommitted_code_changes": False,
    }


def test_load_inputs_with_the_annotated_evidence_first(tmp_path, monkeypatch):
    processed = write_processed(tmp_path)
    path, manifest = write_contexts(tmp_path, monkeypatch)
    first = {"retrieval": "retrieval-run", "k": 2, "annotated_first": True}
    inputs = runs.load_inputs(CONFIG | {"contexts": first}, processed)

    # q1's evidence, ranked first and third, takes the two places; q2 has none.
    assert inputs.contexts == {
        "q1": ["p1:s01:p000", "p1:s00:p000"],
        "q2": ["p2:s00:p000"],
        "q3": ["p2:s00:p000"],
    }
    assert inputs.max_paragraphs == 2
    assert inputs.contexts_record == {
        "file": path.as_posix(),
        "sha256": manifest["contexts_sha256"],
        "built_at": manifest["built_at"],
        "git_commit": manifest["git_commit"],
        "uncommitted_code_changes": False,
        "annotated_first": True,
    }


def test_load_inputs_on_a_sample(tmp_path, monkeypatch):
    processed = write_processed(tmp_path)
    write_contexts(tmp_path, monkeypatch)
    samples_dir = write_sample(tmp_path / "samples")
    inputs = runs.load_inputs(CONFIG | {"sample": "p2-only"}, processed, samples_dir)

    assert [q["question_id"] for q in inputs.questions] == ["q2", "q3"]
    assert [q["question_id"] for q in inputs.split_questions] == ["q1", "q2", "q3"]
    # The labels do not depend on the sample.
    assert inputs.max_paragraphs == 2
    _, q3 = inputs.questions
    assert inputs.abstract(q3) == unit("p2:abs")
    assert inputs.context(q3) == [unit("p2:s00:p000")]


def test_load_inputs_refuses_more_paragraphs_than_were_stored(tmp_path, monkeypatch):
    processed = write_processed(tmp_path)
    write_contexts(tmp_path, monkeypatch)
    config = CONFIG | {"contexts": {"retrieval": "retrieval-run", "k": 4}}
    with pytest.raises(ValueError):
        runs.load_inputs(config, processed)


def test_load_inputs_refuses_a_sample_of_another_split(tmp_path, monkeypatch):
    processed = write_processed(tmp_path)
    write_contexts(tmp_path, monkeypatch)
    samples_dir = write_sample(tmp_path / "samples", split="dev")
    with pytest.raises(ValueError):
        runs.load_inputs(CONFIG | {"sample": "p2-only"}, processed, samples_dir)


def test_load_inputs_needs_the_processed_split(tmp_path):
    with pytest.raises(FileNotFoundError):
        runs.load_inputs(CONFIG, tmp_path)


# A dev answer experiment only confirms a train one: the folders of the experiments it
# names, as read by confirmation_problems.
SETTING = {
    "description": "The setting chosen on train.",
    "split": "train",
    "contexts": {"retrieval": "rerank-train", "k": 10},
    "answerer": {"method": "claude", "model": "m", "effort": "medium", "prompt": "v1"},
    "bootstrap": {"samples": 1000, "seed": 0},
    "compare_with": "floor-train",
}
FLOOR = SETTING | {
    "description": "The first paragraph, on train.",
    "contexts": {"retrieval": "rerank-train", "k": 5},
    "answerer": {"method": "top_paragraph"},
}
FLOOR.pop("compare_with")


def write_experiment(folder, experiment_id, config, recorded=True):
    path = folder / experiment_id
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    if recorded:
        (path / "results.json").write_text("{}", encoding="utf-8")


@pytest.fixture
def experiments(tmp_path):
    write_experiment(tmp_path, "setting-train", SETTING)
    write_experiment(tmp_path, "floor-train", FLOOR)
    retrieval = {"retriever": {"method": "bm25"}, "ks": [5]}
    write_experiment(tmp_path, "rerank-train", {"split": "train"} | retrieval)
    on_dev = {"split": "dev", "confirms": "rerank-train"}
    write_experiment(tmp_path, "rerank-dev", on_dev | retrieval)
    floor_on_dev = FLOOR | {"split": "dev", "confirms": "floor-train"}
    floor_on_dev["contexts"] = {"retrieval": "rerank-dev", "k": 5}
    write_experiment(tmp_path, "floor-dev", floor_on_dev)
    return tmp_path


def confirmation(**changes):
    """The dev config that confirms setting-train, with `changes` applied."""
    return (
        SETTING
        | {
            "split": "dev",
            "confirms": "setting-train",
            "contexts": {"retrieval": "rerank-dev", "k": 10},
            "compare_with": "floor-dev",
            "budget_usd": 12,
        }
        | changes
    )


def test_an_unchanged_confirmation_has_no_problems(experiments):
    assert runs.config_problems(confirmation()) == []
    assert runs.confirmation_problems(confirmation(), experiments) == []
    floor = json.loads((experiments / "floor-dev" / "config.json").read_text())
    assert runs.confirmation_problems(floor, experiments) == []


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        (
            {"answerer": SETTING["answerer"] | {"effort": "high"}},
            "answerer differs from setting-train",
        ),
        (
            {"bootstrap": {"samples": 1000, "seed": 1}},
            "bootstrap differs from setting-train",
        ),
        (
            {"contexts": {"retrieval": "rerank-dev", "k": 5}},
            "contexts k differs from setting-train",
        ),
        (
            {"contexts": {"retrieval": "rerank-dev", "k": 10, "annotated_first": True}},
            "contexts annotated_first differs from setting-train",
        ),
        (
            {"contexts": {"retrieval": "rerank-train", "k": 10}},
            (
                "the contexts must come from the dev experiment that confirms "
                "rerank-train, and rerank-train does not"
            ),
        ),
        (
            {"compare_with": "floor-train"},
            (
                "setting-train is compared with floor-train, so this run must be "
                "compared with the dev experiment that confirms floor-train"
            ),
        ),
        (
            {"split": "train"},
            "split is train; a confirmation runs on dev",
        ),
    ],
)
def test_a_confirmation_that_differs_is_refused(experiments, changes, problem):
    assert runs.confirmation_problems(confirmation(**changes), experiments) == [problem]


def test_the_comparison_mirrors_the_train_one(experiments):
    config = confirmation()
    del config["compare_with"]
    mirror = (
        "setting-train is compared with floor-train, so this run must be compared "
        "with the dev experiment that confirms floor-train"
    )
    assert runs.confirmation_problems(config, experiments) == [mirror]
    floor = FLOOR | {"split": "dev", "confirms": "floor-train"}
    floor["contexts"] = {"retrieval": "rerank-dev", "k": 5}
    assert runs.confirmation_problems(
        floor | {"compare_with": "floor-dev"}, experiments
    ) == ["floor-train is compared with nothing, so this run must not be"]


def test_only_a_recorded_answer_run_on_all_of_train_is_confirmed(experiments):
    write_experiment(experiments, "not-recorded", SETTING, recorded=False)
    write_experiment(experiments, "on-dev", SETTING | {"split": "dev"})
    write_experiment(experiments, "on-a-sample", SETTING | {"sample": "s"})
    found = {
        name: runs.confirmation_problems(confirmation(confirms=name), experiments)
        for name in ("not-recorded", "missing", "rerank-train", "on-dev", "on-a-sample")
    }
    assert found == {
        "not-recorded": [
            "not-recorded is not a recorded experiment; confirm only a recorded run"
        ],
        "missing": [
            "missing is not a recorded experiment; confirm only a recorded run"
        ],
        "rerank-train": ["rerank-train is not an answer experiment"],
        "on-dev": ["on-dev is on dev; confirm a train experiment"],
        "on-a-sample": [
            "on-a-sample ran on a sample of train; confirm a run on all of it"
        ],
    }

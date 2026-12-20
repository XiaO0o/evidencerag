"""The questions of an answer experiment and the paragraphs each one is given.

Shared by scripts/evaluate_answers.py, which answers and scores, and by
scripts/generate_answers.py, which sends the requests of a Claude answerer. Both
therefore build exactly the same requests.

An experiment's context is the first k paragraphs ranked by a recorded retrieval
experiment, as stored by scripts/build_contexts.py. With `annotated_first`, every
paragraph an annotator gave as evidence is first moved to the top of that ranking: the
ranking a perfect ranker would give. Only which paragraphs are among the k, and where
the evidence stands, then differ from the retrieval experiment's own ranking.

An experiment may be limited to the papers of a committed sample (evidencerag.samples).

Settings are chosen on train. On dev, an answer experiment only confirms a recorded train
experiment, unchanged, named in `confirms` (`confirmation_problems`). Test is used once,
for the final run: a test answer experiment repeats, unchanged, a dev confirmation named
in `confirms`, and a second test run of the same dev experiment is refused
(`final_run_problems`, docs/data_notes.md).
"""

import json
from dataclasses import dataclass
from pathlib import Path

from evidencerag import contexts as ctx
from evidencerag import evaluation as ev
from evidencerag import samples
from evidencerag.qasper_process import abstract_id
from evidencerag.retrieval import load_corpus

CONFIG_KEYS = {"description", "split", "contexts", "answerer", "bootstrap"}
OPTIONAL_CONFIG_KEYS = {
    "prediction",
    "compare_with",
    "sample",
    "budget_usd",
    "confirms",
}
ALLOWED_SPLITS = ("train", "dev", "test")
CONTEXT_KEYS = {"retrieval", "k"}
OPTIONAL_CONTEXT_KEYS = {"annotated_first"}


def config_problems(config: dict) -> list[str]:
    """What is wrong with an answer experiment's config; empty if nothing is."""
    if not CONFIG_KEYS <= set(config) <= CONFIG_KEYS | OPTIONAL_CONFIG_KEYS:
        keys = (
            f"keys must be {sorted(CONFIG_KEYS)}, optionally with "
            f"{sorted(OPTIONAL_CONFIG_KEYS)}; got {sorted(config)}"
        )
        return [keys]
    problems = []
    split = config["split"]
    if split not in ALLOWED_SPLITS:
        problems.append(
            "answer experiments run on train, on dev only to confirm a train one, and "
            "on test only once, to repeat a dev confirmation (docs/data_notes.md)."
        )
    elif split == "dev":
        if not isinstance(config.get("confirms"), str):
            problems.append(
                "on dev, an answer experiment only confirms a recorded train answer "
                "experiment, unchanged (docs/data_notes.md): name it in confirms"
            )
        if "sample" in config:
            problems.append("a confirmation on dev answers every dev question")
    elif split == "test":
        if not isinstance(config.get("confirms"), str):
            problems.append(
                "on test, an answer experiment only repeats a recorded dev confirmation, "
                "unchanged (docs/data_notes.md): name it in confirms"
            )
        if "sample" in config:
            problems.append("the final run on test answers every test question")
    elif "confirms" in config:
        problems.append("confirms names the train experiment that a dev run repeats")
    contexts = config["contexts"]
    if (
        isinstance(contexts, dict)
        and CONTEXT_KEYS <= set(contexts) <= CONTEXT_KEYS | OPTIONAL_CONTEXT_KEYS
    ):
        k = contexts["k"]
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            problems.append(f"contexts k must be a positive whole number, got {k!r}")
        if contexts.get("annotated_first", True) is not True:
            problems.append(
                "contexts annotated_first must be true; leave it out otherwise"
            )
    else:
        problems.append(
            'contexts must be {"retrieval": <experiment>, "k": <number>}, '
            'optionally with "annotated_first": true'
        )
    if not isinstance(config["bootstrap"], dict) or set(config["bootstrap"]) != {
        "samples",
        "seed",
    }:
        problems.append("bootstrap must have exactly the keys ['samples', 'seed']")
    if "budget_usd" in config:
        budget = config["budget_usd"]
        if (
            isinstance(budget, bool)
            or not isinstance(budget, int | float)
            or budget <= 0
        ):
            problems.append(
                f"budget_usd must be a positive number of dollars, got {budget!r}"
            )
    if "sample" in config and not isinstance(config["sample"], str):
        problems.append("sample must be the name of a file in experiments/samples/")
    return problems


def _recorded_config(experiments_dir: Path, experiment_id: str) -> dict | None:
    path = experiments_dir / experiment_id / "config.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def confirmation_problems(config: dict, experiments_dir: Path) -> list[str]:
    """Why a dev answer config does not repeat, unchanged, the train one it confirms.

    `config` names in `confirms` a recorded answer experiment run on all of train, read
    with the other experiments it names from `experiments_dir`. The answerer, the
    contexts' k and `annotated_first`, and the bootstrap must be the same. The contexts
    must come from the dev retrieval experiment that confirms the train experiment's, and
    the paired comparison must mirror the train one: `compare_with` names the dev
    experiment that confirms the train baseline, or nothing if there was none. An empty
    list means nothing differs.
    """
    name = config["confirms"]
    confirmed = _recorded_config(experiments_dir, name)
    if confirmed is None or not (experiments_dir / name / "results.json").exists():
        return [f"{name} is not a recorded experiment; confirm only a recorded run"]
    if "answerer" not in confirmed:
        return [f"{name} is not an answer experiment"]
    problems = []
    if config["split"] != "dev":
        problems.append(f"split is {config['split']}; a confirmation runs on dev")
    if confirmed["split"] != "train":
        problems.append(
            f"{name} is on {confirmed['split']}; confirm a train experiment"
        )
    if "sample" in confirmed:
        problems.append(f"{name} ran on a sample of train; confirm a run on all of it")
    for key in ("answerer", "bootstrap"):
        if config[key] != confirmed[key]:
            problems.append(f"{key} differs from {name}")
    for key in ("k", "annotated_first"):
        if config["contexts"].get(key) != confirmed["contexts"].get(key):
            problems.append(f"contexts {key} differs from {name}")
    retrieval = config["contexts"]["retrieval"]
    expected = confirmed["contexts"]["retrieval"]
    on_dev = _recorded_config(experiments_dir, retrieval) or {}
    if on_dev.get("split") != "dev" or on_dev.get("confirms") != expected:
        problems.append(
            f"the contexts must come from the dev experiment that confirms {expected}, "
            f"and {retrieval} does not"
        )
    baseline = confirmed.get("compare_with")
    found = None
    if "compare_with" in config:
        named = _recorded_config(experiments_dir, config["compare_with"]) or {}
        found = named.get("confirms")
    if baseline is None and "compare_with" in config:
        problems.append(f"{name} is compared with nothing, so this run must not be")
    elif baseline is not None and found != baseline:
        problems.append(
            f"{name} is compared with {baseline}, so this run must be compared with "
            f"the dev experiment that confirms {baseline}"
        )
    return problems


def final_run_problems(
    config: dict, experiments_dir: Path, experiment_id: str
) -> list[str]:
    """Why a test answer config is not the one final run of a setting confirmed on dev.

    `config` names in `confirms` a recorded dev answer experiment, which must itself
    repeat a train run unchanged (`confirmation_problems`). The answerer, the contexts'
    k and `annotated_first`, and the bootstrap must be the same; the contexts must
    come from the test retrieval experiment that repeats the dev one's; and
    `compare_with` must name the test experiment that repeats the dev one's baseline,
    or nothing if it had none. Test is used once: no other recorded experiment,
    besides `experiment_id`, may repeat the same dev experiment on test. An empty list
    means the run may go ahead.
    """
    if config["split"] != "test":
        return [f"split is {config['split']}; a final run is on test"]
    name = config.get("confirms")
    if not isinstance(name, str):
        return ["a test experiment names in `confirms` the dev experiment it repeats"]
    repeated = _recorded_config(experiments_dir, name)
    if repeated is None or not (experiments_dir / name / "results.json").exists():
        return [f"{name} is not a recorded experiment; repeat only a recorded dev run"]
    if "answerer" not in repeated:
        return [f"{name} is not an answer experiment"]
    if repeated.get("split") != "dev" or "confirms" not in repeated:
        return [f"{name} is not a dev confirmation of a train experiment"]
    problems = [
        f"{name} does not repeat its train experiment: {problem}"
        for problem in confirmation_problems(repeated, experiments_dir)
    ]
    for key in ("answerer", "bootstrap"):
        if config[key] != repeated[key]:
            problems.append(f"{key} differs from {name}")
    for key in ("k", "annotated_first"):
        if config["contexts"].get(key) != repeated["contexts"].get(key):
            problems.append(f"contexts {key} differs from {name}")
    retrieval = config["contexts"]["retrieval"]
    expected = repeated["contexts"]["retrieval"]
    on_test = _recorded_config(experiments_dir, retrieval) or {}
    if on_test.get("split") != "test" or on_test.get("confirms") != expected:
        problems.append(
            f"the contexts must come from the test experiment that repeats {expected}, "
            f"and {retrieval} does not"
        )
    baseline = repeated.get("compare_with")
    found = None
    if "compare_with" in config:
        named = _recorded_config(experiments_dir, config["compare_with"]) or {}
        found = named.get("confirms") if named.get("split") == "test" else None
    if baseline is None and "compare_with" in config:
        problems.append(f"{name} is compared with nothing, so this run must not be")
    elif baseline is not None and found != baseline:
        problems.append(
            f"{name} is compared with {baseline}, so this run must be compared with "
            f"the test experiment that repeats {baseline}"
        )
    others = ev.other_final_runs(experiments_dir, name, experiment_id)
    if others:
        problems.append(
            f"{name} was already run on test, in {', '.join(others)}: test is used once"
        )
    return problems


def annotated_first(
    ranked: list[str], question: dict, position: dict[str, int]
) -> list[str]:
    """A ranking with every paragraph any annotator gave as evidence moved to the top.

    The evidence keeps its order in the ranking. Evidence the ranking does not hold, as
    it is stored only to some depth, follows in its order in the paper (`position`).
    The other paragraphs follow in their order. A question without text evidence keeps
    its ranking, and so does one whose evidence already leads it.
    """
    evidence = set().union(*ev.gold_sets(question))
    first = [i for i in ranked if i in evidence]
    unranked = sorted(evidence - set(ranked), key=position.__getitem__)
    return first + unranked + [i for i in ranked if i not in evidence]


@dataclass(frozen=True)
class RunInputs:
    """The questions of a run, and what each question's answerer is given."""

    questions: list[dict]
    split_questions: list[dict]
    units: dict[str, dict]
    contexts: dict[str, list[str]]
    max_paragraphs: int
    corpus_path: Path
    annotations_path: Path
    contexts_record: dict

    def abstract(self, question: dict) -> dict | None:
        return self.units.get(abstract_id(question["paper_id"]))

    def context(self, question: dict) -> list[dict]:
        return [self.units[i] for i in self.contexts[question["question_id"]]]


def load_inputs(
    config: dict, processed: Path, samples_dir: Path = samples.SAMPLES_DIR
) -> RunInputs:
    """Questions, paragraphs and contexts of an experiment whose config has no problems.

    `max_paragraphs` is k, the most paragraphs any question can be given. It fixes the
    labels of every request, so a request is the same in a sample run and in a full
    run, and with `annotated_first` a question whose k paragraphs do not change gets
    the same request as without it.
    """
    split = config["split"]
    corpus_path = processed / f"corpus-{split}.jsonl"
    annotations_path = processed / f"annotations-{split}.jsonl"
    for file in (corpus_path, annotations_path):
        if not file.exists():
            raise FileNotFoundError(
                f"{file} not found; run scripts/process_qasper.py first"
            )
    corpus = load_corpus(corpus_path)
    units = {unit["paragraph_id"]: unit for paper in corpus.values() for unit in paper}
    split_questions = ev.load_annotations(annotations_path)
    question_ids = [q["question_id"] for q in split_questions]

    spec = config["contexts"]
    ranked, manifest = ctx.load(spec["retrieval"], split)
    if spec["k"] > manifest["depth"]:
        raise ValueError(
            f"contexts k exceeds the {manifest['depth']} paragraphs stored"
        )
    if not set(question_ids) <= set(ranked):
        raise ValueError("the stored contexts do not hold every question of the split")
    if spec.get("annotated_first"):
        position = {
            unit["paragraph_id"]: i
            for paper in corpus.values()
            for i, unit in enumerate(paper)
        }
        ranked = {
            q["question_id"]: annotated_first(ranked[q["question_id"]], q, position)
            for q in split_questions
        }
    contexts = {i: ranked[i][: spec["k"]] for i in question_ids}
    contexts_path, _ = ctx.paths(spec["retrieval"], split)
    record = {
        "file": contexts_path.as_posix(),
        "sha256": manifest["contexts_sha256"],
        "built_at": manifest["built_at"],
        "git_commit": manifest["git_commit"],
        "uncommitted_code_changes": manifest["uncommitted_code_changes"],
    }
    if spec.get("annotated_first"):
        record["annotated_first"] = True

    questions = split_questions
    if "sample" in config:
        sample = samples.load(config["sample"], samples_dir)
        if sample["split"] != split:
            raise ValueError(
                f"sample {config['sample']} is of {sample['split']}, not {split}"
            )
        questions = samples.select(split_questions, sample)
    return RunInputs(
        questions=questions,
        split_questions=split_questions,
        units=units,
        contexts=contexts,
        max_paragraphs=spec["k"],
        corpus_path=corpus_path,
        annotations_path=annotations_path,
        contexts_record=record,
    )


def recorded_predictions(experiment: Path, config: dict) -> list[dict]:
    """The stored per-question predictions of a recorded run, checked against its record.

    Raises ValueError if the run is not recorded, or if its predictions do not give its
    recorded results again: a reading drawn from them would not be of that run.
    """
    from evidencerag import answer_scoring as scoring
    from evidencerag import claude_answers as claude

    experiment_id = experiment.resolve().name
    results_path = experiment / "results.json"
    predictions_path = Path("data/experiments") / experiment_id / "predictions.jsonl"
    for path in (results_path, predictions_path):
        if not path.exists():
            raise ValueError(f"{path} not found: read the answers of a recorded run")
    with predictions_path.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    recomputed = {"experiment": experiment_id, "split": config["split"]}
    bootstrap = config["bootstrap"]
    recomputed |= scoring.summarise(
        records, bootstrap["samples"], bootstrap["seed"], split=config["split"]
    )
    generated = [r["generation"] for r in records if "generation" in r]
    if generated:
        recomputed["generation"] = claude.summarise_generation(generated)
    recorded = json.loads(results_path.read_text(encoding="utf-8"))
    recorded.pop("comparison", None)
    found = ev.differences(recorded, recomputed)
    if found:
        raise ValueError(
            f"{predictions_path} does not give the recorded results:\n  "
            + "\n  ".join(found)
        )
    return records

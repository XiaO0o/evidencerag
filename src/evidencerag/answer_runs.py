"""The questions of an answer experiment and the paragraphs each one is given.

Shared by scripts/evaluate_answers.py, which answers and scores, and by
scripts/generate_answers.py, which sends the requests of a Claude answerer. Both
therefore build exactly the same requests.

An experiment's contexts are one of two kinds:
- the first k paragraphs ranked by a recorded retrieval experiment, as stored by
  scripts/build_contexts.py;
- the paragraphs annotators gave as evidence, in their order in the paper. This takes
  retrieval out and gives a ceiling for answering.

An experiment may be limited to the papers of a committed sample (evidencerag.samples).
"""

from dataclasses import dataclass
from pathlib import Path

from evidencerag import contexts as ctx
from evidencerag import evaluation as ev
from evidencerag import samples
from evidencerag.qasper_process import abstract_id
from evidencerag.retrieval import load_corpus

CONFIG_KEYS = {"description", "split", "contexts", "answerer", "bootstrap"}
OPTIONAL_CONFIG_KEYS = {"prediction", "compare_with", "sample", "budget_usd"}
ALLOWED_SPLITS = ("train",)
ANNOTATED = {"annotated_evidence": True}


def config_problems(config: dict) -> list[str]:
    """What is wrong with an answer experiment's config; empty if nothing is."""
    if not CONFIG_KEYS <= set(config) <= CONFIG_KEYS | OPTIONAL_CONFIG_KEYS:
        keys = (
            f"keys must be {sorted(CONFIG_KEYS)}, optionally with "
            f"{sorted(OPTIONAL_CONFIG_KEYS)}; got {sorted(config)}"
        )
        return [keys]
    problems = []
    if config["split"] not in ALLOWED_SPLITS:
        problems.append(
            "answer experiments run on train only for now. Dev confirms a fixed "
            "configuration later, once; the test split is reserved for the final "
            "evaluation (docs/data_notes.md)."
        )
    contexts = config["contexts"]
    if isinstance(contexts, dict) and set(contexts) == {"retrieval", "k"}:
        k = contexts["k"]
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            problems.append(f"contexts k must be a positive whole number, got {k!r}")
    elif contexts != ANNOTATED:
        problems.append(
            'contexts must be {"retrieval": <experiment>, "k": <number>} '
            'or {"annotated_evidence": true}'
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


def annotated_contexts(
    annotations: list[dict], corpus: dict[str, list[dict]]
) -> dict[str, list[str]]:
    """{question ID: every paragraph an annotator gave as evidence, in paper order}.

    Questions whose annotators gave no text evidence get no paragraphs.
    """
    contexts = {}
    for question in annotations:
        position = {
            unit["paragraph_id"]: i
            for i, unit in enumerate(corpus[question["paper_id"]])
        }
        given = set().union(*ev.gold_sets(question))
        contexts[question["question_id"]] = sorted(given, key=position.__getitem__)
    return contexts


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

    `max_paragraphs` is the most paragraphs any question of the split can be given:
    k for retrieval, the largest annotated evidence set otherwise. It does not depend
    on the sample, so a request is the same in a sample run and in a full run.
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
    if spec == ANNOTATED:
        contexts = annotated_contexts(split_questions, corpus)
        max_paragraphs = max([1, *(len(ids) for ids in contexts.values())])
        record = {"annotated_evidence": True, "max_paragraphs": max_paragraphs}
    else:
        ranked, manifest = ctx.load(spec["retrieval"], split)
        if spec["k"] > manifest["depth"]:
            raise ValueError(
                f"contexts k exceeds the {manifest['depth']} paragraphs stored"
            )
        if not set(question_ids) <= set(ranked):
            raise ValueError(
                "the stored contexts do not hold every question of the split"
            )
        contexts = {i: ranked[i][: spec["k"]] for i in question_ids}
        max_paragraphs = spec["k"]
        contexts_path, _ = ctx.paths(spec["retrieval"], split)
        record = {
            "file": contexts_path.as_posix(),
            "sha256": manifest["contexts_sha256"],
            "built_at": manifest["built_at"],
            "git_commit": manifest["git_commit"],
            "uncommitted_code_changes": manifest["uncommitted_code_changes"],
        }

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
        max_paragraphs=max_paragraphs,
        corpus_path=corpus_path,
        annotations_path=annotations_path,
        contexts_record=record,
    )

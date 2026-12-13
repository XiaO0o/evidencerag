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
    if config["split"] not in ALLOWED_SPLITS:
        problems.append(
            "answer experiments run on train only for now. Dev confirms a fixed "
            "configuration later, once; the test split is reserved for the final "
            "evaluation (docs/data_notes.md)."
        )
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

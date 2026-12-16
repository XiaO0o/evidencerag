"""Contexts: the ranked paragraphs that a question's answer step may use.

They are built once per split by scripts/build_contexts.py, from a recorded retrieval
experiment, for every question including the unanswerable ones. They are stored as
    data/contexts/<retrieval experiment>/<split>.jsonl
    data/contexts/<retrieval experiment>/<split>.manifest.json
Answer experiments read them instead of running retrieval again, so every answerer
sees the same paragraphs.
"""

import json
import time
from collections.abc import Callable
from itertools import zip_longest
from pathlib import Path

from evidencerag.qasper_source import sha256_of

CONTEXTS_DIR = Path("data/contexts")


def paths(retrieval_experiment: str, split: str) -> tuple[Path, Path]:
    """The contexts file and its manifest."""
    directory = CONTEXTS_DIR / retrieval_experiment
    return directory / f"{split}.jsonl", directory / f"{split}.manifest.json"


def build(
    annotations: list[dict],
    corpus: dict[str, list[dict]],
    retriever: Callable[..., list[dict]],
    depth: int,
) -> list[dict]:
    """The first `depth` paragraph IDs the retriever ranks, for every question.

    As in retrieval evaluation, the retriever receives the paper's units and the
    question text only.
    """
    contexts = []
    for question in annotations:
        started = time.perf_counter()
        results = retriever(
            corpus[question["paper_id"]], question["question"], top_k=depth
        )
        contexts.append(
            {
                "question_id": question["question_id"],
                "paper_id": question["paper_id"],
                "retrieved": [result["paragraph_id"] for result in results],
                "retrieval_seconds": time.perf_counter() - started,
            }
        )
    return contexts


def differences_from_record(contexts: list[dict], recorded: list[dict]) -> list[str]:
    """Where contexts differ from a retrieval experiment's recorded per-question rankings.

    A record holds only the first ranks of each question (as many as its largest
    cut-off), so the contexts are compared over those ranks.
    """
    by_question = {c["question_id"]: c["retrieved"] for c in contexts}
    found = []
    for record in recorded:
        question_id = record["question_id"]
        ranked = by_question.get(question_id)
        if ranked is None:
            found.append(f"{question_id}: no context")
        elif ranked[: len(record["retrieved"])] != record["retrieved"]:
            found.append(
                f"{question_id}: the first {len(record['retrieved'])} ranks differ"
            )
    return found


def first_difference(given: list[str], stored: list[str]) -> int | None:
    """The first rank, from 1, at which two rankings differ, or None if they are equal.

    A ranking shorter than the other differs at the rank after its last.
    """
    for rank, (one, other) in enumerate(zip_longest(given, stored), start=1):
        if one != other:
            return rank
    return None


def load(retrieval_experiment: str, split: str) -> tuple[dict[str, list[str]], dict]:
    """{question ID: ranked paragraph IDs} and the manifest, after checking both.

    The file must be the one the manifest describes, and the manifest must record that
    the contexts matched the retrieval experiment's per-question rankings.
    """
    path, manifest_path = paths(retrieval_experiment, split)
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"{manifest_path} not found; run scripts/build_contexts.py "
            f"experiments/{retrieval_experiment} first"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["split"] != split:
        raise ValueError(f"{manifest_path} is for {manifest['split']}, not {split}")
    if sha256_of(path) != manifest["contexts_sha256"]:
        raise ValueError(f"{path} is not the file its manifest describes")
    if manifest["check"]["differences"] != 0:
        raise ValueError(f"{path} did not match the recorded rankings")
    with path.open(encoding="utf-8") as f:
        ranked = {
            record["question_id"]: record["retrieved"] for record in map(json.loads, f)
        }
    return ranked, manifest

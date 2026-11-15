"""Retrieve paragraphs of one paper for a question.

This module reads corpus files only. `load_corpus` rejects any record that is not a
corpus unit, so an annotation file cannot be passed in by mistake.

Every search function has the same shape: (units, question, top_k, ...parameters)
and returns ranked results. `make_retriever` builds one from a config.
"""

import json
import random
from collections.abc import Callable
from functools import partial
from pathlib import Path

from evidencerag.bm25 import BM25, tokenize

CORPUS_FIELDS = {
    "paragraph_id",
    "paper_id",
    "section_index",
    "paragraph_index",
    "section_name",
    "text",
}


class NotACorpusFile(Exception):
    """A record has fields other than those of a corpus unit."""


def load_corpus(path: Path) -> dict[str, list[dict]]:
    """Read a corpus JSON Lines file into {paper_id: units in file order}."""
    by_paper: dict[str, list[dict]] = {}
    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            unit = json.loads(line)
            if set(unit) != CORPUS_FIELDS:
                raise NotACorpusFile(
                    f"{path}:{line_number}: fields {sorted(unit)} are not those of a corpus unit"
                )
            by_paper.setdefault(unit["paper_id"], []).append(unit)
    return by_paper


def _results(units: list[dict], order: list[int], scores: list[float]) -> list[dict]:
    return [
        {
            "rank": rank,
            "score": scores[i],
            "paragraph_id": units[i]["paragraph_id"],
            "section_name": units[i]["section_name"],
            "text": units[i]["text"],
        }
        for rank, i in enumerate(order, start=1)
    ]


def search_bm25(
    units: list[dict], question: str, top_k: int = 5, k1: float = 1.5, b: float = 0.75
) -> list[dict]:
    """Rank the units of one paper against the question.

    Statistics (term rarity, average length) are computed over the given units only,
    so a term is rare or common relative to this paper. Units that share no term with
    the question score zero and are not returned; the result can be shorter than
    top_k, or empty. Ties keep the order of the paper.
    """
    index = BM25([tokenize(unit["text"]) for unit in units], k1=k1, b=b)
    scores = index.scores(tokenize(question))
    ranked = sorted(
        (i for i, score in enumerate(scores) if score > 0),
        key=lambda i: -scores[i],
    )
    return _results(units, ranked[:top_k], scores)


def search_random(
    units: list[dict], question: str, top_k: int = 5, seed: int = 0
) -> list[dict]:
    """Return up to top_k units in random order: the floor every method has to beat.

    The order depends only on the seed, the paper and the question text, so a run
    can be repeated exactly.
    """
    paper_id = units[0]["paper_id"] if units else ""
    rng = random.Random(f"{seed}:{paper_id}:{question}")
    order = rng.sample(range(len(units)), min(top_k, len(units)))
    return _results(units, order, [0.0] * len(units))


# Method name -> (search function, the parameters a config must give).
RETRIEVERS: dict[str, tuple[Callable[..., list[dict]], set[str]]] = {
    "bm25": (search_bm25, {"k1", "b"}),
    "random": (search_random, {"seed"}),
}


def make_retriever(config: dict) -> Callable[..., list[dict]]:
    """Build a search function from a config such as {"method": "bm25", "k1": 1.5, "b": 0.75}.

    Every parameter of the method must be given and no other key is accepted, so a
    config is a complete record of what was run and a misspelt key is an error
    instead of a silent default. Call the result as retriever(units, question, top_k=...).
    """
    parameters = dict(config)
    method = parameters.pop("method", None)
    if method not in RETRIEVERS:
        raise ValueError(
            f"unknown retriever method {method!r}; known: {sorted(RETRIEVERS)}"
        )
    function, expected = RETRIEVERS[method]
    if set(parameters) != expected:
        raise ValueError(
            f"retriever {method!r} takes exactly the parameters {sorted(expected)}, "
            f"got {sorted(parameters)}"
        )
    return partial(function, **parameters)

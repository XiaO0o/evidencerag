"""Retrieve paragraphs of one paper for a question.

This module reads corpus files only. `load_corpus` rejects any record that is not a
corpus unit, so an annotation file cannot be passed in by mistake.
"""

import json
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


def search_bm25(units: list[dict], question: str, top_k: int = 5) -> list[dict]:
    """Rank the units of one paper against the question.

    Statistics (term rarity, average length) are computed over the given units only,
    so a term is rare or common relative to this paper. Units that share no term with
    the question score zero and are not returned; the result can be shorter than
    top_k, or empty. Ties keep the order of the paper.
    """
    index = BM25([tokenize(unit["text"]) for unit in units])
    scores = index.scores(tokenize(question))
    ranked = sorted(
        (i for i, score in enumerate(scores) if score > 0),
        key=lambda i: -scores[i],
    )
    return [
        {
            "rank": rank,
            "score": scores[i],
            "paragraph_id": units[i]["paragraph_id"],
            "section_name": units[i]["section_name"],
            "text": units[i]["text"],
        }
        for rank, i in enumerate(ranked[:top_k], start=1)
    ]

"""Answerers: from a question and its paragraphs to an answer with citations, or a refusal.

Every answerer is called the same way:

    answerer(question, abstract, context) -> Answer

`question` is the question text, `abstract` the paper's abstract unit (or None) and
`context` the ranked paragraph units it may cite. An answerer never sees annotations.
`make_answerer` builds one from a config such as {"method": "top_paragraph"}.
"""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Answer:
    """An answer and the IDs of the paragraphs it cites, or a refusal (no text, no citations)."""

    text: str
    evidence: tuple[str, ...] = ()
    refused: bool = False

    def __post_init__(self):
        if self.refused and (self.text or self.evidence):
            raise ValueError("a refusal has no answer text and cites nothing")


REFUSED = Answer("", (), refused=True)


def refuse(question: str, abstract: dict | None, context: list[dict]) -> Answer:
    """Decline every question: the floor for answering and the ceiling for declining."""
    return REFUSED


def top_paragraph(question: str, abstract: dict | None, context: list[dict]) -> Answer:
    """Answer with the full text of the first paragraph and cite it; refuse if there is none."""
    if not context:
        return REFUSED
    first = context[0]
    return Answer(first["text"], (first["paragraph_id"],))


ANSWERERS: dict[str, Callable[[str, dict | None, list[dict]], Answer]] = {
    "refuse": refuse,
    "top_paragraph": top_paragraph,
}


def make_answerer(config: dict) -> Callable[[str, dict | None, list[dict]], Answer]:
    """The answerer a config names. The answerers without a model take no parameters."""
    parameters = dict(config)
    name = parameters.pop("method", None)
    if name not in ANSWERERS:
        raise ValueError(f"unknown answerer {name!r}; known: {sorted(ANSWERERS)}")
    if parameters:
        raise ValueError(
            f"answerer {name!r} takes no parameters; got {sorted(parameters)}"
        )
    return ANSWERERS[name]

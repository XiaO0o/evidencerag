"""Reranking: a model that reads the question and one paragraph together and scores
how well the paragraph answers it.

Unlike an embedding model, which encodes question and paragraph separately, a
reranker (a cross-encoder) sees both at once, so it can judge whether a paragraph
answers the question rather than only whether it is on the same topic. Nothing can be
computed in advance, so it is used only on the first results of a faster method.

The neural model is only loaded when reranking is used; the tests use a stand-in.
"""

from dataclasses import dataclass
from typing import Protocol

# Pairs scored together. Small batches waste less padding: measured once on 40 train
# questions with 20 paragraphs each, 0.97 s per question with 4 against 1.48 s with
# 20. Scores move by about 5e-5 with the batch size, so it is fixed for every run.
BATCH_SIZE = 4


@dataclass(frozen=True)
class Settings:
    """Everything that decides a reranker's scores."""

    model: str
    revision: str
    instruction: str
    max_length: int
    device: str
    dtype: str


class Scorer(Protocol):
    def score(self, question: str, texts: list[str]) -> list[float]:
        """One score per text; higher means a better answer to the question."""


class CrossEncoderScorer:
    """A Hugging Face reranker, pinned to one revision, with a task instruction."""

    def __init__(self, settings: Settings):
        import torch
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(
            settings.model,
            revision=settings.revision,
            device=settings.device,
            prompts={"task": settings.instruction},
            default_prompt_name="task",
            model_kwargs={"dtype": getattr(torch, settings.dtype)},
            max_length=settings.max_length,
        )

    def score(self, question: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        scores = self.model.predict(
            [(question, text) for text in texts],
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
        )
        return [float(s) for s in scores]


def load_scorer(settings: Settings) -> Scorer:
    return CrossEncoderScorer(settings)


_SCORERS: dict[Settings, Scorer] = {}


def get_scorer(settings: Settings) -> Scorer:
    """The loaded reranker for these settings, loaded once per process."""
    if settings not in _SCORERS:
        _SCORERS[settings] = load_scorer(settings)
    return _SCORERS[settings]

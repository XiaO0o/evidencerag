"""Tests for the answerers that need no model, and for building answerers from configs."""

import pytest

from evidencerag import answerers as an

CONTEXT = [
    {"paragraph_id": "1909.00694:s04:p001", "text": "The seed lexicon has 15 words."},
    {"paragraph_id": "1909.00694:s05:p000", "text": "We train on ACP."},
]


def test_refuse_declines_everything():
    answer = an.refuse("What is the seed lexicon?", None, CONTEXT)
    assert answer == an.Answer("", (), refused=True)


def test_top_paragraph_answers_with_the_first_paragraph_and_cites_it():
    answer = an.top_paragraph("What is the seed lexicon?", None, CONTEXT)
    assert answer == an.Answer(
        "The seed lexicon has 15 words.", ("1909.00694:s04:p001",)
    )


def test_top_paragraph_declines_without_paragraphs():
    assert an.top_paragraph("What is the seed lexicon?", None, []).refused


@pytest.mark.parametrize(
    "changes", [{"text": "15 words"}, {"evidence": ("1909.00694:s04:p001",)}]
)
def test_a_refusal_has_no_answer_and_no_citations(changes):
    with pytest.raises(ValueError):
        an.Answer(**({"text": ""} | changes), refused=True)


def test_make_answerer():
    assert an.make_answerer({"method": "refuse"}) is an.refuse
    assert an.make_answerer({"method": "top_paragraph"}) is an.top_paragraph


@pytest.mark.parametrize(
    "config",
    [{}, {"method": "oracle"}, {"method": "top_paragraph", "k": 1}],
)
def test_make_answerer_refuses_unknown_methods_and_parameters(config):
    with pytest.raises(ValueError):
        an.make_answerer(config)


CLAUDE = {
    "method": "claude",
    "model": "claude-opus-5-5",
    "effort": "medium",
    "prompt": "v1",
    "max_tokens": 16_000,
}


def test_make_answerer_builds_the_claude_answerer(tmp_path):
    from evidencerag.claude_answers import ClaudeAnswerer, Settings
    from evidencerag.responses import ResponseStore

    answerer = an.make_answerer(CLAUDE, ResponseStore(tmp_path), max_paragraphs=5)
    assert isinstance(answerer, ClaudeAnswerer)
    assert answerer.settings == Settings("claude-opus-5-5", "medium", "v1", 16_000)
    assert answerer.max_paragraphs == 5


def test_the_claude_answerer_needs_stored_responses_and_max_paragraphs(tmp_path):
    from evidencerag.responses import ResponseStore

    with pytest.raises(ValueError):
        an.make_answerer(CLAUDE)
    with pytest.raises(ValueError):
        an.make_answerer(CLAUDE, ResponseStore(tmp_path))
    with pytest.raises(ValueError):
        an.make_answerer(
            CLAUDE | {"model": "claude-opus-5"}, ResponseStore(tmp_path), 5
        )

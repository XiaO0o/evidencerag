import json

import pytest

# LangChain is an extra: without it, this file is skipped.
pytest.importorskip("langchain")

from langchain.messages import AIMessage, ToolCall

from evidencerag.agent.build import build_agent
from evidencerag.agent.run import (
    MAX_ROUNDS,
    MODEL,
    ask_agent,
    claude_model,
    cost_usd,
    first_message,
)
from evidencerag.answerers import REFUSED, Answer
from evidencerag.ask import InvalidQuestion, UnknownPaper
from evidencerag.retrieval import search_bm25

QUESTION = "How many words?"
FIFTEEN = json.dumps(
    {
        "insufficient_evidence": False,
        "evidence": ["a:s00:p000"],
        "answer": "fifteen words",
    }
)
ANSWERED = (Answer("fifteen words", ("a:s00:p000",)), "answered")


def reply(content="", search=None, tokens=(1000, 100), stop="end_turn") -> AIMessage:
    """A reply as Claude's come back, with the tokens its request read and wrote."""
    read, written = tokens
    calls = [ToolCall(name="search_paper", args={"query": search}, id=f"call {search}")]
    return AIMessage(
        content,
        tool_calls=calls if search else [],
        response_metadata={"model_name": MODEL, "stop_reason": stop},
        usage_metadata={
            "input_tokens": read,
            "output_tokens": written,
            "total_tokens": read + written,
        },
    )


@pytest.fixture
def ask(made_up_papers, scripted_model):
    """Asks the agent about paper a, on a model that gives these replies.

    Returns the model and the run.
    """

    def run(*replies: AIMessage, retriever=search_bm25):
        model = scripted_model(*replies)
        agent = build_agent(model, made_up_papers, retriever)
        return model, ask_agent(agent, made_up_papers, "a", QUESTION)

    return run


def test_every_request_of_a_run_is_paid_for(ask):
    _, run = ask(
        reply(search="fifteen", tokens=(1000, 100)),
        reply(FIFTEEN, tokens=(2000, 50)),
    )
    assert (run.answer, run.outcome) == ANSWERED
    assert [message.type for message in run.messages] == ["human", "ai", "tool", "ai"]
    # Haiku 5.5: $0.10 for a million tokens read, $0.50 for a million written.
    assert run.cost_usd == pytest.approx((3000 * 0.10 + 150 * 0.50) / 1_000_000)


def test_the_answer_after_the_last_round_is_kept(ask):
    searches = [reply(search=f"fifteen {n}") for n in range(MAX_ROUNDS)]
    model, run = ask(*searches, reply(FIFTEEN))
    assert len(model.calls) == MAX_ROUNDS + 1
    assert (run.answer, run.outcome) == ANSWERED


def test_a_run_that_only_searches_is_stopped_and_still_counted(ask):
    model, run = ask(*[reply(search=f"fifteen {n}") for n in range(50)])
    assert (run.answer, run.outcome) == (REFUSED, "too_many_rounds")
    assert len(model.calls) == MAX_ROUNDS + 1
    assert run.usage[MODEL]["input_tokens"] == 1000 * (MAX_ROUNDS + 1)
    assert run.cost_usd > 0


@pytest.mark.parametrize(
    ("content", "stop", "outcome"),
    [
        ('{"insufficient_evid', "max_tokens", "max_tokens"),
        ("", "refusal", "safety_refusal"),
        ("fifteen words", "end_turn", "invalid_reply"),
    ],
)
def test_a_last_reply_that_cannot_be_read_is_a_refusal(ask, content, stop, outcome):
    _, run = ask(reply(search="fifteen"), reply(content, stop=stop))
    assert (run.answer, run.outcome) == (REFUSED, outcome)
    assert run.usage[MODEL]["output_tokens"] == 200


def test_the_agent_is_given_the_abstract_and_the_question(ask):
    model, _ = ask(reply(search="fifteen"), reply(FIFTEEN))
    assert model.calls[0][1].content == (
        "<abstract>\nPaper a builds a seed lexicon.\n</abstract>\n\n"
        "<question>\nHow many words?\n</question>"
    )


def test_a_question_that_cannot_be_asked_is_refused_first(made_up_papers):
    with pytest.raises(UnknownPaper, match="'z' is not one of the 2 papers"):
        first_message(made_up_papers, "z", QUESTION)
    with pytest.raises(InvalidQuestion, match="empty"):
        first_message(made_up_papers, "a", " ")


def test_nothing_is_traced_even_when_tracing_is_on(ask, monkeypatch):
    from langsmith.utils import get_env_var, tracing_is_enabled

    # Port 9 of this computer: if a trace were sent, it would go nowhere.
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "http://127.0.0.1:9")
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    get_env_var.cache_clear()
    during = []

    def retriever(units, query, top_k):
        during.append(tracing_is_enabled())
        return search_bm25(units, query, top_k=top_k)

    try:
        assert tracing_is_enabled()
        ask(reply(search="fifteen"), reply(FIFTEEN), retriever=retriever)
    finally:
        monkeypatch.undo()
        get_env_var.cache_clear()
    assert during == [False]


def test_the_model_has_the_settings_of_the_baseline_and_a_shorter_limit():
    model = claude_model()
    assert (model.model, model.effort) == ("claude-haiku-5-5", "medium")
    assert model.thinking == {"type": "adaptive"}
    assert model.max_tokens == 4000


def test_cached_tokens_are_refused_and_not_priced_wrongly():
    tokens = {"input_tokens": 1000, "output_tokens": 10, "total_tokens": 1010}
    with pytest.raises(ValueError, match="cached tokens"):
        cost_usd({MODEL: tokens | {"input_token_details": {"cache_read": 900}}})

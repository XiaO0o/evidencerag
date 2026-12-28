import json
from itertools import pairwise

import pytest

# LangChain is an extra: without it, this file is skipped.
pytest.importorskip("langchain")

from langchain.messages import AIMessage, ToolCall
from langchain_anthropic import ChatAnthropic
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from evidencerag.agent import run as runs
from evidencerag.agent.build import PaperAnswer, build_agent, new_memory
from evidencerag.agent.middleware import (
    BUDGET_USD,
    MAX_ROUNDS,
    Budget,
    cost_usd,
    reply_cost,
)
from evidencerag.agent.run import MODEL, ask_agent, check, claude_model
from evidencerag.agent.tools import Context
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
FOLLOW_UP = "And what are they for?"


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


# What such a request costs.
REQUEST_USD = reply_cost(reply())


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
        check(made_up_papers, "z", QUESTION)
    with pytest.raises(InvalidQuestion, match="empty"):
        check(made_up_papers, "a", " ")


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


@pytest.mark.parametrize("written", ["ephemeral_5m_input_tokens", "cache_creation"])
def test_cached_tokens_have_their_own_prices(written):
    # Of 1,000 tokens, 700 were in the cache, 200 went into it, and 100 did neither.
    details = {"cache_read": 700, "cache_creation": 0, written: 200}
    tokens = {"input_tokens": 1000, "output_tokens": 10, "input_token_details": details}
    assert cost_usd({MODEL: tokens}) == pytest.approx(
        (100 * 0.10 + 700 * 0.01 + 200 * 0.125 + 10 * 0.50) / 1_000_000
    )


def test_tokens_cached_for_an_hour_are_refused_and_not_priced_wrongly():
    details = {"ephemeral_1h_input_tokens": 200}
    tokens = {"input_tokens": 1000, "output_tokens": 10, "input_token_details": details}
    with pytest.raises(ValueError, match="cached for an hour"):
        cost_usd({MODEL: tokens})


def test_each_request_is_cached_and_begins_with_the_one_before(made_up_papers):
    sent = []
    replies = iter(
        [
            reply(search="fifteen"),
            reply(FIFTEEN),
            reply(search="fifteen words"),
            reply(FIFTEEN),
        ]
    )

    class Claude(ChatAnthropic):
        """Claude's chat model, but it keeps its requests and sends none."""

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            sent.append(self._get_request_payload(messages, stop=stop, **kwargs))
            return ChatResult(generations=[ChatGeneration(message=next(replies))])

    agent = build_agent(
        Claude(model=MODEL, api_key="none"),
        made_up_papers,
        search_bm25,
        checkpointer=new_memory(),
    )
    ask_agent(agent, made_up_papers, "a", QUESTION)
    ask_agent(agent, made_up_papers, "a", FOLLOW_UP)
    assert len(sent) == 4
    # All of a request is cached, for five minutes.
    assert [request["cache_control"] for request in sent] == [
        {"type": "ephemeral", "ttl": "5m"}
    ] * 4
    # The cache is read up to the first difference, so nothing earlier may change.
    for before, after in pairwise(sent):
        assert (after["tools"], after["system"]) == (before["tools"], before["system"])
        assert after["messages"][: len(before["messages"])] == before["messages"]


@pytest.fixture
def talk(made_up_papers, scripted_model):
    """An agent on a model that gives these replies, and how to ask it questions.

    Returns the model and ask(question, paper_id, conversation, approve). The agent
    remembers conversations unless `memory` is None.
    """

    def start(
        *replies: AIMessage,
        memory=new_memory,
        budget_usd=BUDGET_USD,
        ask_first=False,
    ):
        model = scripted_model(*replies)
        agent = build_agent(
            model,
            made_up_papers,
            search_bm25,
            budget_usd=budget_usd,
            ask_first=ask_first,
            checkpointer=memory() if memory else None,
        )

        def ask(question, paper_id="a", conversation="1", **approval):
            return ask_agent(
                agent, made_up_papers, paper_id, question, conversation, **approval
            )

        return model, ask

    return start


def kinds(messages) -> list[str]:
    return [message.type for message in messages]


def test_a_follow_up_has_the_conversation_and_can_cite_it(talk):
    # The second question is answered without a search, from what the first one found.
    model, ask = talk(reply(search="fifteen"), reply(FIFTEEN), reply(FIFTEEN))
    ask(QUESTION)
    run = ask(FOLLOW_UP)
    given = model.calls[2]
    assert kinds(given) == ["system", "human", "ai", "tool", "ai", "human"]
    # The abstract is not sent again.
    assert given[-1].content == f"<question>\n{FOLLOW_UP}\n</question>"
    assert (run.answer, run.outcome) == ANSWERED


def test_a_paragraph_of_an_earlier_question_is_not_sent_again(talk):
    model, ask = talk(
        reply(search="fifteen"),
        reply(FIFTEEN),
        reply(search="fifteen words"),
        reply(FIFTEEN),
    )
    ask(QUESTION)
    run = ask(FOLLOW_UP)
    first, second = [m.text for m in model.calls[-1] if m.type == "tool"]
    assert "The seed lexicon has fifteen words." in first
    assert second == '<paragraph id="a:s00:p000">Already given above.</paragraph>'
    # It can be cited all the same.
    assert (run.answer, run.outcome) == ANSWERED


def test_the_run_of_a_follow_up_is_only_its_own_part(talk):
    _, ask = talk(
        reply(search="fifteen", tokens=(1000, 100)),
        reply(FIFTEEN, tokens=(2000, 50)),
        reply(FIFTEEN, tokens=(3000, 50)),
    )
    ask(QUESTION)
    run = ask(FOLLOW_UP)
    assert kinds(run.messages) == ["human", "ai"]
    assert run.usage[MODEL]["input_tokens"] == 3000


@pytest.mark.parametrize("other", [{"conversation": "2"}, {"paper_id": "b"}])
def test_another_conversation_or_paper_starts_from_nothing(talk, other):
    model, ask = talk(reply(search="fifteen"), reply(FIFTEEN), reply(FIFTEEN))
    ask(QUESTION)
    run = ask(FOLLOW_UP, **other)
    given = model.calls[2]
    assert kinds(given) == ["system", "human"]
    assert "<abstract>" in given[-1].content
    # What the first conversation found was not found in this one.
    assert (run.answer, run.outcome) == (REFUSED, "invalid_label")


def test_without_a_memory_there_are_no_follow_ups(talk):
    model, ask = talk(
        reply(search="fifteen"), reply(FIFTEEN), reply(FIFTEEN), memory=None
    )
    ask(QUESTION)
    ask(FOLLOW_UP)
    assert kinds(model.calls[2]) == ["system", "human"]
    assert "<abstract>" in model.calls[2][-1].content


def test_a_conversation_goes_on_after_a_run_that_failed(talk):
    _, ask = talk(
        reply(search="fifteen"),
        reply(FIFTEEN),
        reply("not JSON"),
        reply(search="days"),
        reply(FIFTEEN),
    )
    ask(QUESTION)
    # The answer to the first question is not given again for the second.
    failed = ask(FOLLOW_UP)
    assert (failed.answer, failed.outcome) == (REFUSED, "invalid_reply")
    run = ask(FOLLOW_UP)
    assert (run.answer, run.outcome) == ANSWERED


def test_langgraph_reads_the_kept_answer_back_without_a_warning(talk, caplog):
    _, ask = talk(reply(search="fifteen"), reply(FIFTEEN), reply(FIFTEEN))
    ask(QUESTION)
    ask(FOLLOW_UP)
    assert caplog.messages == []


@pytest.mark.parametrize(("budget", "sent"), [(0, 0), (1.5, 2), (2, 2), (2.5, 3)])
def test_nothing_is_sent_once_the_budget_is_spent(talk, budget, sent):
    # Budgets for so many requests. The last one can go over it, as in the baseline.
    searches = [reply(search=f"fifteen {n}") for n in range(4)]
    model, ask = talk(*searches, reply(FIFTEEN), budget_usd=budget * REQUEST_USD)
    run = ask(QUESTION)
    assert len(model.calls) == sent
    assert run.cost_usd == pytest.approx(sent * REQUEST_USD)
    assert (run.answer, run.outcome) == (REFUSED, "over_budget")


def test_the_budget_is_for_the_whole_conversation(talk):
    model, ask = talk(
        reply(search="fifteen"),
        reply(FIFTEEN),
        reply(FIFTEEN),
        budget_usd=2 * REQUEST_USD,
    )
    assert ask(QUESTION).outcome == "answered"
    run = ask(FOLLOW_UP)
    assert (len(model.calls), run.cost_usd) == (2, 0)
    # The answer to the first question is not given again for the second.
    assert (run.answer, run.outcome) == (REFUSED, "over_budget")


def test_another_conversation_has_a_budget_of_its_own(talk):
    _, ask = talk(
        reply(search="fifteen"),
        reply(FIFTEEN),
        reply(search="fifteen"),
        reply(FIFTEEN),
        budget_usd=2 * REQUEST_USD,
    )
    ask(QUESTION)
    run = ask(QUESTION, conversation="2")
    assert (run.answer, run.outcome) == ANSWERED


def test_who_asks_cannot_set_what_is_spent(made_up_papers, scripted_model):
    model = scripted_model(reply(search="fifteen"), reply(FIFTEEN))
    agent = build_agent(model, made_up_papers, search_bm25, budget_usd=REQUEST_USD)
    agent.invoke(
        {"messages": [{"role": "user", "content": QUESTION}], "spent_usd": -1},
        context=Context(paper_id="a"),
    )
    assert len(model.calls) == 1


@pytest.mark.parametrize("wrong", [-1, float("nan")])
def test_a_budget_that_would_never_be_spent_is_refused(wrong):
    with pytest.raises(ValueError, match="budget"):
        Budget(wrong)


def yes(asked: dict) -> bool:
    return True


def no(asked: dict) -> bool:
    return False


def test_every_question_waits_for_a_yes(talk):
    model, ask = talk(
        reply(search="fifteen"), reply(FIFTEEN), reply(FIFTEEN), ask_first=True
    )
    # What was sent and spent each time it asked.
    seen = []

    def approve(asked):
        seen.append((len(model.calls), asked["spent_usd"]))
        return True

    run = ask(QUESTION, approve=approve)
    assert (run.answer, run.outcome) == ANSWERED
    # Once, though the question took two requests.
    assert seen == [(0, 0)]
    assert run.cost_usd == pytest.approx(2 * REQUEST_USD)
    ask(FOLLOW_UP, approve=approve)
    assert seen[1:] == [(2, pytest.approx(2 * REQUEST_USD))]


def test_after_a_no_nothing_is_sent_and_the_question_is_forgotten(talk):
    model, ask = talk(reply(search="fifteen"), reply(FIFTEEN), ask_first=True)
    run = ask("What is the weather?", approve=no)
    assert (run.answer, run.outcome) == (REFUSED, "not_approved")
    assert (model.calls, run.messages, run.cost_usd) == ([], [], 0)
    # The next question starts the conversation.
    ask(QUESTION, approve=yes)
    given = model.calls[0]
    assert kinds(given) == ["system", "human"]
    assert "<abstract>" in given[-1].content
    assert "weather" not in given[-1].content


@pytest.mark.parametrize("approval", [{}, {"approve": lambda asked: "no"}])
def test_only_true_is_a_yes(talk, approval):
    model, ask = talk(reply(FIFTEEN), ask_first=True)
    assert ask(QUESTION, **approval).outcome == "not_approved"
    assert model.calls == []


def test_nobody_is_asked_once_the_budget_is_spent(talk):
    _, ask = talk(reply(FIFTEEN), budget_usd=REQUEST_USD, ask_first=True)
    ask(QUESTION, approve=yes)
    run = ask(FOLLOW_UP, approve=lambda asked: pytest.fail("it asked"))
    assert run.outcome == "over_budget"


class OneWord(PaperAnswer):
    answer: str = Field(description="One word.")


@pytest.mark.parametrize(
    ("part", "changed"),
    [
        ("MODEL", "claude-made-up"),
        ("EFFORT", "low"),
        ("SYSTEM_PROMPT", "Be brief."),
        ("PaperAnswer", OneWord),
        ("TOP_K", 3),
    ],
)
def test_a_change_to_the_agent_is_another_version(monkeypatch, part, changed):
    before = runs.version()
    assert runs.version() == before
    monkeypatch.setattr(runs, part, changed)
    assert runs.version() != before
    # It is written to a file, and read back from there.
    assert json.loads(json.dumps(runs.version())) == runs.version()

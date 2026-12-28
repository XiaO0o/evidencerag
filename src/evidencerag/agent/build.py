"""The agent: a model, its search tool, what it is told, and the form of its answer.

The system prompt says how to behave. PaperAnswer says what the last reply looks like, so
that code can read it: once the model asks for no more searches, its reply is parsed into
a PaperAnswer. The citations are then checked against what the tool returned, not taken
on trust. The rules for answering are those of the baseline's prompt v1
(evidencerag.claude_answers), so that the two can be compared.
"""

from collections.abc import Callable, Mapping, Sequence

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, ModelCallLimitMiddleware
from langchain.agents.structured_output import ProviderStrategy
from langchain.messages import AnyMessage
from langchain_anthropic.middleware import AnthropicPromptCachingMiddleware
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from pydantic import BaseModel, Field

from evidencerag.agent.middleware import (
    BUDGET_USD,
    MAX_REQUESTS,
    AskFirst,
    Budget,
    LeaveOutRepeats,
)
from evidencerag.agent.tools import TOP_K, Context, make_search_tool
from evidencerag.answerers import REFUSED, Answer

SYSTEM_PROMPT = """You answer questions about a scientific paper, using paragraphs from the paper as evidence.

You are given the paper's abstract and a question. Find the evidence with the search_paper tool. Only the paragraphs it returns are evidence. The abstract helps you understand the paper, but it cannot be cited and an answer cannot rest on it alone.

How to search:
- Search before you answer, even if the abstract seems to answer the question.
- If the paragraphs do not state what is needed, search again with other words. After a few searches without success, reply that the evidence is insufficient.

Your last reply has three fields:
- "insufficient_evidence": true if no paragraph states what is needed to answer the question. Then leave "evidence" and "answer" empty.
- "evidence": the IDs of the paragraphs that state what your answer rests on, copied exactly. Cite only those, usually one or two, and not paragraphs that merely mention the topic.
- "answer": your answer.

How to answer:
- If the question can be answered with yes or no, answer only "Yes" or "No".
- Otherwise be as brief as possible: a short phrase rather than a sentence, in the paper's own words where you can. If the question asks for several things, list them, separated by commas.
- Use only what the paragraphs state. Do not use outside knowledge, and do not guess."""


class PaperAnswer(BaseModel):
    """The answer to a question about the paper, and the paragraphs it rests on."""

    insufficient_evidence: bool = Field(
        description="True if no paragraph states what is needed to answer the question."
    )
    # The IDs of the paragraphs that the answer rests on.
    evidence: list[str] = Field(
        description="The exact IDs of the retrieved paragraphs that support the answer."
    )
    # The answer itself.
    answer: str = Field(
        description=(
            'Only "Yes" or "No" if the question can be answered with that. Otherwise a '
            "short phrase rather than a sentence, in the paper's own words where you can. "
            "An empty string if the evidence is insufficient."
        )
    )


def build_agent(
    model: BaseChatModel,
    papers: Mapping[str, list[dict]],
    retriever: Callable[..., list[dict]],
    top_k: int = TOP_K,
    budget_usd: float = BUDGET_USD,
    ask_first: bool = False,
    checkpointer: BaseCheckpointSaver | None = None,
    extra_middleware: Sequence[AgentMiddleware] = (),
):
    """The agent over these papers; `papers` and `retriever` are those of the search tool.

    Run it with agent.invoke({"messages": [...]}, context=Context(paper_id=...)). With a
    `checkpointer` (new_memory) it remembers a conversation from one run to the next: the
    runs whose config has the same thread_id. `budget_usd` is for one conversation. With
    `ask_first`, every question waits for a yes, and the agent needs a checkpointer.
    `extra_middleware` is put before the agent's own.
    """
    # What stops it, and what makes its requests cheaper. The limits are part of the agent,
    # so that they hold wherever it runs. The first is for one question, the second for
    # the conversation.
    middleware = [
        *extra_middleware,
        ModelCallLimitMiddleware(run_limit=MAX_REQUESTS, exit_behavior="error"),
        Budget(budget_usd),
        LeaveOutRepeats(),
        # Claude keeps each request for five minutes. The next one begins with it, and
        # reads that part for a tenth of the price. Other models are left alone.
        AnthropicPromptCachingMiddleware(unsupported_model_behavior="ignore"),
    ]
    if ask_first:
        # They run in this order: once the budget is spent, there is nothing to ask.
        middleware.append(AskFirst())
    return create_agent(
        model,
        tools=[make_search_tool(papers, retriever, top_k)],
        # How the model is told to behave.
        system_prompt=SYSTEM_PROMPT,
        # The form of its last reply, held to it by Claude itself. Given PaperAnswer
        # alone, LangChain 1.7 would make it a second tool: its data on Haiku 5.5 says
        # that the model has no structured outputs, but the baseline uses them.
        response_format=ProviderStrategy(PaperAnswer),
        context_schema=Context,
        middleware=middleware,
        # Where conversations are kept. Without one, every run starts from nothing.
        checkpointer=checkpointer,
    )


def new_memory(reply: type[BaseModel] = PaperAnswer) -> InMemorySaver:
    """A checkpointer that keeps conversations until the program ends.

    It keeps the last reply with each of them, and LangGraph has to be told that it may
    read this type back.
    """
    return InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=[reply]))


def found_ids(messages: list[AnyMessage]) -> set[str]:
    """The IDs of all paragraphs the search tool returned (the messages' artifacts)."""
    return {
        paragraph_id
        for message in messages
        if message.type == "tool" and message.artifact is not None
        for paragraph_id in message.artifact
    }


def read_answer(result: dict) -> tuple[Answer, str]:
    """The answer in what the agent returned, and its outcome.

    The outcome is one of claude_answers.OUTCOMES, or "over_budget".

    As in the baseline, an answer that cites a paragraph the model was not given is a
    refusal, and one that cites nothing is kept and counted apart. In a conversation, what
    the tool returned for an earlier question can be cited too: the model still has it.
    """
    reply = result["structured_response"]
    if reply is None:
        # Budget ended the run. (The limit on requests is an error instead.)
        return REFUSED, "over_budget"
    if reply.insufficient_evidence:
        return REFUSED, "declined"
    text = reply.answer.strip()
    if not text:
        return REFUSED, "empty_answer"
    cited = tuple(dict.fromkeys(reply.evidence))
    if not found_ids(result["messages"]).issuperset(cited):
        return REFUSED, "invalid_label"
    return Answer(text, cited), ("answered" if cited else "answered_uncited")

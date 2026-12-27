"""What stops the agent, and what its requests leave out.

Middleware is code that LangChain runs at fixed points of the agent's loop, for example
before each request to the model. LangChain has one that limits the number of requests
(ModelCallLimitMiddleware; agent.build uses it), but none that limits dollars. In a
conversation the two are not the same: every request holds the conversation so far, so a
late one can cost several times as much as an early one. Budget is that missing limit.

AskFirst waits for a person's yes before a question is sent. LangChain's own middleware
for that (HumanInTheLoopMiddleware) waits before a tool is used. Here the tool costs
nothing and changes nothing; what costs is the model.

LeaveOutRepeats makes the requests shorter. Searches often find the same paragraphs, and
every later request would hold each copy. LangChain's own middleware for long
conversations drops more than copies: SummarizationMiddleware replaces the paragraphs
with a summary, and ContextEditingMiddleware clears old results. A later answer could
then not be checked against them, or would need another search.
"""

from collections.abc import Mapping
from typing import Annotated, NotRequired

from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langchain.agents.middleware.types import PrivateStateAttr
from langchain.messages import AIMessage, AnyMessage, RemoveMessage
from langgraph.types import interrupt

from evidencerag import claude_answers
from evidencerag.ask import check_budget

# Rounds of searching for one question, and the requests they come to with the answer.
MAX_ROUNDS = 5
MAX_REQUESTS = MAX_ROUNDS + 1
# Dollars for one conversation. Five questions cost $0.0022 (docs/agent_notes.md).
BUDGET_USD = 0.01
# Dollars for a million tokens of the prompt cache: to write them, kept for five minutes,
# and to read them. From platform.claude.com/docs/en/build-with-claude/prompt-caching,
# checked on 2026-12-26.
CACHE_PRICES_PER_MILLION = {
    "claude-opus-5-5": {"write": 5.00, "read": 0.20},
    "claude-sonnet-5-5": {"write": 2.50, "read": 0.10},
    "claude-haiku-5-5": {"write": 0.125, "read": 0.01},
}
# What the model reads in place of a paragraph it already has.
GIVEN_ABOVE = '<paragraph id="{}">Already given above.</paragraph>'


def cost_usd(usage: Mapping[str, dict]) -> float:
    """Dollars for tokens added up by model, at the baseline's prices and the cache's."""
    total = 0.0
    for model, tokens in usage.items():
        details = tokens.get("input_token_details") or {}
        if details.get("ephemeral_1h_input_tokens"):
            raise ValueError("tokens cached for an hour have prices this code lacks")
        # What was read from the cache, and what was written to it. LangChain gives the
        # second under one of two names, and 0 under the other.
        read = details.get("cache_read") or 0
        written = (details.get("ephemeral_5m_input_tokens") or 0) + (
            details.get("cache_creation") or 0
        )
        # In LangChain's count, input_tokens is all the input: both of these are in it.
        plain = tokens["input_tokens"] - read - written
        total += claude_answers.cost_usd(
            model, {"input_tokens": plain, "output_tokens": tokens["output_tokens"]}
        )
        prices = CACHE_PRICES_PER_MILLION[model]
        total += (read * prices["read"] + written * prices["write"]) / 1_000_000
    return total


def reply_cost(reply: AIMessage) -> float:
    """Dollars for the request that this message is the reply to."""
    return cost_usd({reply.response_metadata["model_name"]: reply.usage_metadata})


class BudgetState(AgentState):
    """The agent's state, and in it the dollars its conversation has cost so far.

    The sum is private: whoever asks the agent cannot send a sum of their own.
    """

    spent_usd: NotRequired[Annotated[float, PrivateStateAttr]]


class Budget(AgentMiddleware):
    """Ends a run once its conversation has cost `limit_usd`.

    The rule is the baseline's (evidencerag.ask): a request is sent as long as less than
    the limit is spent, so the last one can go over it. With a memory, the sum is kept
    with the conversation, and a follow-up question goes on from it.

    A last reply that cannot be read is not in the sum: the run fails before after_model.
    What it cost is in Run.cost_usd.
    """

    state_schema = BudgetState

    def __init__(self, limit_usd: float):
        super().__init__()
        check_budget(limit_usd)
        self.limit_usd = limit_usd

    # The jumps this hook may make. LangChain ignores any other, without an error.
    @hook_config(can_jump_to=["end"])
    def before_model(self, state: BudgetState, runtime) -> dict | None:
        """Before each request: end the run if the budget is spent."""
        if state.get("spent_usd", 0) >= self.limit_usd:
            return {
                "jump_to": "end",
                "messages": [AIMessage("The budget of this conversation is spent.")],
                # Otherwise the run would still have the answer to the question before.
                "structured_response": None,
            }
        return None

    def after_model(self, state: BudgetState, runtime) -> dict:
        """After each reply: add what its request cost."""
        reply = state["messages"][-1]
        return {"spent_usd": state.get("spent_usd", 0) + reply_cost(reply)}


class AskFirst(AgentMiddleware):
    """Waits for a yes before the first request of every question.

    interrupt() stops the run there and hands `asked` to the caller. The run is kept in
    the agent's memory, so it needs one. It goes on when the caller invokes the agent in
    the same thread with Command(resume=True): this hook then starts again from its first
    line, and interrupt() returns that True.
    """

    state_schema = BudgetState

    def __init__(self, max_requests: int = MAX_REQUESTS):
        super().__init__()
        self.max_requests = max_requests

    @hook_config(can_jump_to=["end"])
    def before_model(self, state: BudgetState, runtime) -> dict | None:
        """Before the first request of a question: ask, and end the run on a no."""
        last = state["messages"][-1]
        # Later requests of the same question come after a message of the tool.
        if last.type != "human":
            return None
        asked = {
            "question": f"Send it? That is at most {self.max_requests} paid requests.",
            "spent_usd": state.get("spent_usd", 0),
        }
        answer = interrupt(asked)
        # Only True is a yes: any text would pass for one, even "no".
        if answer is True:
            return None
        return {
            "jump_to": "end",
            # What was not sent is not part of the conversation.
            "messages": [RemoveMessage(id=last.id)],
            "structured_response": None,
        }


def without_repeats(messages: list[AnyMessage]) -> list[AnyMessage]:
    """The messages with the text of each paragraph once: later results only name it."""
    given = set()
    shorter = []
    for message in messages:
        # Only search results change. One that found nothing has no IDs, and no blocks.
        if message.type == "tool" and message.artifact:
            blocks = []
            for paragraph_id, block in zip(
                message.artifact, message.content, strict=True
            ):
                if paragraph_id in given:
                    block = {"type": "text", "text": GIVEN_ABOVE.format(paragraph_id)}
                given.add(paragraph_id)
                blocks.append(block)
            # A copy: the message itself is part of the conversation, which stays whole.
            message = message.model_copy(update={"content": blocks})
        shorter.append(message)
    return shorter


class LeaveOutRepeats(AgentMiddleware):
    """Sends each paragraph once, however many searches found it.

    It changes the request and not the conversation: there, every result stays as the
    tool returned it. The tool could not do this itself, because searches asked for in
    one reply run side by side and do not see each other's results.
    """

    def wrap_model_call(self, request, handler):
        """Around each request: send it with the shorter messages."""
        messages = without_repeats(request.messages)
        return handler(request.override(messages=messages))

    async def awrap_model_call(self, request, handler):
        """The same when the agent runs asynchronously, as it does on a server.

        Hooks before or after a request do their work and return, so one version is enough.
        This one waits for Claude's reply in the middle. With `await`, the server can go on
        with other conversations during that time.
        """
        messages = without_repeats(request.messages)
        return await handler(request.override(messages=messages))

"""What stops the agent: too many requests, a budget that is spent, or a person who says no.

Middleware is code that LangChain runs at fixed points of the agent's loop, for example
before each request to the model. LangChain has one that limits the number of requests
(ModelCallLimitMiddleware; agent.build uses it), but none that limits dollars. In a
conversation the two are not the same: every request holds the conversation so far, so a
late one costs several times as much as an early one. Budget is that missing limit.

AskFirst waits for a person's yes before a question is sent. LangChain's own middleware
for that (HumanInTheLoopMiddleware) waits before a tool is used. Here the tool costs
nothing and changes nothing; what costs is the model.
"""

from collections.abc import Mapping
from typing import Annotated, NotRequired

from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langchain.agents.middleware.types import PrivateStateAttr
from langchain.messages import AIMessage, RemoveMessage
from langgraph.types import interrupt

from evidencerag import claude_answers
from evidencerag.ask import check_budget

# Rounds of searching for one question, and the requests they come to with the answer.
MAX_ROUNDS = 5
MAX_REQUESTS = MAX_ROUNDS + 1
# Dollars for one conversation: by estimate, enough for about five questions.
BUDGET_USD = 0.01


def cost_usd(usage: Mapping[str, dict]) -> float:
    """Dollars for tokens added up by model, at the baseline's prices."""
    total = 0.0
    for model, tokens in usage.items():
        cached = tokens.get("input_token_details") or {}
        total += claude_answers.cost_usd(
            model,
            {
                # The tokens the model read, and those it wrote.
                "input_tokens": tokens["input_tokens"],
                "output_tokens": tokens["output_tokens"],
                # Cached tokens have other prices: there should be none, and the
                # baseline's function refuses them.
                "cache_read_input_tokens": cached.get("cache_read"),
                "cache_creation_input_tokens": cached.get("cache_creation"),
            },
        )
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

    @hook_config(can_jump_to=["end"])
    def before_model(self, state: BudgetState, runtime) -> dict | None:
        """Before the first request of a question: ask, and end the run on a no."""
        last = state["messages"][-1]
        # Later requests of the same question come after a message of the tool.
        if last.type != "human":
            return None
        asked = {
            "question": f"Send it? That is at most {MAX_REQUESTS} paid requests.",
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

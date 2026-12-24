"""One question to the agent: its model, the limits of a run, and what the run cost.

The agent is a loop, and each turn of the model is a paid request that sends the whole
conversation again: the prompt, the question and every paragraph found so far. So a run
is limited in two ways, in the length of a reply and in the number of turns. The tokens
of its requests are added up as they are made, so that a run that fails is counted too.

Nothing goes to LangSmith from here, whatever LANGSMITH_TRACING says: a trace holds the
text of the paper, and only some of the papers have a license that allows passing it on.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from langchain.agents.structured_output import StructuredOutputError
from langchain_anthropic import ChatAnthropic
from langchain_core.callbacks import get_usage_metadata_callback
from langgraph.errors import GraphRecursionError
from langsmith import tracing_context

from evidencerag import claude_answers
from evidencerag.agent.build import read_answer
from evidencerag.agent.tools import Context
from evidencerag.answerers import REFUSED, Answer
from evidencerag.ask import MAX_RETRIES, TIMEOUT_SECONDS, UnknownPaper, check_question
from evidencerag.qasper_process import abstract_id

# The baseline's cheapest model, at the effort the baseline used.
MODEL = "claude-haiku-5-5"
EFFORT = "medium"
# The most tokens in one reply, thinking included. The longest of the baseline's 291
# replies from this model had 818 (measured by hand, not recorded).
MAX_OUTPUT_TOKENS = 4000
# Rounds of searching before a run is stopped.
MAX_ROUNDS = 5
# LangGraph limits steps, not rounds. The model's turn is a step and the tool's is
# another, so a round takes two, and the answer one more. The limit has to be higher than
# that by one: at the exact number, LangGraph stops the run after the answer is paid for.
MAX_STEPS = 2 * MAX_ROUNDS + 2


@dataclass(frozen=True)
class Run:
    """What one run of the agent gave, and what it used.

    `outcome` is one of claude_answers.OUTCOMES, or "too_many_rounds". `messages` is the
    conversation, empty if the run failed. `usage` has the tokens of all its requests
    added up, by model.
    """

    answer: Answer
    outcome: str
    messages: list
    usage: dict[str, dict]
    cost_usd: float


def claude_model() -> ChatAnthropic:
    """The agent's model. Its key is read from ANTHROPIC_API_KEY."""
    return ChatAnthropic(
        # Which model, and the most tokens it may write in one reply.
        model=MODEL,
        max_tokens=MAX_OUTPUT_TOKENS,
        # As in the baseline: Claude decides how much to think, at this effort.
        thinking={"type": "adaptive"},
        effort=EFFORT,
        timeout=TIMEOUT_SECONDS,
        max_retries=MAX_RETRIES,
    )


def first_message(
    papers: Mapping[str, list[dict]], paper_id: str, question: str
) -> str:
    """What the agent is told first: the paper's abstract, then the question.

    A paper it does not have, or a question the baseline would not take, raises the same
    error as there (evidencerag.ask).
    """
    check_question(question)
    if paper_id not in papers:
        raise UnknownPaper(
            f"paper {paper_id!r} is not one of the {len(papers):,} papers of the agent"
        )
    parts = [
        f"<abstract>\n{unit['text']}\n</abstract>"
        for unit in papers[paper_id]
        if unit["paragraph_id"] == abstract_id(paper_id)
    ]
    return "\n\n".join([*parts, f"<question>\n{question}\n</question>"])


def cost_usd(usage: Mapping[str, dict]) -> float:
    """Dollars for the tokens of a run (Run.usage), at the baseline's prices."""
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


def ask_agent(
    agent, papers: Mapping[str, list[dict]], paper_id: str, question: str
) -> Run:
    """Ask the agent (build.build_agent) one question about one of its papers."""
    message = {"role": "user", "content": first_message(papers, paper_id, question)}
    messages = []
    with tracing_context(enabled=False), get_usage_metadata_callback() as used:
        try:
            # The first message, which paper to search, and the most steps to take.
            result = agent.invoke(
                {"messages": [message]},
                context=Context(paper_id=paper_id),
                config={"recursion_limit": MAX_STEPS},
            )
            messages = result["messages"]
            answer, outcome = read_answer(result)
        except GraphRecursionError:
            answer, outcome = REFUSED, "too_many_rounds"
        except StructuredOutputError as error:
            # The last reply is not a PaperAnswer: it was cut off, or Claude declined.
            stop = error.ai_message.response_metadata.get("stop_reason")
            outcome = claude_answers.STOP_FAILURES.get(stop, "invalid_reply")
            answer = REFUSED
    usage = used.usage_metadata
    return Run(answer, outcome, messages, usage, cost_usd(usage))

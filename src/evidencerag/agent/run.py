"""One question to the agent: its model, what it is sent, and what the run cost.

The agent is a loop, and each turn of the model is a paid request that sends the whole
conversation again: the prompt, the question and every paragraph found so far. The agent
has its own limits on that (evidencerag.agent.middleware). The tokens of the requests
are added up here as they are made, so that a run that fails is counted too.

An agent with a memory can be asked a follow-up question. It is given the conversation
so far, so every question of a long conversation reads more than the one before.

Nothing goes to LangSmith unless the caller says where to (evidencerag.agent.tracing).
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain.agents.structured_output import StructuredOutputError
from langchain_anthropic import ChatAnthropic
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.exceptions import ModelRefusalError
from langgraph.types import Command

from evidencerag import claude_answers
from evidencerag.agent.build import SYSTEM_PROMPT, PaperAnswer, read_answer
from evidencerag.agent.middleware import cost_usd
from evidencerag.agent.tools import TOP_K, Context
from evidencerag.agent.tracing import traced
from evidencerag.answerers import REFUSED, Answer
from evidencerag.ask import MAX_RETRIES, TIMEOUT_SECONDS, UnknownPaper, check_question
from evidencerag.qasper_process import abstract_id

# The baseline's cheapest model, at the effort the baseline used.
MODEL = "claude-haiku-5-5"
EFFORT = "medium"
# The most tokens in one reply, thinking included. The longest of the baseline's 291
# replies from this model had 818 (measured by hand, not recorded).
MAX_OUTPUT_TOKENS = 4000


@dataclass(frozen=True)
class Run:
    """What one run of the agent gave, and what it used.

    `outcome` is one of claude_answers.OUTCOMES, "too_many_rounds", "over_budget" or
    "not_approved". `messages` starts with the question and leaves out the conversation
    before it; it is empty if the run failed or was not approved. `usage` has the tokens
    of all requests of the run added up, by model.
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


def version() -> dict:
    """What the agent is at the moment: its model, and what every request tells it.

    This is kept with its answers (evidencerag.agent.answers), so that those of two
    versions are not taken for one another.
    """
    return {
        "model": MODEL,
        "effort": EFFORT,
        "system_prompt": SYSTEM_PROMPT,
        "answer_format": PaperAnswer.model_json_schema(),
        "paragraphs_per_search": TOP_K,
    }


def check(papers: Mapping[str, list[dict]], paper_id: str, question: str) -> None:
    """Refuse a question the baseline would not take, or about a paper that is not here.

    The errors are those of evidencerag.ask.
    """
    check_question(question)
    if paper_id not in papers:
        raise UnknownPaper(
            f"paper {paper_id!r} is not one of the {len(papers):,} papers of the agent"
        )


def follow_up(question: str) -> str:
    """The message of a later question in a conversation: the question alone."""
    return f"<question>\n{question}\n</question>"


def first_message(units: list[dict], question: str) -> str:
    """The message that starts a conversation: the paper's abstract, then the question."""
    abstracts = [
        f"<abstract>\n{unit['text']}\n</abstract>"
        for unit in units
        if unit["paragraph_id"] == abstract_id(unit["paper_id"])
    ]
    return "\n\n".join([*abstracts, follow_up(question)])


def so_far(agent, config: dict) -> list:
    """The messages of a conversation: none before its first question, or without a memory."""
    if not agent.checkpointer:
        return []
    return agent.get_state(config).values.get("messages", [])


def thread_of(paper_id: str, conversation: str) -> str:
    """The ID of one conversation about one paper.

    An answer can cite what an earlier question found, so two papers must never share a
    thread.
    """
    return f"{paper_id}/{conversation}"


def ask_agent(
    agent,
    papers: Mapping[str, list[dict]],
    paper_id: str,
    question: str,
    conversation: str = "1",
    approve: Callable[[dict], bool] = lambda asked: False,
    read: Callable[[dict], tuple[Answer, str]] = read_answer,
    trace_to: str | None = None,
) -> Run:
    """Ask the agent (build.build_agent) a question about one of its papers.

    If the agent has a memory, a second question in the same conversation about the same
    paper is a follow-up: the agent still has the questions, answers and paragraphs before.

    An agent built with `ask_first` stops before it sends the question. `approve` is then
    given what it asks (middleware.AskFirst), and the run goes on if it returns True.

    `read` checks what the agent returned: deep.read_points for a deep agent.

    `trace_to` is an environment in LangSmith, such as "local": the question is traced
    there. This works only for papers that may be passed on (tracing.NotOpen). Inside an
    experiment, it is tracing.EXPERIMENT.
    """
    check(papers, paper_id, question)
    thread_id = thread_of(paper_id, conversation)
    config = {"configurable": {"thread_id": thread_id}}
    earlier = so_far(agent, config)
    # The abstract is sent once, with the first question.
    if earlier:
        content = follow_up(question)
    else:
        content = first_message(papers[paper_id], question)
    message = {"role": "user", "content": content}
    messages = []
    with (
        traced(trace_to, paper_id, thread_id, question) as outputs,
        get_usage_metadata_callback() as used,
    ):
        try:
            # The question, which paper to search, and the thread.
            result = agent.invoke(
                {"messages": [message]},
                context=Context(paper_id=paper_id),
                config=config,
                version="v2",
            )
            if result.interrupts:
                # The run waits for a yes. The thread has all it needs to go on, but for
                # the context, which LangGraph does not keep.
                approved = approve(result.interrupts[0].value)
                result = agent.invoke(
                    Command(resume=approved),
                    context=Context(paper_id=paper_id),
                    config=config,
                    version="v2",
                )
            # The result has the whole conversation; the run is what came after it.
            messages = result.value["messages"][len(earlier) :]
            if messages:
                answer, outcome = read(result.value)
            else:
                # There was no yes, and AskFirst took the question back.
                answer, outcome = REFUSED, "not_approved"
        except ModelCallLimitExceededError:
            answer, outcome = REFUSED, "too_many_rounds"
        except StructuredOutputError as error:
            # The last reply is not a PaperAnswer: it was cut off, or Claude declined.
            stop = error.ai_message.response_metadata.get("stop_reason")
            outcome = claude_answers.STOP_FAILURES.get(stop, "invalid_reply")
            answer = REFUSED
        except ModelRefusalError:
            # A deep agent says it this way that Claude declined.
            answer, outcome = REFUSED, claude_answers.STOP_FAILURES["refusal"]
        usage = used.usage_metadata
        run = Run(answer, outcome, messages, usage, cost_usd(usage))
        outputs |= {
            "answer": answer.text,
            "evidence": answer.evidence,
            "outcome": outcome,
            "cost_usd": run.cost_usd,
        }
    return run

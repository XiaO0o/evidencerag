"""Traces: what the agent did for a question, recorded in LangSmith.

A trace has every request to the model and every search, each with what went in, what came
out, its tokens and its time. So it holds text of the paper, and it leaves this computer.
Nothing is traced unless the caller says where to, whatever LANGSMITH_TRACING says, and
only papers whose license lets their text be passed on can be (agent.open_papers).

LangChain traces the graph. The graph is given the abstract and the question in one
message, and returns all messages, so in a list every question about a paper would look
the same, and the check of the answer would be missing. That is why `traced` begins each
trace with a record of its own: the question goes in, and the checked answer comes out.

An experiment (agent.evaluate) begins a trace in the same way for each question it asks. The
agent then only adds its steps to it.
"""

import re
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from functools import cache
from pathlib import Path

from langsmith import (
    APIError,
    Client,
    NotFoundError,
    agent_address,
    get_tracing_context,
    trace,
    tracing_context,
)
from langsmith.anonymizer import create_anonymizer

from evidencerag.agent.open_papers import open_papers
from evidencerag.ask import AskError

# The agent in LangSmith that the traces belong to. It has to be made there first.
AGENT_ID = "evidencerag"
# In place of an environment: the question is one of an experiment that is running.
EXPERIMENT = "experiment"


class NotOpen(AskError):
    """The paper's license does not let its text be passed on."""


class NotTaken(AskError):
    """LangSmith would not take a trace."""


def check_open(paper_id: str) -> None:
    """Refuse to trace a paper whose text may not be passed on."""
    if paper_id not in open_papers():
        raise NotOpen(
            f"paper {paper_id!r} cannot be traced: it is not one of those known to be "
            "under CC BY or CC0"
        )


@cache
def client() -> Client:
    """The connection to LangSmith. Its key is read from LANGSMITH_API_KEY.

    A run that fails is traced with its error, and with the paths of the files the error
    went through. They begin with the home folder, which has the user's name: it is sent
    as "~".
    """
    home = {"pattern": re.escape(str(Path.home())), "replace": "~"}
    return Client(anonymizer=create_anonymizer([home]))


def check_agent() -> None:
    """Make sure that LangSmith accepts the key and has the agent.

    Traces are sent in the background. If LangSmith does not take one, there is only a
    warning, and the question has been paid for. So a script asks here before.
    """
    try:
        client().agents.retrieve(AGENT_ID)
    except NotFoundError:
        raise NotTaken(
            f"LangSmith has no agent with the ID {AGENT_ID!r}: add it there first"
        ) from None
    except APIError as error:
        raise NotTaken(f"LangSmith would not take a trace: {error}") from error


@contextmanager
def traced(
    environment: str | None, paper_id: str, thread_id: str, question: str
) -> Iterator[dict]:
    """Traces what is done inside it, if `environment` says where to.

    The environments of an agent in LangSmith are "local", "development", "staging" and
    "production". What the caller puts in the dict it is given becomes the output of the
    trace. With EXPERIMENT, the experiment has begun the trace and gives it an output.
    """
    outputs = {}
    if environment == EXPERIMENT and get_tracing_context()["enabled"] is not True:
        # The experiment is not uploaded ("local"). LangSmith's library then sends nothing
        # itself, but LangChain would still send every step, with the paper's text.
        environment = None
    if environment is None:
        # Off, whatever LANGSMITH_TRACING says.
        with tracing_context(enabled=False):
            yield outputs
        return
    check_open(paper_id)
    if environment == EXPERIMENT:
        # Nothing to set up: LangChain finds the trace of the experiment in the context,
        # and adds its records there.
        yield outputs
        return
    with (
        tracing_context(
            enabled=True,
            client=client(),
            address=agent_address(AGENT_ID, environment),
            # On every record of the trace. LangSmith puts the traces with the same
            # thread_id together, and adds up what the conversation cost.
            metadata={"thread_id": thread_id, "paper_id": paper_id},
        ),
        trace("ask_agent", inputs={"question": question}) as record,
    ):
        yield outputs
        record.end(outputs=outputs)


async def costs(environment: str, since: datetime) -> dict[str, float]:
    """What each conversation cost by LangSmith's count, in dollars, by its thread ID.

    LangSmith counts by itself: it multiplies the tokens of each request by the prices it
    knows. Conversations that began before `since` are left out. One that has just ended
    is missing too: LangSmith lists it about a minute later.
    """
    place = await client().sessions.resolve(**agent_address(AGENT_ID, environment))
    threads = client().threads.query(project_id=place.session_id, min_start_time=since)
    return {thread.thread_id: thread.total_cost async for thread in threads}

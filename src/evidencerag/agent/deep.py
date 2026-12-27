"""The agent in LangChain's harness, Deep Agents: it can also write a brief of a paper.

create_deep_agent calls create_agent, and adds what long tasks often need: tools for files,
a subagent to hand work to, skills, and middleware that shortens long conversations. This
agent uses the skills, and leaves out what it does not need. The search tool and the budget
are those of the other agent (agent.build). It needs the deep extra as well.

What it is told is not in the code but in Markdown files, in agents/paper_brief:

- instructions.md is in every request.
- A skill is for some requests only. Every request has its name and says when to use it.
  The model reads the rest, its SKILL.md, with the tool read_file.
"""

from collections.abc import Callable, Mapping
from itertools import groupby
from pathlib import Path

from deepagents import (
    FilesystemMiddleware,
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain.agents.structured_output import ProviderStrategy
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from pydantic import BaseModel, Field

from evidencerag.agent.build import found_ids
from evidencerag.agent.middleware import (
    BUDGET_USD,
    AskFirst,
    Budget,
    LeaveOutRepeats,
)
from evidencerag.agent.tools import TOP_K, Context, make_search_tool
from evidencerag.answerers import REFUSED, Answer

# From the root of the repository.
FOLDER = Path("agents/paper_brief")
# For one request to the agent. A brief takes more searches than a question.
MAX_REQUESTS = 12

# The harness gives the model a subagent, a second agent to hand work to. The limits below
# would not hold for it: its requests are not counted. So there is none. The harness looks
# this up by the model's provider when an agent is built.
register_harness_profile(
    "anthropic",
    HarnessProfile(
        general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False)
    ),
)


class Point(BaseModel):
    """One statement about the paper, and the paragraphs that state it."""

    heading: str = Field(
        description="The part of the brief it belongs to, or an empty string."
    )
    text: str = Field(description="The statement, without IDs.")
    evidence: list[str] = Field(
        description="The exact IDs of the retrieved paragraphs that state it."
    )


class Points(BaseModel):
    """The last reply: an answer to a question, or a brief of the paper."""

    points: list[Point] = Field(
        description="Empty if no paragraph states what is needed."
    )


def build_deep_agent(
    model: BaseChatModel,
    papers: Mapping[str, list[dict]],
    retriever: Callable[..., list[dict]],
    folder: Path = FOLDER,
    top_k: int = TOP_K,
    budget_usd: float = BUDGET_USD,
    ask_first: bool = False,
    checkpointer: BaseCheckpointSaver | None = None,
):
    """The deep agent over these papers. Run it as the agent of build.build_agent.

    `folder` has its instructions.md, and in skills/ a folder for each skill.
    """
    # Where the model's files are. Under /agent/ it sees the folder, and nothing else of
    # this computer. Files the harness makes for itself stay in the state of the run:
    # they can hold text of the paper, which must not end up in the repository.
    backend = CompositeBackend(
        default=StateBackend(),
        routes={"/agent/": FilesystemBackend(root_dir=folder, virtual_mode=True)},
    )
    middleware = [
        # It takes the place of the harness's own, which lets the model write files too.
        FilesystemMiddleware(backend=backend, tools=["read_file"]),
        ModelCallLimitMiddleware(run_limit=MAX_REQUESTS, exit_behavior="error"),
        Budget(budget_usd),
        LeaveOutRepeats(),
    ]
    if ask_first:
        middleware.append(AskFirst(MAX_REQUESTS))
    return create_deep_agent(
        model,
        tools=[make_search_tool(papers, retriever, top_k)],
        backend=backend,
        # In every request, as a whole. The harness could load it as `memory` too, but
        # then it tells the model to keep the file up to date, and this one is fixed.
        system_prompt=(folder / "instructions.md").read_text(encoding="utf-8"),
        # In every request, with only their names and descriptions.
        skills=["/agent/skills/"],
        response_format=ProviderStrategy(Points),
        context_schema=Context,
        middleware=middleware,
        checkpointer=checkpointer,
    )


def as_markdown(points: list[Point]) -> str:
    """The points as a list under their headings, each with the IDs it cites."""
    lines = []
    for heading, group in groupby(points, key=lambda point: point.heading.strip()):
        if heading:
            lines += ["", f"## {heading}", ""]
        for point in group:
            cited = ", ".join(point.evidence)
            lines.append(f"- {point.text.strip()} [{cited}]")
    return "\n".join(lines).strip()


def read_points(result: dict) -> tuple[Answer, str]:
    """The answer or brief in what the agent returned, and its outcome.

    Every point is checked by itself, as build.read_answer checks an answer. One that
    cites nothing, or a paragraph no search returned, is left out, and the text says so.
    """
    reply = result["structured_response"]
    if reply is None:
        return REFUSED, "over_budget"
    if not reply.points:
        return REFUSED, "declined"
    found = found_ids(result["messages"])
    kept = [
        point
        for point in reply.points
        if point.evidence and found.issuperset(point.evidence)
    ]
    if not kept:
        return REFUSED, "invalid_label"
    text = as_markdown(kept)
    if left_out := len(reply.points) - len(kept):
        text += f"\n\nLeft out, because no search found what they cite: {left_out}."
    cited = dict.fromkeys(label for point in kept for label in point.evidence)
    return Answer(text, tuple(cited)), "answered"

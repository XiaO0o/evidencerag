"""Watching the agent: LangSmith scores its new traces by itself.

An experiment (agent.evaluate) scores answers to questions whose right answers are known. For
a new question there is none to compare with. So only what can be seen without it is scored:
whether the person got an answer that can be used. Two things belong to it in LangSmith:

- An online evaluator is a function that LangSmith runs. Here it is the file usable.py.
- A rule says what it runs on: in which environment of the agent, and on which records.
"""

from datetime import datetime
from pathlib import Path

from langsmith import agent_address

from evidencerag.agent import usable
from evidencerag.agent.tracing import AGENT_ID, client

# What the evaluator is called in LangSmith. Its score has the same name.
SCORE = "usable"
RULES = "/api/v1/runs/rules"
# The records that are scored. A trace has many: the first one, and below it one for each
# request to the model and each search. The environment "local" also has the short traces
# that a person labels (agent.labels), which are not of ask_agent.
SCORED = 'and(eq(is_root, true), eq(name, "ask_agent"))'


async def evaluator() -> str:
    """Put usable.py into LangSmith, or bring it up to date there. Returns its ID."""
    code = {
        "code": Path(usable.__file__).read_text(encoding="utf-8"),
        "language": "python",
    }
    async for one in client().evaluators.list(name_contains=SCORE):
        if one.name == SCORE:
            await client().evaluators.update(one.id, code_evaluator=code)
            return one.id
    made = await client().evaluators.create(
        name=SCORE, type="code", code_evaluator=code
    )
    return made.evaluator.id


async def score_traces(environment: str, since: datetime | None = None) -> bool:
    """Let LangSmith score each new trace in this environment of the agent.

    With `since`, the traces that are there already are scored once too, from then on. This
    is possible only when the rule is made. Returns whether it was made: if there is one, it
    stays as it is.
    """
    place = await client().sessions.resolve(**agent_address(AGENT_ID, environment))
    which = {"session_id": place.session_id, "evaluator_id": await evaluator()}
    if client().request_with_retries("GET", RULES, params=which).json():
        return False
    rule = which | {
        "display_name": f"{SCORE}, {environment}",
        "filter": SCORED,
        # All of them. Where there are many questions, a part would do.
        "sampling_rate": 1,
        # A trace that is scored would be kept for longer, and that costs money.
        "extend_evaluator_trace_retention": False,
        "backfill_from": since and since.isoformat(),
    }
    client().request_with_retries("POST", RULES, json=rule)
    return True

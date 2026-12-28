"""Watching the agent: LangSmith scores its new traces by itself, and says when many are bad.

An experiment (agent.evaluate) scores answers to questions whose right answers are known. For
a new question there is none to compare with. So only what can be seen without it is scored:
whether the person got an answer that can be used. Three things belong to it in LangSmith:

- An online evaluator is a function that LangSmith runs. Here it is the file usable.py.
- A rule says what it runs on: in which environment of the agent, and on which records.
- An alert looks at the mean of the scores, and sends a message when it is too low.
"""

import json
from datetime import datetime
from pathlib import Path

from langsmith import agent_address

from evidencerag.agent import usable
from evidencerag.agent.tracing import AGENT_ID, client

# What the evaluator is called in LangSmith. Its score has the same name.
SCORE = "usable"
RULES, ALERTS = "/api/v1/runs/rules", "/api/v1/platform/alerts"
# The records that are scored. A trace has many: the first one, and below it one for each
# request to the model and each search. The environment "local" also has the short traces
# that a person labels (agent.labels), which are not of ask_agent.
SCORED = 'and(eq(is_root, true), eq(name, "ask_agent"))'
# When a message is sent: if the mean score of the last 60 minutes is below 0.9. Among ten
# answers or more, one that cannot be used is let pass. Among fewer, it is not.
TOO_LOW = {
    "aggregation": "avg",
    "operator": "lt",
    "threshold": 0.9,
    "window_minutes": 60,
}
# How the message reads at ntfy.sh, which puts what LangSmith sends in place of the names in
# brackets. Other services get the same as JSON.
MESSAGE = {
    "X-Template": "yes",
    "X-Title": "{{.alert_rule_name}}",
    "X-Message": (
        "Mean score {{.triggered_metric_value}}, and the limit is "
        "{{.triggered_threshold}}. The traces: {{.runs_url}}"
    ),
}


async def traces_of(environment: str) -> str:
    """The ID of the place in LangSmith with the traces of this environment."""
    place = await client().sessions.resolve(**agent_address(AGENT_ID, environment))
    return place.session_id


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
    which = {
        "session_id": await traces_of(environment),
        "evaluator_id": await evaluator(),
    }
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


async def send_alerts(environment: str, address: str) -> bool:
    """Have LangSmith send a message to this address when the scores are too low.

    Returns whether the alert was made. There is one for each environment: if it is there
    already, it is brought up to date.
    """
    session_id = await traces_of(environment)
    # LangSmith wants the parts of the request that it will send as text.
    request = {
        "url": address,
        "headers": json.dumps(MESSAGE),
        "body": "{}",
        "project_name": f"{AGENT_ID}, {environment}",
    }
    rule = TOO_LOW | {
        "name": f"Unusable answers, {environment}",
        "description": "Too few questions got an answer that can be used.",
        "type": "threshold",
        "attribute": "feedback_score",
        "filter": f'eq(feedback_key, "{SCORE}")',
    }
    alert = {
        "rule": rule,
        "actions": [{"target": "webhook", "config": json.dumps(request)}],
    }
    which = {"session_id": session_id, "name_contains": rule["name"]}
    there = client().request_with_retries("GET", ALERTS, params=which).json()
    for one in there["items"]:
        if one["rule"]["name"] == rule["name"]:
            rule["id"] = one["rule"]["id"]
            path = f"{ALERTS}/{session_id}/{rule['id']}"
            client().request_with_retries("PATCH", path, json=alert)
            return False
    client().request_with_retries("POST", f"{ALERTS}/{session_id}", json=alert)
    return True

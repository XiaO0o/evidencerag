"""Answers that a person labels, to check the judge with (evidencerag.agent.judge).

A judge makes mistakes too. So before it is used, a person says of some answers whether they
are correct. The person goes by the rule that the judge is given, and does not know what the
judge says of them. This is done in LangSmith, in an annotation queue: a list of traces to
go through, with a form to fill in for each. Three things belong to it:

- A feedback config says what a score can be. Here: correct, or not correct.
- The rubric of a queue says which scores its form asks for, and by which rule.
- Feedback is a score that somebody has given to a trace.

The agent's own trace of a question is long, and the annotators' answers are on another
page. So each answer gets a short trace, with what the judge is given and nothing else.
"""

import asyncio
import random

from langsmith import agent_address, trace, tracing_context

from evidencerag import answer_scoring as scoring
from evidencerag.agent.judge import RULE, Case, annotated
from evidencerag.agent.tracing import AGENT_ID, NotTaken, check_open, client

# What the person's score is called in LangSmith. That of the judge is called "correct".
KEY = "human_correct"
# The environment of the agent in LangSmith that the short traces go to.
ENVIRONMENT = "local"


def draw(cases: dict[str, Case], per_half: int, seed: int) -> list[str]:
    """Draw answers to label: as many with a low Answer-F1 as with a high one.

    If nearly all of them were right, a judge that always says "correct" would look good. An
    answer with a low Answer-F1 is more often wrong. Returns the IDs of their questions.
    """

    def score(name: str) -> float:
        _, outputs, reference_outputs = cases[name]
        given = scoring.score(outputs["answer"], [], reference_outputs["answers"])
        return given["answer_f1"]

    by_score = sorted(cases, key=lambda name: (score(name), name))
    middle = len(by_score) // 2
    chance = random.Random(seed)
    drawn = chance.sample(by_score[:middle], per_half)
    drawn += chance.sample(by_score[middle:], per_half)
    # Its place in the queue should not say from which half an answer is.
    chance.shuffle(drawn)
    return drawn


def send(cases: list[Case]) -> list[dict]:
    """Make a short trace in LangSmith for each case. Returns where to find each."""
    for inputs, *_ in cases:
        # The questions and the answers can quote the paper.
        check_open(inputs["paper_id"])
    sent = []
    address = agent_address(AGENT_ID, ENVIRONMENT)
    with tracing_context(enabled=True, client=client(), address=address):
        for inputs, outputs, reference_outputs in cases:
            shown = {
                "question": inputs["question"],
                "annotators": annotated(reference_outputs),
            }
            with trace("answer to label", inputs=shown) as record:
                record.end(outputs={"answer to check": outputs["answer"]})
            sent.append({"run_id": str(record.id), "start_time": record.start_time})
    client().flush()
    return sent


async def arrived(project_id: str, sent: list[dict]) -> None:
    """Wait until LangSmith has the traces, for up to two minutes. It is not told to hurry."""
    ids = {one["run_id"] for one in sent}
    for wait in (0, *[5] * 24):
        await asyncio.sleep(wait)
        there = client().runs.query(
            project_ids=[project_id], ids=sorted(ids), selects=["ID"]
        )
        if ids <= {run.id async for run in there}:
            return
    raise NotTaken("LangSmith does not show the answers after two minutes: try again")


def define_label() -> None:
    """Say in LangSmith what a label can be. This is a feedback config.

    It is for the whole workspace. If it is there already, nothing happens.
    """
    client().create_feedback_config(
        KEY,
        feedback_config={
            "type": "categorical",
            "categories": [
                {"value": 1, "label": "correct"},
                {"value": 0, "label": "not correct"},
            ],
        },
    )


async def make_queue(name: str, sent: list[dict]) -> str:
    """Make an annotation queue with these traces, and return its ID."""
    place = await client().sessions.resolve(**agent_address(AGENT_ID, ENVIRONMENT))
    await arrived(place.session_id, sent)
    define_label()
    queue = client().create_annotation_queue(
        name=name,
        description="Is each answer right? The labels are compared with a model's.",
        rubric_instructions=RULE,
        rubric_items=[
            {
                "feedback_key": KEY,
                "description": "Does it say the same as at least one annotator's answer?",
                "is_required": True,
            }
        ],
    )
    await client().annotation_queues.items.create(
        str(queue.id),
        items=[
            {"item_type": "RUN", "project_id": place.session_id} | one for one in sent
        ],
    )
    return str(queue.id)


def read_labels(traces: dict[str, str]) -> dict[str, bool]:
    """The labels given so far, by the ID of the question.

    `traces` has the ID of the question for that of each trace.
    """
    given = client().list_feedback(run_ids=list(traces), feedback_key=[KEY])
    # If somebody labels an answer twice, the last label counts.
    return {
        traces[str(one.run_id)]: bool(one.score)
        for one in sorted(given, key=lambda one: one.modified_at)
        if one.score is not None
    }

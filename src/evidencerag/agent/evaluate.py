"""Scores for the agent's answers, in LangSmith.

A trace shows what the agent did for a question, and not whether the answer is right. For
that, the answer has to be compared with one that is known to be right. QASPER has such
answers: people read the papers, answered the questions and marked the paragraphs they
used. In the words of LangSmith:

- A dataset is a list of examples. An example is a question with its right answers.
- An evaluator is a function that gives an answer a score.
- An experiment asks all questions of a dataset once and keeps the answers and scores.

The scores are computed as for the baseline (evidencerag.answer_scoring), so that the
agent can be compared with it.
"""

from collections.abc import Callable
from uuid import uuid7

from anthropic import AnthropicError
from langsmith.env import get_git_info
from langsmith.schemas import Example

from evidencerag import answer_scoring as scoring
from evidencerag.agent.answers import Answers
from evidencerag.agent.open_papers import OUTSIDE_SAMPLE
from evidencerag.agent.run import ask_agent
from evidencerag.agent.tracing import AGENT_ID, EXPERIMENT, check_open, client

DATASET = "qasper-open-papers"
ABOUT = (
    "Questions of QASPER about papers under CC BY or CC0, with the annotators' answers. "
    "Evidence is given as paragraph IDs."
)
# What an experiment gets of an answer. The evaluators read the first two.
OUTPUTS = ("answer", "evidence", "outcome", "cost_usd")


class Stopped(BaseException):
    """An experiment ends before all of its questions are asked.

    LangSmith logs an Exception, and goes on with the next question. This is not one, so
    the experiment ends with it.
    """


def reference(answer: dict, ids: dict[str, str]) -> dict:
    """An annotator's answer, as the scores need it.

    The agent cites paragraphs by their IDs, so the evidence is given as IDs too. `ids`
    has the ID of each paragraph of the paper, by its text. Some evidence is not exactly
    the text of a paragraph, such as the name of a section. It stays as it is: no answer
    can cite it, and the baseline's scores count it as missed in the same way.
    """
    evidence = [ids.get(entry["text"], entry["text"]) for entry in answer["evidence"]]
    return scoring.reference(answer | {"evidence": evidence})


def example(question: dict, units: list[dict]) -> dict:
    """A question of QASPER as an example of the dataset.

    `question` is one of evaluation.load_annotations, and `units` are the paragraphs of
    its paper. The example goes to LangSmith, so the paper has to be an open one.
    """
    check_open(question["paper_id"])
    ids = {unit["text"]: unit["paragraph_id"] for unit in units}
    answers = [reference(answer, ids) for answer in question["answers"]]
    return {
        # What the agent is given. It must not hold the right answers.
        "inputs": {"paper_id": question["paper_id"], "question": question["question"]},
        # What only the evaluators are given.
        "reference_outputs": {"answers": answers},
        # The agent is improved with "practice" and then compared on "comparison".
        "split": "practice" if question["paper_id"] in OUTSIDE_SAMPLE else "comparison",
        # To find an example, and to see the scores of one kind of question.
        "metadata": {
            "question_id": question["question_id"],
            "answer_type": " or ".join(sorted({answer["type"] for answer in answers})),
        },
    }


def upload(examples: list[dict]) -> int:
    """Put examples into the dataset in LangSmith, and return how many are new there.

    What is there already stays as it is. So after an interruption, this can be repeated.
    """
    there = set()
    if client().has_dataset(dataset_name=DATASET):
        there = {
            known.metadata["question_id"]
            for known in client().list_examples(dataset_name=DATASET)
        }
    else:
        # The tag puts the dataset under the agent.
        agent = client().agents.retrieve(AGENT_ID)
        client().create_dataset(
            DATASET, description=ABOUT, tag_value_ids=[agent.tag_value_id]
        )
    new = [e for e in examples if e["metadata"]["question_id"] not in there]
    if new:
        client().create_examples(dataset_name=DATASET, examples=new)
    return len(new)


def f1_scores(outputs: dict, reference_outputs: dict) -> list[dict]:
    """How much an answer and its citations have in common with the annotators'.

    As in the baseline, a question that was declined counts as answered "Unanswerable".
    """
    scores = scoring.score(
        outputs["answer"] or scoring.REFUSAL,
        outputs["evidence"],
        reference_outputs["answers"],
    )
    return [{"key": metric, "score": scores[metric]} for metric in scoring.METRICS]


def words(outputs: dict) -> int:
    """How many words an answer has: none if the question was declined.

    This needs no right answer, so it also works for questions that nobody answered yet.
    """
    return len(outputs["answer"].split())


def declined(outputs: list[dict], reference_outputs: list[dict]) -> list[dict]:
    """The share of questions that were declined, with and without an answer in the paper.

    One answer has no share, so this is given all of them at once. In LangSmith's words,
    it is a summary evaluator.
    """
    found = {"declined_unanswerable": [], "declined_answerable": []}
    for output, right in zip(outputs, reference_outputs, strict=True):
        types = {answer["type"] for answer in right["answers"]}
        if types == {"none"}:
            found["declined_unanswerable"].append(not output["answer"])
        elif "none" not in types:
            found["declined_answerable"].append(not output["answer"])
        # If the annotators disagree, the question is in neither, as in the baseline.
    return [
        {"key": name, "score": sum(flags) / len(flags)}
        for name, flags in found.items()
        if flags
    ]


def kept(runs: list[dict]) -> Callable[[dict, dict], dict]:
    """What an experiment can ask in place of the agent: it gives the answers in `runs`.

    An experiment asks a function, its target, one question after another. This one looks
    each answer up, so that answers from before can be scored without paying again.
    """
    by_question = {run["question_id"]: run for run in runs}

    def target(inputs: dict, metadata: dict) -> dict:
        run = by_question[metadata["question_id"]]
        return {key: run[key] for key in OUTPUTS}

    return target


def live(
    agent, papers: dict[str, list[dict]], answers: Answers, budget_usd: float
) -> Callable[[dict, dict], dict]:
    """What an experiment asks to test the agent as it is now: the agent itself.

    Every answer is paid for, so it goes into `answers` at once. A question that has an
    answer there is not asked again. Once they have cost `budget_usd`, no more is asked.
    """
    by_question = {run["question_id"]: run for run in answers.runs}

    def target(inputs: dict, metadata: dict) -> dict:
        question_id = metadata["question_id"]
        if question_id not in by_question:
            if answers.spent_usd >= budget_usd:
                raise Stopped(f"${answers.spent_usd:.4f} is spent")
            try:
                run = ask_agent(
                    agent,
                    papers,
                    # What it is asked: this is all that the example gives it.
                    inputs["paper_id"],
                    inputs["question"],
                    # Every question is a conversation of its own.
                    str(uuid7()),
                    trace_to=EXPERIMENT,
                )
            except AnthropicError as error:
                raise Stopped(f"the Claude API failed: {error}") from error
            kept = answers.add(question_id, inputs["question"], run)
            by_question[question_id] = kept
        return {key: by_question[question_id][key] for key in OUTPUTS}

    return target


def questions(split: str) -> list[Example]:
    """The examples of one split of the dataset, read from LangSmith."""
    return list(client().list_examples(dataset_name=DATASET, splits=[split]))


def leave_out_author() -> None:
    """Keep the name and the email address of the last commit's author on this computer.

    LangSmith's library adds the last commit to every experiment, with its author. It asks
    git only once and keeps the answer, so it is enough to take the author out of that.
    """
    for detail in ("author_name", "author_email"):
        get_git_info().pop(detail, None)


def experiment(
    target: Callable, examples: list[Example], name: str, *, upload: bool, about: dict
) -> list[dict]:
    """Get an answer to every question from `target`, and score it.

    With `upload`, LangSmith keeps the experiment under `name`, with a trace for each
    question. Otherwise nothing is sent there. `about` says what was tried, such as the
    model.

    Returns a row for each question, with its example, its run and its scores.
    """
    leave_out_author()
    results = client().evaluate(
        target,
        data=examples,
        # These are given one answer at a time.
        evaluators=[f1_scores, words],
        # These are given all of them at once.
        summary_evaluators=[declined],
        experiment_prefix=name,
        metadata=about,
        upload_runs=upload,
        # No trace for each score: they are only computed, so there is nothing to see.
        disable_evaluator_tracing=True,
    )
    # If something went wrong on the way, it is raised here and not before.
    return list(results)

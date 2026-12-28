"""The agent against the fixed flow, on the same questions.

Some questions are hard for both of them. So the two are compared question by question: each
question gives the difference of its two scores, and the mean of these differences gets an
interval (evidencerag.answer_scoring.compare). This is called a paired comparison.

The questions are not those the agent was improved with. On those it looks better than it is.

Nothing here needs LangChain. The agent's answers are read from the file they are kept in
(evidencerag.agent.answers).
"""

from evidencerag import answer_scoring as scoring
from evidencerag import claude_answers as claude
from evidencerag import evaluation as ev


def right_answers(question: dict) -> list[dict]:
    """The annotators' answers to a question of evaluation.load_annotations, as references."""
    return [
        scoring.reference(
            answer | {"evidence": [entry["text"] for entry in answer["evidence"]]}
        )
        for answer in question["answers"]
    ]


def scored(
    runs: list[dict], questions: list[dict], units: dict[str, dict]
) -> list[dict]:
    """A record for each question, in the form of the fixed flow's (scripts/evaluate_answers.py).

    `runs` are the agent's answers, `questions` are those of evaluation.load_annotations,
    and `units` has the paragraphs by their IDs. The scores are QASPER's own, which compare
    the texts of the paragraphs.
    """
    by_question = {run["question_id"]: run for run in runs}
    records = []
    for question in questions:
        run = by_question[question["question_id"]]
        scores = scoring.score(
            run["answer"] or scoring.REFUSAL,
            [units[paragraph_id]["text"] for paragraph_id in run["evidence"]],
            right_answers(question),
        )
        marked = ev.gold_sets(question)
        records.append(
            {
                "question_id": question["question_id"],
                "paper_id": question["paper_id"],
                "group": scoring.question_group(question["answers"]),
                # Whether the searches found what an annotator marked.
                "evidence_in_context": any(ids & set(run["found"]) for ids in marked)
                if marked
                else None,
                "refused": not run["answer"],
                "answer": run["answer"],
                "evidence": run["evidence"],
                "answer_type": scores["answer_type"],
                "scores": {name: scores[name] for name in scoring.METRICS},
            }
        )
    return records


def outcome(ci95: list[float]) -> str:
    """What the 95% interval of a difference, agent minus fixed flow, says of the agent."""
    low, high = ci95
    if low > 0:
        return "better"
    if high < 0:
        return "worse"
    # Zero is in the interval, so chance alone could make such a difference.
    return "not clear"


def full_price(record: dict) -> float:
    """What an answer of the fixed flow costs in dollars without the discount for batches."""
    made = record["generation"]
    return claude.cost_usd(made["model"], made["usage"] | {"service_tier": "standard"})


def evidence_given(records: list[dict]) -> dict:
    """For how many questions the marked evidence was among the paragraphs Claude had."""
    flags = [r["evidence_in_context"] for r in records]
    known = [flag for flag in flags if flag is not None]
    return {"questions": len(known), "given": sum(known)}


def against(records: list[dict], stored: list[dict], samples: int, seed: int) -> dict:
    """The agent's records compared with those of the fixed flow for the same questions.

    `stored` are the records of an experiment, and may hold more questions than these.
    `samples` and `seed` are for the intervals (evaluation.bootstrap_means).
    """
    by_question = {record["question_id"]: record for record in stored}
    # What the fixed flow got for each of the agent's questions, in the same order.
    same = [by_question[record["question_id"]] for record in records]
    # Each difference is the agent's score minus that of the fixed flow.
    compared = scoring.compare(records, same, samples, seed)
    for name, metric in compared["metrics"].items():
        metric["fixed_flow"] = ev.mean([record["scores"][name] for record in same])
        metric["outcome"] = outcome(metric["ci95"])
    return compared | {
        "evidence_given": evidence_given(same),
        "refused": sum(record["refused"] for record in same),
        "cost_usd_per_question": ev.mean([full_price(record) for record in same]),
    }


def judged(
    agent: dict[str, bool],
    fixed: dict[str, bool],
    papers: dict[str, str],
    samples: int,
    seed: int,
) -> dict:
    """The agent against the fixed flow, by how many of their answers are correct.

    `agent` and `fixed` say for each question, by its ID, whether the answer is correct
    (evidencerag.agent.judge). `papers` says which paper a question is about. `samples` and
    `seed` are for the interval, as in `against`.
    """
    # LangSmith shows the same two numbers when it compares two experiments.
    improved = sum(agent[name] and not fixed[name] for name in agent)
    regressed = sum(fixed[name] and not agent[name] for name in agent)
    changes = [
        {"paper_id": papers[name], "scores": {"correct": agent[name] - fixed[name]}}
        for name in agent
    ]
    counts, sums = ev.paper_totals(changes, ["correct"])
    ci95 = ev.interval(ev.bootstrap_means(counts, sums, samples, seed)["correct"])
    return {
        "correct": ev.mean([fixed[name] for name in agent]),
        # A question that both got right, or both wrong, does not change it.
        "difference": (improved - regressed) / len(agent),
        "ci95": ci95,
        "outcome": outcome(ci95),
        "improved": improved,
        "regressed": regressed,
    }

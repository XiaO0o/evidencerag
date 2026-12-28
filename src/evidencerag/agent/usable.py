"""Did a question get an answer that can be used? LangSmith asks this of each new trace.

This file is sent to LangSmith as it is (evidencerag.agent.watch), and runs there without the
rest of the project. So it cannot import anything from it.
"""


def perform_eval(run, example=None):
    """Score a trace of the agent: 1 if the answer can be used, and 0 if not.

    `run` is the first record of the trace. Its outputs are what run.ask_agent put there: the
    answer, the paragraphs it cites, the cost, and the outcome. The outcome is one word, such
    as "answered" or "answered_uncited" (see run.Run). LangSmith gives an `example` only in
    an experiment.
    """
    # A question that failed has no outputs.
    outcome = (run.get("outputs") or {}).get("outcome")
    if outcome == "not_approved":
        # The person did not want it asked after all. There is nothing to score.
        return {}
    # To decline is honest, and so it counts as usable. An answer that cites nothing cannot
    # be checked, and does not.
    return {"usable": int(outcome in ("answered", "declined"))}

import json
import runpy
import sys
from pathlib import Path

import pytest

# LangChain is an extra: without it, this file is skipped.
pytest.importorskip("langchain")

from anthropic import AnthropicError
from langchain.messages import AIMessage
from langchain_anthropic import ChatAnthropic
from langchain_core.outputs import ChatGeneration, ChatResult
from langsmith.utils import get_env_var, tracing_is_enabled

from evidencerag.agent import judge, run
from evidencerag.agent.answers import OtherVersion
from evidencerag.agent.evaluate import Stopped
from evidencerag.evaluation import load_annotations

ROOT = Path(__file__).resolve().parents[1]

# What the evaluators are given: the question, and what the annotators answered.
QUESTION = {"paper_id": "a", "question": "How large is the lexicon?"}
SPAN = {
    "answer": "fifteen words",
    "evidence": ["The seed lexicon has fifteen words."],
    "type": "extractive",
}
FREE = {"answer": "It has 15.", "evidence": [], "type": "abstractive"}
NOTHING = {"answer": "Unanswerable", "evidence": [], "type": "none"}


def right(*answers: dict) -> dict:
    return {"answers": list(answers)}


def given(answer: str = "") -> dict:
    """What the agent gives for a question. Without an answer, it declined."""
    return {"answer": answer, "evidence": [], "outcome": "made up", "cost_usd": 0.001}


def reply(correct: bool = True, reason: str = "Both say 15.", **changed) -> AIMessage:
    """A judgment as Claude's come back, for $0.00015."""
    content = json.dumps({"reason": reason, "correct": correct})
    return AIMessage(
        **{"content": content} | changed,
        response_metadata={"model_name": run.MODEL, "stop_reason": "end_turn"},
        usage_metadata={
            "input_tokens": 1000,
            "output_tokens": 100,
            "total_tokens": 1100,
        },
    )


def claude(*replies: AIMessage | Exception) -> tuple[ChatAnthropic, list]:
    """Claude's chat model, but with these replies, and the list of what it is asked.

    For each request, the list has the messages, the options, and if it was traced.
    """
    asked = []

    class Claude(ChatAnthropic):
        def _generate(self, messages, stop=None, run_manager=None, **options):
            asked.append((messages, options, tracing_is_enabled()))
            message = replies[len(asked) - 1]
            if isinstance(message, Exception):
                raise message
            return ChatResult(generations=[ChatGeneration(message=message)])

    return Claude(model=run.MODEL, api_key="sk-ant-made-up"), asked


@pytest.fixture
def judged(tmp_path):
    """Makes a judge whose model gives the prepared replies.

    It has what the model was asked (`asked`), and its judgments (`judgments`).
    """

    def make(*replies, budget: float = 1.0):
        model, asked = claude(*replies)
        judgments = judge.Judgments(tmp_path / "first.json", judge.version())
        correct = judge.make_judge(model, judgments, budget)
        correct.asked, correct.judgments = asked, judgments
        return correct

    return make


@pytest.mark.parametrize(
    ("answer", "answers", "expected"),
    [
        # It declined, and so did an annotator.
        ("", [NOTHING], True),
        ("", [SPAN, NOTHING], True),
        # It declined, but there is an answer.
        ("", [SPAN], False),
        # It answered, but there is none.
        ("fifteen words", [NOTHING], False),
        # The very words of an annotator, apart from "the" and the full stop.
        ("The fifteen words.", [FREE, SPAN], True),
        # Only a judge can tell.
        ("15", [SPAN], None),
        ("fifteen", [SPAN, NOTHING], None),
    ],
)
def test_code_decides_what_needs_no_judge(answer, answers, expected):
    assert judge.decided(given(answer), right(*answers)) is expected


def test_what_code_decides_is_free(judged):
    correct = judged()
    result = correct(QUESTION, given(), right(NOTHING))
    assert (result["score"], result["comment"]) == (True, "decided by code")
    assert correct.asked == []


def test_the_judge_has_to_give_a_reason_and_then_a_judgment(judged):
    correct = judged(reply())
    correct(QUESTION, given("15"), right(SPAN))
    [(_, options, _)] = correct.asked
    form = options["output_config"]["format"]
    assert form["type"] == "json_schema"
    assert list(form["schema"]["properties"]) == ["reason", "correct"]


def test_the_judge_is_given_the_question_and_the_answers_and_no_paper(judged):
    correct = judged(reply())
    correct(QUESTION, given("15"), right(SPAN, NOTHING, FREE))
    [([system, human], *_)] = correct.asked
    assert system.content == judge.INSTRUCTIONS
    assert human.content == (
        "<question>\nHow large is the lexicon?\n</question>\n\n"
        "<annotator_answer>\nfifteen words\n</annotator_answer>\n\n"
        "<annotator_answer>\nIt has 15.\n</annotator_answer>\n\n"
        "<answer_to_check>\n15\n</answer_to_check>"
    )


@pytest.mark.parametrize("verdict", [True, False])
def test_langsmith_is_given_the_judgment_and_the_reason(judged, verdict):
    correct = judged(reply(verdict, "Both say 15."))
    assert correct(QUESTION, given("15"), right(SPAN)) == {
        "key": "correct",
        "score": verdict,
        "comment": "Both say 15.",
    }


def test_nothing_is_traced_even_when_tracing_is_on(judged, monkeypatch):
    # Port 9 of this computer: if a trace were sent, it would go nowhere.
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "http://127.0.0.1:9")
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    get_env_var.cache_clear()
    correct = judged(reply())
    try:
        assert tracing_is_enabled()
        correct(QUESTION, given("15"), right(SPAN))
    finally:
        monkeypatch.undo()
        get_env_var.cache_clear()
    [(_, _, traced)] = correct.asked
    assert traced is False


def test_the_same_answer_is_not_paid_for_twice(judged):
    first = judged(reply())
    given_first = first(QUESTION, given("15"), right(SPAN))
    assert first(QUESTION, given("15"), right(SPAN)) == given_first
    assert len(first.asked) == 1
    # It is kept in a file, so this holds after a new start too.
    again = judged()
    assert again(QUESTION, given("15"), right(SPAN)) == given_first
    assert again.judgments.spent_usd == pytest.approx(0.00015)


def test_another_answer_is_judged_on_its_own(judged):
    correct = judged(reply(True), reply(False))
    assert correct(QUESTION, given("15"), right(SPAN))["score"] is True
    assert correct(QUESTION, given("50"), right(SPAN))["score"] is False


def test_the_judgments_of_two_judges_are_not_mixed(judged, monkeypatch):
    judged(reply())(QUESTION, given("15"), right(SPAN))
    monkeypatch.setattr(judge, "INSTRUCTIONS", "Be kind.")
    with pytest.raises(OtherVersion, match="another version of the judge"):
        judged()


def test_nothing_is_asked_once_the_budget_is_spent(judged):
    correct = judged(reply(), budget=0.0001)
    correct(QUESTION, given("15"), right(SPAN))
    with pytest.raises(Stopped, match="is spent"):
        correct(QUESTION, given("50"), right(SPAN))
    # What is there already is still given out.
    assert correct(QUESTION, given("15"), right(SPAN))["score"] is True
    assert len(correct.asked) == 1


def test_a_reply_that_cannot_be_read_stops_the_judge_and_is_counted(judged):
    correct = judged(reply(content='{"reason": "Both'), reply())
    with pytest.raises(Stopped, match="cannot be read"):
        correct(QUESTION, given("15"), right(SPAN))
    assert correct.judgments.spent_usd == pytest.approx(0.00015)
    # It is no judgment, so the answer is judged the next time.
    assert correct(QUESTION, given("15"), right(SPAN))["score"] is True


def test_an_error_of_the_api_stops_the_judge(judged):
    correct = judged(AnthropicError("made up"))
    with pytest.raises(Stopped, match="the Claude API failed: made up"):
        correct(QUESTION, given("15"), right(SPAN))
    assert correct.judgments.runs == []


# A person and the judge on five answers. They agree on the first three.
LABELS = {"a": True, "b": False, "c": True, "d": False, "e": True}
JUDGED = {"a": True, "b": False, "c": True, "d": True, "e": False, "f": True}


def test_agreement_is_the_share_of_answers_judged_the_same():
    found = judge.agreement(LABELS, JUDGED)
    # Only the answers that the person has labelled count.
    assert (found["answers"], found["same"]) == (5, 0.6)


def test_agreement_says_in_which_way_the_judge_is_wrong():
    # It is too kind to d and too strict with e.
    found = judge.agreement(LABELS, JUDGED)
    assert (found["too_kind"], found["too_strict"]) == (1, 1)
    # Most labels are "correct" here, so a judge that says nothing else agrees often.
    always = judge.agreement(LABELS, dict.fromkeys(LABELS, True))
    assert always == {"answers": 5, "same": 0.6, "too_kind": 2, "too_strict": 0}


def test_every_labelled_answer_has_to_be_judged():
    with pytest.raises(KeyError):
        judge.agreement(LABELS, {"a": True})


def annotation(question_id: str, **answer) -> dict:
    """A question with one annotator's answer, as in the processed annotations."""
    nothing = {
        "unanswerable": False,
        "extractive_spans": [],
        "yes_no": None,
        "free_form_answer": "",
        "evidence": [],
    }
    return {
        "question_id": question_id,
        "paper_id": "a",
        "question": f"What about {question_id}?",
        "answers": [nothing | answer],
    }


@pytest.fixture
def judge_answers(monkeypatch, tmp_path):
    """Runs scripts/judge_answers.py on prepared answers, with a model that says yes.

    There are three answers of the agent (mine), and two of a recorded experiment (flow).
    """
    questions = [
        annotation("size", extractive_spans=["fifteen words"]),
        annotation("trees", yes_no=True),
        annotation("missing", unanswerable=True),
    ]
    lines = "".join(json.dumps(question) + "\n" for question in questions)
    (tmp_path / "annotations-train.jsonl").write_text(lines, encoding="utf-8")
    mine = {"size": "15", "trees": "Yes", "missing": "It is not stated."}
    kept = [{"question_id": name, "answer": answer} for name, answer in mine.items()]
    flow = [
        {"question_id": "size", "answer": "15", "refused": False},
        {"question_id": "trees", "answer": "Unanswerable", "refused": True},
    ]
    for path, text in {
        "data/agent-runs/mine.json": json.dumps({"runs": kept}),
        "data/experiments/flow/predictions.jsonl": "\n".join(map(json.dumps, flow)),
    }.items():
        (tmp_path / path).parent.mkdir(parents=True)
        (tmp_path / path).write_text(text, encoding="utf-8")
    # Not in the repository: there, the script would read the real .env.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-made-up")
    model, asked = claude(reply(), reply())
    monkeypatch.setattr(run, "claude_model", lambda: model)

    def start(*arguments: str, reply: str = "y"):
        monkeypatch.setattr("builtins.input", lambda prompt: reply)
        options = ["judge_answers.py", *arguments, "--processed", "."]
        monkeypatch.setattr(sys, "argv", options)
        runpy.run_path(str(ROOT / "scripts" / "judge_answers.py"), run_name="__main__")

    start.asked, start.path = asked, tmp_path / "data/judgments/first.json"
    return start


def test_the_script_prints_how_many_answers_are_correct(judge_answers, capsys):
    judge_answers("first", "mine", "flow")
    lines = [line.split() for line in capsys.readouterr().out.splitlines()]
    # Of the agent's, "15" is judged, "Yes" is right, and one should have been declined.
    assert ["mine", "3", "2", "1", "66.7%"] in lines
    # The other flow has the same answer to the first question: it is judged once.
    assert ["flow", "2", "1", "1", "50.0%"] in lines
    assert len(judge_answers.asked) == 1


def test_the_script_says_the_price_and_sends_nothing_after_a_no(judge_answers, capsys):
    with pytest.raises(SystemExit, match="Nothing was sent"):
        judge_answers("first", "mine", reply="n")
    assert "1 answers to judge" in capsys.readouterr().out
    assert judge_answers.asked == []
    assert not judge_answers.path.exists()


def test_the_script_says_so_if_the_budget_is_not_enough(judge_answers, capsys):
    with pytest.raises(SystemExit, match="Nothing was sent"):
        judge_answers("first", "mine", "--budget", "0.0001", reply="n")
    assert "give more with --budget" in capsys.readouterr().out
    judge_answers("first", "mine")
    assert "give more with --budget" not in capsys.readouterr().out


def test_the_script_asks_nothing_if_all_is_judged(judge_answers, capsys, monkeypatch):
    judge_answers("first", "mine")
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    judge_answers("first", "mine", reply="n")
    assert capsys.readouterr().out.count("66.7%") == 2


def test_the_script_keeps_what_was_paid_for_when_it_stops(judge_answers):
    with pytest.raises(SystemExit, match="Stopped: .* is spent"):
        # The two flows give other answers to the first question here.
        path = Path("data/experiments/flow/predictions.jsonl")
        path.write_text(path.read_text().replace("15", "fifty"), encoding="utf-8")
        judge_answers("first", "mine", "flow", "--budget", "0.0001")
    assert len(json.loads(judge_answers.path.read_text())["runs"]) == 1


def test_the_script_wants_answers_that_are_there(judge_answers):
    with pytest.raises(SystemExit, match="no answers with the name 'yours'"):
        judge_answers("first", "yours")


@pytest.fixture
def labels(judge_answers, tmp_path) -> Path:
    """A person's labels of two of the agent's answers, in a file.

    The model says "correct" to both. The person says so only of the second.
    """
    given = {"size": False, "trees": True}
    kept = json.loads(Path("data/agent-runs/mine.json").read_text(encoding="utf-8"))
    mine = {run["question_id"]: {"answer": run["answer"]} for run in kept["runs"]}
    cases = judge.cases(mine, load_annotations(tmp_path / "annotations-train.jsonl"))
    path = tmp_path / "judge" / "labels.json"
    path.parent.mkdir()
    content = {
        "answers": "mine",
        "cases_sha256": judge.checksum(cases[name] for name in given),
        "labels": given,
    }
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


def test_the_script_compares_the_judge_with_a_person(judge_answers, labels, capsys):
    judge_answers("first", "mine", "--labels", str(labels))
    out = capsys.readouterr().out
    assert "Of 2 answers that a person labelled, the judge says the same of 50%" in out
    assert "too kind to 1 and too strict with 0" in out
    # The answer they differ on is printed, to be read, and the other one is not.
    assert "size: the person says False, the judge True" in out
    assert "The judge's reason: Both say 15." in out
    assert "What about trees?" not in out


def test_the_script_records_the_comparison_without_any_text(judge_answers, labels):
    judge_answers("first", "mine", "--labels", str(labels))
    path = labels.with_name("first.json")
    recorded = json.loads(path.read_text(encoding="utf-8"))
    assert recorded["result"] == {
        "answers": 2,
        "same": 0.5,
        "too_kind": 1,
        "too_strict": 0,
        "differ": {"size": True},
    }
    assert recorded["version"] == judge.version()
    assert recorded["judgments"]["cost_usd"] == pytest.approx(0.00015)
    # It goes into Git: no question, no answer and no reason.
    text = path.read_text(encoding="utf-8")
    assert not [part for part in ("What about", "fifteen", "Both say") if part in text]


def test_a_recorded_comparison_is_not_written_again(judge_answers, labels, capsys):
    judge_answers("first", "mine", "--labels", str(labels))
    path = labels.with_name("first.json")
    before = path.read_text(encoding="utf-8")
    judge_answers("first", "mine", "--labels", str(labels))
    assert "The same as recorded" in capsys.readouterr().out
    assert path.read_text(encoding="utf-8") == before

    path.write_text(before.replace('"too_kind": 1', '"too_kind": 0'), encoding="utf-8")
    with pytest.raises(SystemExit, match="NOT what is recorded"):
        judge_answers("first", "mine", "--labels", str(labels))


def test_labels_are_only_for_the_answers_they_were_given_to(judge_answers, labels):
    with pytest.raises(SystemExit, match="with the name 'mine'"):
        judge_answers("first", "flow", "--labels", str(labels))
    # The same name, but another answer.
    path = Path("data/agent-runs/mine.json")
    path.write_text(path.read_text().replace('"15"', '"fifty"'), encoding="utf-8")
    with pytest.raises(SystemExit, match="not the same any more"):
        judge_answers("first", "mine", "--labels", str(labels))
    # Both are found out before anything is paid for.
    assert judge_answers.asked == []


@pytest.fixture
def experiment(judge_answers, tmp_path) -> Path:
    """A comparison of the agent with one fixed flow, on the questions about paper "a".

    The agent answers all three, but should have declined the last one. The fixed flow
    declines all three, and was also asked about another paper.
    """
    other = annotation("other", extractive_spans=["web text"]) | {"paper_id": "b"}
    with Path("annotations-train.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(other) + "\n")
    mine = {"size": "15", "trees": "Yes", "missing": "It is not stated."}
    flow = {"other": "text", "missing": "", "trees": "", "size": ""}
    for name, given in {"agent": mine, "flow": flow}.items():
        lines = [
            {"question_id": key, "answer": answer, "refused": not answer}
            for key, answer in given.items()
        ]
        path = Path("data/experiments") / name / "predictions.jsonl"
        path.parent.mkdir(exist_ok=True)
        path.write_text("\n".join(map(json.dumps, lines)), encoding="utf-8")
    sample = {key: "made up" for key in ("description", "seed", "method", "questions")}
    config = {
        "sample": "one",
        "compare_with": ["flow"],
        "bootstrap": {"samples": 50, "seed": 0},
    }
    folder = tmp_path / "experiments" / "agent"
    for path, content in {
        folder / "config.json": config,
        folder.parent / "samples" / "one.json": sample
        | {"split": "train", "papers": 1, "paper_ids": ["a"]},
    }.items():
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(content), encoding="utf-8")
    return folder


def test_the_script_compares_the_flows_by_their_judgments(
    judge_answers, experiment, capsys
):
    judge_answers("first", "--experiment", str(experiment))
    lines = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert ["agent", "3", "2", "1", "66.7%"] in lines
    assert ["flow", "3", "3", "0", "33.3%"] in lines
    [against] = [line for line in lines if line[:2] == ["flow", "+33.3"]]
    assert against[-4:] == ["2", "improved,", "1", "regressed"]
    # The question about the other paper takes a judge, but is not in the comparison.
    assert len(judge_answers.asked) == 1


def test_the_script_records_the_judged_comparison_without_any_text(
    judge_answers, experiment
):
    judge_answers("first", "--experiment", str(experiment))
    text = (experiment / "judged.json").read_text(encoding="utf-8")
    recorded = json.loads(text)
    result, flow = recorded["result"], recorded["result"]["fixed_flow"]["flow"]
    assert (recorded["judge"], result["questions"]) == ("first", 3)
    assert result["correct"] == pytest.approx(2 / 3)
    assert flow["correct"] == pytest.approx(1 / 3)
    assert (flow["improved"], flow["regressed"]) == (2, 1)
    assert recorded["version"] == judge.version()
    assert recorded["judgments"] == {"judged": 1, "cost_usd": pytest.approx(0.00015)}
    assert not [part for part in ("What about", "stated", "Both say") if part in text]


def test_only_the_judgments_of_the_comparison_count_as_its_cost(
    judge_answers, experiment
):
    # The answer about the other paper.
    judge_answers("first", "flow")
    assert len(judge_answers.asked) == 1
    judge_answers("first", "--experiment", str(experiment))
    assert len(judge_answers.asked) == 2
    recorded = json.loads((experiment / "judged.json").read_text(encoding="utf-8"))
    assert recorded["judgments"]["cost_usd"] == pytest.approx(0.00015)


def test_a_judged_comparison_is_not_written_again(judge_answers, experiment, capsys):
    judge_answers("first", "--experiment", str(experiment))
    before = (experiment / "judged.json").read_text(encoding="utf-8")
    judge_answers("first", "--experiment", str(experiment))
    assert "The same as recorded" in capsys.readouterr().out
    # Another answer with the same outcome is another result.
    path = Path("data/experiments/agent/predictions.jsonl")
    path.write_text(path.read_text().replace("not stated", "missing"), encoding="utf-8")
    with pytest.raises(SystemExit, match="NOT what is recorded"):
        judge_answers("first", "--experiment", str(experiment))
    assert (experiment / "judged.json").read_text(encoding="utf-8") == before


def test_every_flow_needs_an_answer_to_every_question(judge_answers, experiment):
    path = Path("data/experiments/flow/predictions.jsonl")
    path.write_text(path.read_text().replace('"trees"', '"shrubs"'), encoding="utf-8")
    with pytest.raises(SystemExit, match="1 of 3 questions have no answer in flow"):
        judge_answers("first", "--experiment", str(experiment))
    assert judge_answers.asked == []


def test_the_script_judges_either_answers_or_an_experiment(
    judge_answers, experiment, capsys
):
    for arguments in ([], ["mine", "--experiment", str(experiment)]):
        with pytest.raises(SystemExit):
            judge_answers("first", *arguments)
        assert "either the names of answers, or --experiment" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="config.json not found"):
        judge_answers("first", "--experiment", str(experiment.parent / "none"))
    # An experiment, but one that compares nothing.
    (experiment / "config.json").write_text('{"split": "train"}', encoding="utf-8")
    with pytest.raises(SystemExit, match="does not compare the agent"):
        judge_answers("first", "--experiment", str(experiment))
    assert judge_answers.asked == []

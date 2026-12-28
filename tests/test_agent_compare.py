import json
import runpy
import sys
from pathlib import Path

import pytest

from evidencerag import answer_scoring as scoring
from evidencerag import samples
from evidencerag.agent import compare
from evidencerag.agent.open_papers import OUTSIDE_SAMPLE, open_papers

ROOT = Path(__file__).resolve().parents[1]
# Three paragraphs of the made-up papers (conftest.py).
UNITS = {
    "a:s00:p000": "The seed lexicon has fifteen words.",
    "a:s00:p001": "The corpus is web text.",
    "b:s00:p000": "The parser reads trees.",
}
FIRST, SECOND, TREES = UNITS


def question(name: str, paper_id: str, *cited: str, **given) -> dict:
    """A question that one annotator answered, as in the processed annotations."""
    answer = {
        "unanswerable": False,
        "extractive_spans": [],
        "yes_no": None,
        "free_form_answer": "",
        "evidence": [{"text": UNITS[i]} for i in cited],
        "evidence_paragraph_ids": list(cited),
    }
    return {
        "question_id": name,
        "paper_id": paper_id,
        "question": f"What about {name}?",
        "answers": [answer | given],
    }


QUESTIONS = [
    question("size", "a", FIRST, extractive_spans=["fifteen words"]),
    question("corpus", "a", SECOND, extractive_spans=["web text"]),
    question("trees", "b", TREES, yes_no=True),
    question("missing", "b", unanswerable=True),
]


def run(name: str, answer: str = "", *cited: str, found: tuple = ()) -> dict:
    """What is kept of the agent's answer to a question. Without one, it declined."""
    return {
        "question_id": name,
        "answer": answer,
        "evidence": list(cited),
        "found": [*cited, *found],
        "requests": 3,
        "cost_usd": 0.002,
    }


# The agent is right twice. The third time it cites nothing, and it declines the last one.
RUNS = [
    run("missing"),
    run("trees", "Yes", found=(TREES,)),
    run("corpus", "web text", SECOND),
    run("size", "fifteen words", FIRST),
]


def agent() -> list[dict]:
    units = {name: {"text": text} for name, text in UNITS.items()}
    return compare.scored(RUNS, QUESTIONS, units)


def fixed(
    name: str, paper_id: str, answer_f1: float, evidence_f1: float, millions: int = 1
) -> dict:
    """What is stored of the fixed flow's answer to a question."""
    usage = {
        "input_tokens": millions * 1_000_000,
        "output_tokens": 0,
        "thinking_tokens": 0,
        "service_tier": "batch",
    }
    return {
        "question_id": name,
        "paper_id": paper_id,
        "group": "answerable",
        "evidence_in_context": True,
        "refused": False,
        "answer": "made up",
        "evidence": [],
        "answer_type": "extractive",
        "scores": {"answer_f1": answer_f1, "evidence_f1": evidence_f1},
        "generation": {
            "outcome": "answered",
            "model": "claude-haiku-5-5",
            "via": "batch",
            "usage": usage,
        },
    }


# In another order than the agent's, and with a question that it was not asked. That one
# was longer.
FIXED = [
    fixed("missing", "b", 0.0, 0.0),
    fixed("other", "c", 1.0, 1.0, millions=9),
    fixed("size", "a", 0.5, 1.0),
    fixed("trees", "b", 1.0, 1.0),
    fixed("corpus", "a", 0.0, 1.0),
]


def test_an_answer_is_scored_as_the_fixed_flows_are():
    records = agent()
    assert [record["question_id"] for record in records] == [
        "size",
        "corpus",
        "trees",
        "missing",
    ]
    assert [tuple(record["scores"].values()) for record in records] == [
        (1.0, 1.0),
        (1.0, 1.0),
        (1.0, 0.0),
        (1.0, 1.0),
    ]
    assert [record["group"] for record in records[2:]] == ["answerable", "unanswerable"]
    assert [record["refused"] for record in records] == [False, False, False, True]


def test_the_evidence_counts_as_found_even_if_it_is_not_cited():
    # No paragraph states the last answer, so there is nothing to find.
    assert [record["evidence_in_context"] for record in agent()] == [
        True,
        True,
        True,
        None,
    ]
    assert compare.evidence_given(agent()) == {"questions": 3, "given": 3}


def test_the_same_questions_are_compared():
    found = compare.against(agent(), FIXED, samples=50, seed=0)["metrics"]
    # Without "other": (0.5 + 0 + 1 + 0) / 4 and (1 + 1 + 1 + 0) / 4.
    assert found["answer_f1"]["fixed_flow"] == pytest.approx(0.375)
    assert found["evidence_f1"]["fixed_flow"] == pytest.approx(0.75)


def test_a_difference_is_the_agents_score_minus_the_other():
    found = compare.against(agent(), FIXED, samples=50, seed=0)
    assert found["metrics"]["answer_f1"]["difference"] == pytest.approx(1 - 0.375)
    assert found["metrics"]["evidence_f1"]["difference"] == pytest.approx(0.0)
    assert found["answer_f1_changes"] == {"higher": 3, "lower": 0, "same": 1}


@pytest.mark.parametrize(
    ("ci95", "says"),
    [
        ([0.01, 0.12], "better"),
        ([-0.12, -0.01], "worse"),
        ([-0.05, 0.07], "not clear"),
        ([0.0, 0.07], "not clear"),
        ([-0.07, 0.0], "not clear"),
    ],
)
def test_only_an_interval_without_zero_says_which_is_better(ci95, says):
    assert compare.outcome(ci95) == says


def test_the_fixed_flow_is_priced_without_the_discount_for_batches():
    # A million tokens cost $0.10, and $0.05 in a batch.
    found = compare.against(agent(), FIXED, samples=50, seed=0)
    assert found["cost_usd_per_question"] == pytest.approx(0.10)


# Whether each answer is correct: the agent's, and that of the fixed flow, which was asked
# one question more. Only the agent is right about two of them, and only the fixed flow
# about one.
AGENT = {"a1": True, "a2": True, "a3": False, "b1": True, "b2": False}
FLOW = {"a1": True, "a2": False, "a3": True, "b1": False, "b2": False, "c1": True}
PAPERS = {"a1": "a", "a2": "a", "a3": "a", "b1": "b", "b2": "b"}


def test_only_the_questions_that_the_two_differ_on_count():
    found = compare.judged(AGENT, FLOW, PAPERS, samples=50, seed=0)
    assert (found["improved"], found["regressed"]) == (2, 1)
    assert found["correct"] == pytest.approx(2 / 5)
    assert found["difference"] == pytest.approx(3 / 5 - 2 / 5)
    # The other way round, what was better is now worse.
    flow = {name: FLOW[name] for name in PAPERS}
    turned = compare.judged(flow, AGENT, PAPERS, samples=50, seed=0)
    assert (turned["improved"], turned["regressed"]) == (1, 2)
    assert turned["difference"] == pytest.approx(-1 / 5)


def test_judgments_get_the_same_interval_as_other_scores():
    def records(correct: dict[str, bool]) -> list[dict]:
        return [
            {
                "question_id": name,
                "paper_id": PAPERS[name],
                "scores": {"answer_f1": float(correct[name]), "evidence_f1": 0.0},
                "refused": False,
            }
            for name in PAPERS
        ]

    found = compare.judged(AGENT, FLOW, PAPERS, samples=50, seed=0)
    as_scores = scoring.compare(records(AGENT), records(FLOW), samples=50, seed=0)
    metric = as_scores["metrics"]["answer_f1"]
    assert found["ci95"] == pytest.approx(metric["ci95"])
    assert found["difference"] == pytest.approx(metric["difference"])
    assert found["outcome"] == compare.outcome(metric["ci95"])


@pytest.fixture
def compare_agent(monkeypatch, tmp_path, made_up_corpus):
    """Runs the script on these answers, and has the folder of the experiment."""
    monkeypatch.chdir(tmp_path)

    def write(path: str, *lines: dict) -> None:
        place = tmp_path / path
        place.parent.mkdir(parents=True, exist_ok=True)
        text = "".join(json.dumps(line) + "\n" for line in lines)
        place.write_text(text, encoding="utf-8")

    bootstrap = {"samples": 50, "seed": 0}
    write("corpus-train.jsonl", *made_up_corpus["train"])
    write("annotations-train.jsonl", *QUESTIONS)
    kept = {"began": "2026-12-28T03:00:00+00:00", "version": {"model": "m"}}
    write("data/agent-runs/test.json", kept | {"runs": RUNS})
    sample = {key: "made up" for key in ("description", "seed", "method", "questions")}
    papers = {"split": "train", "papers": 2, "paper_ids": ["a", "b"]}
    write("experiments/samples/two.json", sample | papers)
    # The fixed flow's experiment, with its record and its stored answers.
    write("data/experiments/flow/predictions.jsonl", *FIXED)
    write("experiments/flow/config.json", {"split": "train", "bootstrap": bootstrap})
    results = scoring.summarise(FIXED, 50, 0, split="train")
    generation = compare.claude.summarise_generation([r["generation"] for r in FIXED])
    named = {"experiment": "flow", "split": "train", "generation": generation}
    write("experiments/flow/results.json", named | results)
    config = {
        "description": "made up",
        "prediction": "made up",
        "split": "train",
        "sample": "two",
        "answers": "test",
        "compare_with": ["flow"],
        "bootstrap": bootstrap,
    }
    write("experiments/agent/config.json", config)

    def start(*arguments: str) -> None:
        options = ["experiments/agent", "--processed", ".", *arguments]
        monkeypatch.setattr(sys, "argv", ["compare_agent.py", *options])
        runpy.run_path(str(ROOT / "scripts" / "compare_agent.py"), run_name="__main__")

    start.folder = tmp_path / "experiments/agent"
    return start


def test_the_script_records_scores_and_costs_but_no_answers(compare_agent, capsys):
    compare_agent()
    printed = capsys.readouterr().out
    assert "| agent | 100.0% | 75.0% | 3 of 3 | 1 | 0.00200 |" in printed
    assert "| flow | 37.5% | 75.0% | 4 of 4 | 0 | 0.10000 |" in printed
    text = (compare_agent.folder / "results.json").read_text(encoding="utf-8")
    results = json.loads(text)
    assert results["cost_usd"] == pytest.approx(0.008)
    assert results["requests_per_question"] == 3
    assert results["fixed_flow"]["flow"]["metrics"]["answer_f1"]["outcome"] == "better"
    assert "fifteen words" not in text
    about = json.loads((compare_agent.folder / "run.json").read_text(encoding="utf-8"))
    assert about["agent"] == {"model": "m"}


def test_a_record_can_be_checked_and_is_not_overwritten(compare_agent, capsys):
    compare_agent()
    compare_agent("--verify")
    assert "Identical to the recorded" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="a record is not overwritten"):
        compare_agent()


def test_the_script_wants_an_answer_to_every_question_of_the_sample(compare_agent):
    path = Path("data/agent-runs/test.json")
    kept = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(kept | {"runs": RUNS[1:]}), encoding="utf-8")
    with pytest.raises(SystemExit, match="1 of 4 questions have no answer yet"):
        compare_agent()
    assert not (compare_agent.folder / "results.json").exists()


def test_the_agent_was_not_improved_with_the_papers_it_is_compared_on():
    sample = samples.load("train-31-open-papers", ROOT / "experiments/samples")
    assert set(sample["paper_ids"]) == set(open_papers()) - OUTSIDE_SAMPLE

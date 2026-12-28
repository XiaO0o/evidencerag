import asyncio
import json
import random
import runpy
import sys
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import parse_qs
from uuid import uuid4

import pytest

# LangChain is an extra: without it, this file is skipped.
pytest.importorskip("langchain")

from langsmith.utils import get_env_var

from evidencerag.agent import judge, labels, tracing
from evidencerag.agent.tracing import NotOpen, NotTaken

ROOT = Path(__file__).resolve().parents[1]
NOW = "2026-12-27T22:00:00+00:00"
LATER = "2026-12-27T23:00:00+00:00"
# Where the traces of the agent's environment "local" are.
PLACE = str(uuid4())


def case(number: int, answer: str = "15 words", paper_id: str = "a") -> judge.Case:
    """What the judge is given for a question. Two of its annotators found an answer."""
    return (
        {"paper_id": paper_id, "question": f"What about {number}?"},
        {"answer": answer},
        {
            "answers": [
                {"answer": "fifteen words", "evidence": ["a:s00:p000"], "type": "free"},
                {"answer": "Unanswerable", "evidence": [], "type": "none"},
                {"answer": "It has 15.", "evidence": [], "type": "free"},
            ]
        },
    )


# How LangSmith's library is told to send traces: many in one body of JSON.
HOW_TO_SEND = {
    "use_multipart_endpoint": False,
    "size_limit": 100,
    "scale_up_nthreads_limit": 1,
    "scale_up_qsize_trigger": 1000,
    "scale_down_nempty_trigger": 4,
}


class StandInHandler(BaseHTTPRequestHandler):
    """LangSmith's traces, queues and feedback, as far as they are used here."""

    def do_GET(self):
        path, _, query = self.path.partition("?")
        asked = parse_qs(query)
        if path == "/info":
            self.give({"batch_ingest_config": HOW_TO_SEND})
        elif path == "/api/v1/agents/evidencerag":
            self.give({"id": "evidencerag"})
        elif path == "/api/v1/sessions/resolutions":
            assert asked["environment"] == ["LOCAL"], asked
            self.give({"session_id": PLACE})
        elif path == "/feedback":
            first = int(asked.get("offset", ["0"])[0])
            found = [
                one
                for one in self.server.feedback
                if one["run_id"] in asked["run"] and one["key"] in asked["key"]
            ]
            self.give(found[first : first + int(asked["limit"][0])])
        else:
            self.give({}, 404)

    def do_POST(self):
        sent = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if self.path == "/runs/batch":
            # A trace is sent when it begins, and what is new in it when it ends.
            for one in sent.get("post", []) + sent.get("patch", []):
                known = self.server.traces.setdefault(one["id"], {})
                known |= {k: v for k, v in one.items() if v is not None}
            self.give({})
        elif self.path == "/api/v2/runs/query":
            assert sent["project_ids"] == [PLACE], sent
            # New traces are not there at once. `shows` says how many are, each time.
            some = self.server.shows.pop(0) if self.server.shows else None
            ids = [one for one in self.server.traces if one in sent["ids"]][:some]
            self.give({"items": [{"id": one} for one in ids]})
        elif self.path == "/feedback-configs":
            self.server.configs.append(sent)
            self.give(sent | {"tenant_id": str(uuid4()), "modified_at": NOW})
        elif self.path == "/annotation-queues":
            now = {"created_at": NOW, "updated_at": NOW, "tenant_id": str(uuid4())}
            self.server.queues[sent["id"]] = sent | {"items": []}
            self.give(sent | now)
        elif self.path.endswith("/items"):
            queue = self.server.queues[self.path.split("/")[-2]]
            queue["items"] += sent["items"]
            self.give({"items": sent["items"]})
        else:
            self.give({}, 404)

    def give(self, value, code: int = 200):
        body = json.dumps(value).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        """Nothing: the test shows what goes wrong."""


@pytest.fixture(autouse=True)
def open_papers(monkeypatch):
    """Of the made-up papers, only a is open."""
    monkeypatch.setattr(tracing, "open_papers", lambda: {"a": "CC BY"})


@pytest.fixture
def langsmith(monkeypatch):
    """The stand-in, running on this computer."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), StandInHandler)
    server.traces, server.configs, server.queues, server.feedback = {}, [], {}, []
    server.shows, server.waited = [], 0
    Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    monkeypatch.setenv("LANGSMITH_ENDPOINT", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2-made-up")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    get_env_var.cache_clear()
    tracing.client.cache_clear()

    async def no_wait(seconds: float) -> None:
        server.waited += seconds

    monkeypatch.setattr(labels.asyncio, "sleep", no_wait)
    yield server
    if tracing.client.cache_info().currsize:
        tracing.client().close()
    tracing.client.cache_clear()
    server.shutdown()
    server.server_close()
    monkeypatch.undo()
    get_env_var.cache_clear()


def feedback(
    run_id: str, score: float | None, key: str = labels.KEY, at: str = NOW
) -> dict:
    """A score that LangSmith has for a trace, as it is sent back."""
    return {
        "id": str(uuid4()),
        "run_id": run_id,
        "trace_id": run_id,
        "key": key,
        "score": score,
        "created_at": NOW,
        "modified_at": at,
    }


# Four answers that share no word with the annotators', and four that share some.
LOW = ["no", "none", "fifty", "a lot"]
HIGH = ["fifteen", "fifteen of them", "many words", "words or so"]
EIGHT = {f"q{number}": case(number, given) for number, given in enumerate(LOW + HIGH)}


@pytest.mark.parametrize("seed", range(5))
def test_as_many_low_scores_are_drawn_as_high_ones(seed):
    drawn = labels.draw(EIGHT, per_half=2, seed=seed)
    assert len(set(drawn)) == 4
    assert sum(EIGHT[name][1]["answer"] in LOW for name in drawn) == 2


def test_the_draw_can_be_repeated():
    drawn = labels.draw(EIGHT, per_half=2, seed=0)
    mixed = random.Random(1).sample(list(EIGHT), len(EIGHT))
    assert labels.draw({name: EIGHT[name] for name in mixed}, 2, seed=0) == drawn
    assert any(labels.draw(EIGHT, 2, seed) != drawn for seed in range(1, 5))


def test_the_place_in_the_queue_does_not_give_the_half_away():
    halves = [
        [EIGHT[name][1]["answer"] in LOW for name in labels.draw(EIGHT, 2, seed)]
        for seed in range(5)
    ]
    assert any(half != [True, True, False, False] for half in halves)


def test_the_person_is_shown_what_the_judge_is_given(langsmith):
    labels.send([case(1, "15 words")])
    [shown] = langsmith.traces.values()
    assert shown["address"].endswith("/environments/local")
    assert shown["inputs"] == {
        "question": "What about 1?",
        "annotators": ["fifteen words", "It has 15."],
    }
    assert shown["outputs"] == {"answer to check": "15 words"}


def test_nothing_is_sent_if_one_of_the_papers_is_not_open(langsmith):
    with pytest.raises(NotOpen):
        labels.send([case(1), case(2, paper_id="c")])
    assert langsmith.traces == {}


def test_a_label_says_correct_or_not_correct(langsmith):
    labels.define_label()
    [config] = langsmith.configs
    assert config["feedback_key"] == "human_correct"
    assert config["feedback_config"] == {
        "type": "categorical",
        "categories": [
            {"value": 1, "label": "correct"},
            {"value": 0, "label": "not correct"},
        ],
    }


@pytest.fixture
def queue(langsmith):
    """The queue that is made for two answers."""
    sent = labels.send([case(1), case(2)])
    made = asyncio.run(labels.make_queue("to label", sent))
    return langsmith.queues[made] | {"sent": sent}


def test_the_queue_asks_for_the_label_and_shows_the_rule_of_the_judge(langsmith, queue):
    # What a label can be was said before.
    assert [config["feedback_key"] for config in langsmith.configs] == [labels.KEY]
    [item] = queue["rubric_items"]
    assert (item["feedback_key"], item["is_required"]) == ("human_correct", True)
    assert queue["rubric_instructions"] == judge.RULE


def test_the_queue_has_the_answers_in_the_order_they_were_drawn(langsmith, queue):
    assert [one["run_id"] for one in queue["items"]] == list(langsmith.traces)
    for item, one in zip(queue["items"], queue["sent"], strict=True):
        assert (item["item_type"], item["project_id"]) == ("RUN", PLACE)
        assert datetime.fromisoformat(item["start_time"]) == one["start_time"]


def test_the_queue_is_made_when_langsmith_has_the_answers(langsmith):
    # First none of the two, and then one of them.
    langsmith.shows = [0, 0, 1]
    asyncio.run(labels.make_queue("to label", labels.send([case(1), case(2)])))
    assert (langsmith.waited, len(langsmith.queues)) == (15, 1)


def test_no_queue_is_made_if_the_answers_do_not_arrive(langsmith):
    langsmith.shows = [0] * 100
    sent = labels.send([case(1)])
    with pytest.raises(NotTaken, match="two minutes"):
        asyncio.run(labels.make_queue("to label", sent))
    assert (langsmith.waited, langsmith.queues) == (120, {})


def test_the_labels_are_read_by_question(langsmith):
    traces = {str(uuid4()): name for name in ("q1", "q2", "q3")}
    first, second, third = traces
    langsmith.feedback = [
        # The first answer was labelled twice. LangSmith has the newest on top.
        feedback(first, 0, at=LATER),
        feedback(first, 1),
        feedback(second, 1),
        # Other scores: that of a judge, and the label of another answer.
        feedback(second, 0, key="correct", at=LATER),
        feedback(str(uuid4()), 1),
        # A form that was left empty.
        feedback(third, None),
    ]
    assert labels.read_labels(traces) == {"q1": False, "q2": True}


@pytest.fixture
def label_answers(langsmith, monkeypatch, tmp_path):
    """Runs scripts/label_answers.py on 24 made-up answers of the agent.

    Two more need no judge: one has the annotator's words, and one was declined.
    """
    given = {f"q{number:02}": f"{number} words" for number in range(24)}
    given |= {"same": "fifteen words", "declined": ""}
    nothing = {"unanswerable": False, "yes_no": None, "free_form_answer": ""}
    found = nothing | {"extractive_spans": ["fifteen words"], "evidence": []}
    questions = [
        {
            "question_id": name,
            "paper_id": "a",
            "question": f"What about {name}?",
            "answers": [found],
        }
        for name in given
    ]
    lines = "".join(json.dumps(question) + "\n" for question in questions)
    (tmp_path / "annotations-train.jsonl").write_text(lines, encoding="utf-8")
    kept = [{"question_id": name, "answer": answer} for name, answer in given.items()]
    (tmp_path / "data/agent-runs").mkdir(parents=True)
    path = tmp_path / "data/agent-runs/mine.json"
    path.write_text(json.dumps({"runs": kept}), encoding="utf-8")
    # Not in the repository: there, the script would read the real .env.
    monkeypatch.chdir(tmp_path)

    def start(*arguments: str):
        options = ["label_answers.py", "mine", *arguments, "--processed", "."]
        monkeypatch.setattr(sys, "argv", options)
        runpy.run_path(str(ROOT / "scripts" / "label_answers.py"), run_name="__main__")

    return start


def test_the_script_puts_twenty_answers_into_a_queue(langsmith, label_answers, capsys):
    label_answers()
    [queue] = langsmith.queues.values()
    assert (queue["name"], len(queue["items"])) == ("mine, to label", 20)
    asked = [one["inputs"]["question"] for one in langsmith.traces.values()]
    assert len(set(asked)) == 20
    assert not {"What about same?", "What about declined?"} & set(asked)
    assert "'mine, to label'" in capsys.readouterr().out


def test_the_script_makes_no_second_queue(langsmith, label_answers):
    label_answers()
    with pytest.raises(SystemExit, match="already"):
        label_answers()
    assert len(langsmith.queues) == 1


def test_the_script_saves_the_labels_when_all_are_there(
    langsmith, label_answers, tmp_path, capsys
):
    label_answers()
    [*most, last] = langsmith.traces
    langsmith.feedback = [feedback(run_id, 1) for run_id in most]
    path = tmp_path / "judge" / "labels.json"
    with pytest.raises(SystemExit, match="1 of 20 answers have no label yet"):
        label_answers("--save", str(path))
    assert not path.exists()

    langsmith.feedback.append(feedback(last, 0))
    label_answers("--save", str(path))
    assert "19 of 20 are labelled correct" in capsys.readouterr().out
    content = json.loads(path.read_text(encoding="utf-8"))
    wrong = langsmith.traces[last]["inputs"]["question"]
    assert [f"What about {k}?" for k, v in content["labels"].items() if not v] == [
        wrong
    ]
    assert content["drawn"] == {"from": 24, "per_half": 10, "seed": 0}
    # The file goes into Git, so it has nothing that could be from a paper.
    assert "What about" not in path.read_text(encoding="utf-8")
    assert "words" not in json.dumps(content["labels"] | content["drawn"])

    with pytest.raises(SystemExit, match="not overwritten"):
        label_answers("--save", str(path))


def test_the_script_has_no_labels_to_save_without_a_queue(label_answers, tmp_path):
    with pytest.raises(SystemExit, match="no queue"):
        label_answers("--save", str(tmp_path / "labels.json"))

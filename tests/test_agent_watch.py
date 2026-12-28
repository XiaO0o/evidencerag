import asyncio
import json
import operator
import re
import runpy
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import parse_qs
from uuid import uuid4

import pytest

# LangChain is an extra: without it, this file is skipped.
pytest.importorskip("langchain")

from langchain.messages import AIMessage
from langchain_anthropic import ChatAnthropic
from langchain_core.outputs import ChatGeneration, ChatResult
from langsmith import trace
from langsmith.utils import get_env_var

from evidencerag.agent import labels, tracing, usable, watch
from evidencerag.agent.build import build_agent
from evidencerag.agent.run import MODEL, ask_agent
from evidencerag.claude_answers import OUTCOMES
from evidencerag.retrieval import search_bm25

ROOT = Path(__file__).resolve().parents[1]
QUESTION = "How many words?"
# Every way in which a question can end.
ENDS = {*OUTCOMES, "too_many_rounds", "over_budget", "not_approved"}
CAN_BE_USED = {"answered", "declined"}


def score(outputs: dict | None) -> dict:
    """What the evaluator says of a trace with these outputs."""
    return usable.perform_eval({"outputs": outputs})


@pytest.mark.parametrize("outcome", sorted(CAN_BE_USED))
def test_an_answer_that_can_be_used_scores_one(outcome):
    assert score({"answer": "fifteen words", "outcome": outcome}) == {"usable": 1}


@pytest.mark.parametrize("outcome", sorted(ENDS - CAN_BE_USED - {"not_approved"}))
def test_an_answer_that_cannot_be_used_scores_zero(outcome):
    assert score({"answer": "fifteen words", "outcome": outcome}) == {"usable": 0}


@pytest.mark.parametrize("run", [{}, {"outputs": None}, {"outputs": {}}])
def test_a_question_that_failed_scores_zero(run):
    assert usable.perform_eval(run) == {"usable": 0}


def test_a_question_that_was_not_approved_has_no_score():
    assert score({"outcome": "not_approved"}) == {}


# How LangSmith's library is told to send traces: many in one body of JSON.
HOW_TO_SEND = {
    "use_multipart_endpoint": False,
    "size_limit": 100,
    "scale_up_nthreads_limit": 1,
    "scale_up_qsize_trigger": 1000,
    "scale_down_nempty_trigger": 4,
}


def run_alone(code: str, record: dict) -> dict:
    """What an evaluator says of a record. As in LangSmith, it has only Python itself."""
    code += "\nimport json, sys\nprint(json.dumps(perform_eval(json.load(sys.stdin))))"
    done = subprocess.run(
        [sys.executable, "-I", "-S", "-c", code],
        input=json.dumps(record),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(done.stdout)


def chosen(rule: dict, record: dict) -> bool:
    """Whether the filter of a rule lets this record through.

    LangSmith's filters look like calls of functions. Those used here are "and" and "eq".
    """
    words = {
        "every": lambda *conditions: all(conditions),
        "eq": operator.eq,
        "true": True,
        "false": False,
        "is_root": not record.get("parent_run_id"),
        "name": record["name"],
    }
    return eval(rule["filter"].replace("and(", "every("), {"__builtins__": {}}, words)


COMPARE = {
    "lt": operator.lt,
    "lte": operator.le,
    "gt": operator.gt,
    "gte": operator.ge,
}


def as_ntfy_shows_it(request: dict, fields: dict) -> dict:
    """The message that ntfy.sh makes of such a request.

    LangSmith adds its own fields to the body. With X-Template, ntfy puts them in place of
    their names in the title and the message.
    """
    body = json.loads(request["body"]) | fields
    headers = json.loads(request["headers"])
    assert headers["X-Template"] == "yes"
    title, text = (
        re.sub(r"{{\.(\w+)}}", lambda name: str(body[name[1]]), headers[which])
        for which in ("X-Title", "X-Message")
    )
    return {"to": request["url"], "title": title, "text": text}


class StandInHandler(BaseHTTPRequestHandler):
    """LangSmith's evaluators, rules, alerts and traces, as far as they are used here."""

    def do_GET(self):
        path, _, query = self.path.partition("?")
        asked = {name: value for name, [value] in parse_qs(query).items()}
        if path == "/info":
            self.give({"batch_ingest_config": HOW_TO_SEND})
        elif path == "/api/v1/agents/evidencerag":
            self.give({"id": "evidencerag"}, self.server.status)
        elif path == "/api/v1/sessions/resolutions":
            # Where the traces of an environment are. Here its name is also the ID.
            self.give({"session_id": asked["environment"].lower()})
        elif path == "/api/v1/platform/evaluators":
            # A page has one of them.
            place = int(asked.get("offset", 0))
            found = [
                one
                for one in self.server.evaluators.values()
                if asked["name_contains"] in one["name"]
            ]
            self.give({"evaluators": found[place : place + 1], "total": len(found)})
        elif path == "/api/v1/runs/rules":
            fits = [
                rule
                for rule in self.server.rules
                if all(rule[name] == value for name, value in asked.items())
            ]
            self.give(fits)
        elif path == "/api/v1/platform/alerts":
            here = self.server.alerts[asked["session_id"]].values()
            name = asked["name_contains"]
            self.give({"items": [one for one in here if name in one["rule"]["name"]]})
        else:
            self.give({}, 404)

    def do_POST(self):
        sent = self.sent()
        if self.path == "/runs/batch":
            # A record is sent when it begins, and what is new in it when it ends.
            for one in sent.get("post", []) + sent.get("patch", []):
                known = self.server.records.setdefault(one["id"], {})
                known |= {k: v for k, v in one.items() if v is not None}
            self.give({})
        elif self.path == "/api/v1/platform/evaluators":
            self.give({"evaluator": self.server.add_evaluator(**sent)}, 201)
        elif self.path == "/api/v1/runs/rules":
            self.server.rules.append(sent)
            self.give(sent)
        elif self.path.startswith("/api/v1/platform/alerts/"):
            self.give(self.server.add_alert(self.path.split("/")[-1], sent), 201)
        else:
            self.give({}, 404)

    def do_PATCH(self):
        *_, kind, session_id, its_id = self.path.split("/")
        sent = self.sent()
        if kind == "alerts":
            assert sent["rule"]["id"] == its_id
            self.server.alerts[session_id][its_id] = sent
            self.give(sent)
        else:
            self.server.evaluators[its_id] |= sent
            self.give({"evaluator": self.server.evaluators[its_id]})

    def sent(self) -> dict:
        return json.loads(self.rfile.read(int(self.headers["content-length"])))

    def give(self, value, status: int = 200):
        body = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        """Nothing: the test shows what goes wrong."""


class StandIn(ThreadingHTTPServer):
    """LangSmith on this computer. Unlike the real one, it scores only when it is told to."""

    def __init__(self):
        super().__init__(("127.0.0.1", 0), StandInHandler)
        self.evaluators, self.rules, self.records = {}, [], {}
        # The alerts of each environment, by their ID.
        self.alerts = defaultdict(dict)
        self.status = 200

    def add_evaluator(self, name: str, **what) -> dict:
        one = {"id": str(uuid4()), "name": name} | what
        self.evaluators[one["id"]] = one
        return one

    def add_alert(self, session_id: str, alert: dict) -> dict:
        alert["rule"]["id"] = str(uuid4())
        self.alerts[session_id][alert["rule"]["id"]] = alert
        return alert

    def messages(self, scores: list[int]) -> list[dict]:
        """What the alerts of "local" send if these are the scores of the last while."""
        mean = sum(scores) / len(scores)
        sent = []
        for alert in self.alerts["local"].values():
            rule = alert["rule"]
            assert (rule["attribute"], rule["aggregation"]) == ("feedback_score", "avg")
            assert rule["filter"] == 'eq(feedback_key, "usable")'
            if COMPARE[rule["operator"]](mean, rule["threshold"]):
                fields = {
                    "alert_rule_name": rule["name"],
                    "triggered_metric_value": mean,
                    "triggered_threshold": rule["threshold"],
                    "runs_url": "https://langsmith/traces",
                }
                sent += [
                    as_ntfy_shows_it(json.loads(action["config"]), fields)
                    for action in alert["actions"]
                ]
        return sent

    def scores(self) -> list[dict]:
        """What the evaluators say of the records that the rules choose, in order."""
        tracing.client().flush(timeout=10)
        given = []
        for record in sorted(self.records.values(), key=lambda r: r["dotted_order"]):
            for rule in self.rules:
                here = record["address"].endswith("/" + rule["session_id"])
                if here and chosen(rule, record):
                    code = self.evaluators[rule["evaluator_id"]]["code_evaluator"]
                    given.append(run_alone(code["code"], record))
        return given


@pytest.fixture
def langsmith(monkeypatch):
    server = StandIn()
    Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    monkeypatch.setenv("LANGSMITH_ENDPOINT", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2-made-up")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    # Of the made-up papers, only a is open.
    monkeypatch.setattr(tracing, "open_papers", lambda: {"a": "CC BY"})
    get_env_var.cache_clear()
    tracing.client.cache_clear()
    yield server
    if tracing.client.cache_info().currsize:
        tracing.client().close()
    tracing.client.cache_clear()
    server.shutdown()
    server.server_close()
    monkeypatch.undo()
    get_env_var.cache_clear()


def set_up(environment: str = "local", since: datetime | None = None) -> bool:
    return asyncio.run(watch.score_traces(environment, since))


@pytest.fixture
def ask(made_up_papers):
    """Asks the agent about paper a, on Claude's chat model, but it gives this reply."""

    def run(answer: str, evidence: list[str], insufficient_evidence: bool = False):
        said = {
            "insufficient_evidence": insufficient_evidence,
            "evidence": evidence,
            "answer": answer,
        }
        reply = AIMessage(
            json.dumps(said),
            response_metadata={"model_name": MODEL, "stop_reason": "end_turn"},
            usage_metadata={"input_tokens": 9, "output_tokens": 9, "total_tokens": 18},
        )

        class Claude(ChatAnthropic):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                return ChatResult(generations=[ChatGeneration(message=reply)])

        model = Claude(model=MODEL, api_key="sk-ant-made-up")
        agent = build_agent(model, made_up_papers, search_bm25)
        ask_agent(agent, made_up_papers, "a", QUESTION, trace_to="local")

    return run


def test_only_the_first_record_of_a_question_is_scored(langsmith, ask):
    set_up()
    # Nothing was searched, so the agent has seen no paragraph that it could cite.
    ask("fifteen words", [])
    ask("", [], insufficient_evidence=True)
    # Each trace has more records than that: at least the request to the model.
    assert langsmith.scores() == [{"usable": 0}, {"usable": 1}]
    assert len(langsmith.records) > 2


def test_a_record_below_the_first_one_is_not_scored_whatever_its_name(langsmith):
    set_up()
    with tracing.traced("local", "a", "1", QUESTION) as outputs, trace("ask_agent"):
        outputs["outcome"] = "answered"
    assert langsmith.scores() == [{"usable": 1}]


def test_a_question_that_fails_on_the_way_is_scored_too(langsmith):
    set_up()
    with pytest.raises(OSError), tracing.traced("local", "a", "1", QUESTION):
        raise OSError("no connection")
    assert langsmith.scores() == [{"usable": 0}]


def test_an_answer_that_a_person_labels_is_not_scored(langsmith):
    set_up()
    case = ({"paper_id": "a", "question": QUESTION}, {"answer": "15"}, {"answers": []})
    labels.send([case])
    assert (langsmith.scores(), len(langsmith.records)) == ([], 1)


def test_each_environment_has_a_rule_of_its_own(langsmith):
    set_up("local")
    with tracing.traced("production", "a", "1", QUESTION) as outputs:
        outputs["outcome"] = "answered"
    assert langsmith.scores() == []
    set_up("production")
    assert langsmith.scores() == [{"usable": 1}]
    # Both use the same evaluator.
    assert len(langsmith.evaluators) == 1


def test_the_evaluator_is_the_file_and_nothing_else(langsmith):
    set_up()
    [evaluator] = langsmith.evaluators.values()
    code = (ROOT / "src/evidencerag/agent/usable.py").read_text(encoding="utf-8")
    assert evaluator == {
        "id": evaluator["id"],
        "name": "usable",
        "type": "code",
        "code_evaluator": {"code": code, "language": "python"},
    }


def test_every_trace_is_scored_and_none_is_kept_for_longer(langsmith):
    set_up()
    [rule] = langsmith.rules
    [evaluator_id] = langsmith.evaluators
    assert rule == {
        "display_name": "usable, local",
        "session_id": "local",
        "evaluator_id": evaluator_id,
        "filter": watch.SCORED,
        "sampling_rate": 1,
        "extend_evaluator_trace_retention": False,
        "backfill_from": None,
    }


def test_old_traces_are_scored_if_that_is_asked_for(langsmith):
    since = datetime.fromisoformat("2026-12-27T00:00:00-05:00")
    assert set_up("production", since)
    assert langsmith.rules[0]["backfill_from"] == "2026-12-27T00:00:00-05:00"


def test_a_second_time_only_the_code_is_brought_up_to_date(langsmith, monkeypatch):
    assert set_up()
    [evaluator] = langsmith.evaluators.values()
    evaluator["code_evaluator"] = {"code": "an old version", "language": "python"}
    assert not set_up()
    assert (len(langsmith.evaluators), len(langsmith.rules)) == (1, 1)
    assert "def perform_eval" in evaluator["code_evaluator"]["code"]


def test_others_in_the_workspace_are_left_alone(langsmith):
    other = langsmith.add_evaluator("usable, but not ours", code_evaluator={})
    langsmith.rules.append({"session_id": "local", "evaluator_id": other["id"]})
    assert set_up()
    assert other["code_evaluator"] == {}
    assert [rule["evaluator_id"] == other["id"] for rule in langsmith.rules] == [
        True,
        False,
    ]


def notify(
    address: str = "https://ntfy.sh/made-up", environment: str = "local"
) -> bool:
    return asyncio.run(watch.send_alerts(environment, address))


@pytest.mark.parametrize(
    ("good", "bad", "messages"),
    # As many as in the comparison with the fixed flow come last: 96 of 100 were good.
    [(1, 0, 0), (0, 1, 1), (8, 1, 1), (9, 1, 0), (8, 2, 1), (96, 4, 0), (89, 11, 1)],
)
def test_a_message_is_sent_if_more_than_a_tenth_is_bad(langsmith, good, bad, messages):
    notify()
    assert len(langsmith.messages([1] * good + [0] * bad)) == messages


def test_the_scores_of_the_last_hour_count(langsmith):
    notify()
    [alert] = langsmith.alerts["local"].values()
    assert alert["rule"]["window_minutes"] == 60


def test_the_message_says_how_bad_it_is_and_where_to_look(langsmith):
    notify("https://ntfy.sh/made-up")
    assert langsmith.messages([1, 0, 0, 0]) == [
        {
            "to": "https://ntfy.sh/made-up",
            "title": "Unusable answers, local",
            "text": (
                "Mean score 0.25, and the limit is 0.9. "
                "The traces: https://langsmith/traces"
            ),
        }
    ]


def test_the_alert_has_all_that_langsmith_asks_for(langsmith):
    notify(environment="production")
    [alert] = langsmith.alerts["production"].values()
    [action] = alert["actions"]
    assert alert["rule"] == watch.TOO_LOW | {
        "id": alert["rule"]["id"],
        "name": "Unusable answers, production",
        "description": "Too few questions got an answer that can be used.",
        "type": "threshold",
        "attribute": "feedback_score",
        "filter": 'eq(feedback_key, "usable")',
    }
    assert action["target"] == "webhook"
    # All four are needed, and each of them has to be text.
    config = json.loads(action["config"])
    assert set(config) == {"url", "headers", "body", "project_name"}
    assert {type(value) for value in config.values()} == {str}
    assert config["project_name"] == "evidencerag, production"


def test_a_second_time_the_alert_gets_the_new_address(langsmith):
    assert notify("https://ntfy.sh/first")
    assert not notify("https://ntfy.sh/second")
    [message] = langsmith.messages([0])
    assert message["to"] == "https://ntfy.sh/second"


def test_other_alerts_are_left_alone(langsmith):
    name = "Unusable answers, local, but not ours"
    other = langsmith.add_alert("local", {"rule": {"name": name}})
    assert notify()
    assert other in langsmith.alerts["local"].values()
    assert len(langsmith.alerts["local"]) == 2


@pytest.fixture
def run_script(langsmith, monkeypatch, tmp_path, capsys):
    """Runs scripts/watch_agent.py, and gives back what it says."""
    # There is no .env in this folder.
    monkeypatch.chdir(tmp_path)

    def run(*arguments: str) -> str:
        script = str(ROOT / "scripts/watch_agent.py")
        monkeypatch.setattr(sys, "argv", [script, *arguments])
        runpy.run_path(script, run_name="__main__")
        return capsys.readouterr().out

    return run


def test_the_script_says_what_it_has_set_up(langsmith, run_script):
    assert run_script("local") == "LangSmith scores each new trace in 'local'.\n"
    assert run_script("local") == (
        "LangSmith scores 'local' already. The code is up to date.\n"
    )
    assert len(langsmith.rules) == 1
    # Without an address, there is no alert.
    assert not langsmith.alerts["local"]


def test_the_script_sets_up_the_alert_and_does_not_show_the_address(
    langsmith, run_script
):
    address = "https://ntfy.sh/made-up"
    assert run_script("local", "--notify", address) == (
        "LangSmith scores each new trace in 'local'.\nThe alert is set up.\n"
    )
    assert run_script("local", "--notify", address).endswith(
        "The alert is up to date.\n"
    )
    [message] = langsmith.messages([0])
    assert message["to"] == address


def test_the_script_can_have_old_traces_scored(langsmith, run_script):
    assert run_script("production", "--since", "2026-12-27") == (
        "LangSmith scores each new trace in 'production', and those since 2026-12-27.\n"
    )
    [rule] = langsmith.rules
    since = datetime.fromisoformat(rule["backfill_from"])
    # Midnight where this computer is.
    assert since == datetime(2026, 12, 27).astimezone()
    assert "only when this is first set up" in run_script(
        "production", "--since", "2026-12-27"
    )


def test_without_a_key_nothing_is_sent(langsmith, run_script, monkeypatch):
    monkeypatch.delenv("LANGSMITH_API_KEY")
    with pytest.raises(SystemExit, match="LANGSMITH_API_KEY is not set"):
        run_script("local")
    assert langsmith.evaluators == {}


@pytest.mark.parametrize(
    ("status", "message"), [(404, "has no agent"), (401, "would not take a trace")]
)
def test_the_script_stops_if_langsmith_refuses(langsmith, run_script, status, message):
    langsmith.status = status
    with pytest.raises(SystemExit, match=message):
        run_script("local")
    assert langsmith.evaluators == {}

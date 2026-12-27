import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

# LangChain is an extra: without it, this file is skipped.
langchain = pytest.importorskip("langchain")

from langchain.messages import AIMessage, ToolCall
from langchain_anthropic import ChatAnthropic
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tracers.langchain import wait_for_all_tracers
from langsmith.utils import get_env_var

from evidencerag.agent import tracing
from evidencerag.agent.build import build_agent, new_memory
from evidencerag.agent.run import MODEL, ask_agent
from evidencerag.retrieval import search_bm25

QUESTION = "How many words?"
FOLLOW_UP = "And what are they for?"
FIFTEEN = {
    "insufficient_evidence": False,
    "evidence": ["a:s00:p000"],
    "answer": "fifteen words",
}
CLAUDE_KEY, LANGSMITH_KEY = "sk-ant-made-up", "lsv2-made-up"


def reply(content: dict | str = "", search: str | None = None) -> AIMessage:
    """A reply as Claude's come back: a search, or the last one."""
    calls = [ToolCall(name="search_paper", args={"query": search}, id=f"call {search}")]
    return AIMessage(
        content if isinstance(content, str) else json.dumps(content),
        tool_calls=calls if search else [],
        response_metadata={"model_name": MODEL, "stop_reason": "end_turn"},
        usage_metadata={
            "input_tokens": 1000,
            "output_tokens": 100,
            "total_tokens": 1100,
        },
    )


# How LangSmith's library is told to send: many records in one body of JSON.
HOW_TO_SEND = {
    "use_multipart_endpoint": False,
    "size_limit": 100,
    "scale_up_nthreads_limit": 1,
    "scale_up_qsize_trigger": 1000,
    "scale_down_nempty_trigger": 4,
}


class StandInHandler(BaseHTTPRequestHandler):
    """Takes what LangSmith's library sends, and keeps the records by their ID."""

    def do_GET(self):
        if self.path == "/info":
            self.answer({"batch_ingest_config": HOW_TO_SEND})
        else:
            self.answer({}, self.server.pages.get(self.path, 404))

    def do_POST(self):
        body = self.rfile.read(int(self.headers["content-length"]))
        self.server.bodies.append(body.decode())
        sent = json.loads(body)
        # A record is sent when it begins, and what is new in it when it ends.
        for record in sent.get("post", []) + sent.get("patch", []):
            known = self.server.records.setdefault(record["id"], {})
            known |= {k: v for k, v in record.items() if v is not None}
        self.answer({})

    def answer(self, value: dict, status: int = 200):
        body = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        """Nothing: the test shows what goes wrong."""


class Sent:
    """What LangSmith was sent."""

    def __init__(self, server):
        self.server = server

    def text(self) -> str:
        """Everything, as it was sent."""
        # LangChain has a client of its own, for traces that nobody set up.
        wait_for_all_tracers()
        # Ours is made for the first trace, so not in every test.
        if tracing.client.cache_info().currsize:
            tracing.client().flush(timeout=10)
        return "".join(self.server.bodies)

    def records(self) -> list[dict]:
        """All records, in the order they began."""
        self.text()
        return sorted(self.server.records.values(), key=lambda r: r["dotted_order"])

    def traces(self) -> list[dict]:
        """The first record of each trace."""
        return [r for r in self.records() if not r.get("parent_run_id")]


@pytest.fixture
def langsmith(monkeypatch):
    """A stand-in for LangSmith on this computer. Of the made-up papers, only a is open."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), StandInHandler)
    server.bodies, server.records = [], {}
    # The status of the other pages it has.
    server.pages = {"/api/v1/agents/evidencerag": 200}
    Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    monkeypatch.setenv("LANGSMITH_ENDPOINT", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("LANGSMITH_API_KEY", LANGSMITH_KEY)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setattr(tracing, "open_papers", lambda: {"a": "CC BY"})
    get_env_var.cache_clear()
    tracing.client.cache_clear()
    yield Sent(server)
    if tracing.client.cache_info().currsize:
        tracing.client().close()
    tracing.client.cache_clear()
    server.shutdown()
    server.server_close()
    monkeypatch.undo()
    get_env_var.cache_clear()


@pytest.fixture
def talk(made_up_papers):
    """An agent on Claude's chat model, but with these replies, and how to ask it.

    Returns the list of requests it got, and ask(question, paper_id, conversation, ...).
    """

    def start(*replies: AIMessage, ask_first: bool = False):
        requests = []

        class Claude(ChatAnthropic):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                requests.append(messages)
                message = replies[len(requests) - 1]
                return ChatResult(generations=[ChatGeneration(message=message)])

        agent = build_agent(
            Claude(model=MODEL, api_key=CLAUDE_KEY),
            made_up_papers,
            search_bm25,
            ask_first=ask_first,
            checkpointer=new_memory(),
        )

        def ask(question=QUESTION, paper_id="a", conversation="1", **options):
            return ask_agent(
                agent, made_up_papers, paper_id, question, conversation, **options
            )

        return requests, ask

    return start


def test_nothing_is_traced_unless_asked_for(langsmith, talk, monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    get_env_var.cache_clear()
    _, ask = talk(reply(search="fifteen"), reply(FIFTEEN))
    assert ask().outcome == "answered"
    assert langsmith.text() == ""


def test_a_paper_that_is_not_open_is_refused_before_anything_is_sent(langsmith, talk):
    requests, ask = talk(reply(FIFTEEN))
    with pytest.raises(tracing.NotOpen, match="'b' cannot be traced"):
        ask(paper_id="b", trace_to="local")
    assert (requests, langsmith.text()) == ([], "")


def test_the_other_papers_can_still_be_asked_about(langsmith, talk):
    requests, ask = talk(reply(FIFTEEN))
    ask(paper_id="b")
    assert (len(requests), langsmith.text()) == (1, "")


@pytest.mark.parametrize("environment", ["local", "production"])
def test_a_trace_goes_to_the_agent_and_its_environment(langsmith, talk, environment):
    # LANGSMITH_TRACING is false here: what the caller says counts, not the setting.
    _, ask = talk(reply(search="fifteen"), reply(FIFTEEN))
    ask(trace_to=environment)
    [trace] = langsmith.traces()
    assert trace["address"] == f"lrn:agents/evidencerag/environments/{environment}"
    # The requests to Claude and the search are in it.
    kinds = [record["run_type"] for record in langsmith.records()]
    assert (kinds.count("llm"), kinds.count("tool")) == (2, 1)


@pytest.mark.parametrize(
    ("status", "message"),
    [(404, "no agent with the ID 'evidencerag'"), (403, "would not take a trace")],
)
def test_a_script_can_ask_first_whether_a_trace_is_taken(langsmith, status, message):
    tracing.check_agent()
    langsmith.server.pages["/api/v1/agents/evidencerag"] = status
    with pytest.raises(tracing.NotTaken, match=message):
        tracing.check_agent()


def test_a_trace_begins_with_the_question_and_the_checked_answer(langsmith, talk):
    # The last reply cites a paragraph that no search found.
    _, ask = talk(
        reply(search="fifteen"), reply(FIFTEEN | {"evidence": ["a:s01:p000"]})
    )
    run = ask(trace_to="local")
    [trace] = langsmith.traces()
    assert (trace["name"], trace["inputs"]) == ("ask_agent", {"question": QUESTION})
    assert trace["outputs"] == {
        "answer": "",
        "evidence": [],
        "outcome": "invalid_label",
        "cost_usd": run.cost_usd,
    }


def test_the_questions_of_a_conversation_share_a_thread(langsmith, talk):
    _, ask = talk(
        reply(search="fifteen"), reply(FIFTEEN), reply(FIFTEEN), reply(FIFTEEN)
    )
    ask(trace_to="local")
    ask(FOLLOW_UP, trace_to="local")
    ask(conversation="2", trace_to="local")
    threads = [trace["extra"]["metadata"]["thread_id"] for trace in langsmith.traces()]
    assert threads == ["a/1", "a/1", "a/2"]
    # LangSmith adds up a conversation from the records that name it, so all have to.
    for record in langsmith.records():
        metadata = record["extra"]["metadata"]
        assert (metadata["thread_id"][:2], metadata["paper_id"]) == ("a/", "a")


@pytest.mark.parametrize(
    ("yes", "outcome"), [(True, "answered"), (False, "not_approved")]
)
def test_a_question_that_waits_for_a_yes_is_one_trace(langsmith, talk, yes, outcome):
    _, ask = talk(reply(search="fifteen"), reply(FIFTEEN), ask_first=True)
    ask(approve=lambda asked: yes, trace_to="local")
    [trace] = langsmith.traces()
    assert trace["outputs"]["outcome"] == outcome


def test_a_question_that_fails_is_traced_with_its_error(langsmith, talk):
    # Without a second reply the model fails, as it would without a connection.
    _, ask = talk(reply(search="fifteen"))
    with pytest.raises(IndexError):
        ask(trace_to="local")
    [trace] = langsmith.traces()
    assert "IndexError" in trace["error"]
    assert not trace["outputs"]


def test_no_key_and_no_user_name_are_in_a_trace(langsmith, talk, monkeypatch):
    # The error of this run goes through LangChain's files, so they stand for the home
    # folder here, wherever they are.
    home = Path(langchain.__file__).parents[1]
    monkeypatch.setattr(Path, "home", lambda: home)
    _, ask = talk(reply(search="fifteen"), reply("not JSON"))
    assert ask(trace_to="local").outcome == "invalid_reply"
    text = langsmith.text()
    [graph] = [r for r in langsmith.records() if r["name"] == "LangGraph"]
    assert 'File "~/langchain/' in graph["error"]
    for private in (str(home), CLAUDE_KEY, LANGSMITH_KEY):
        assert private not in text

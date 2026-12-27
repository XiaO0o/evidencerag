"""The agent's server as it runs on a computer, asked by scripts/ask_server.py or by a
client that tries to get around its rules (deploy/agent_server/auth.py).

The tests start the server. In place of the Claude API it gets a stand-in on the same
computer, so they need no key and cost nothing.
"""

import json
import os
import runpy
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from uuid import NAMESPACE_URL, uuid4, uuid5

import pytest

# The server is an extra: without it, this file is skipped.
pytest.importorskip("langgraph_api")

import httpx
from langgraph_sdk import get_sync_client

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ask_server.py"
FIRST, SECOND = "1908.04531", "1903.03467"
# The users of the server, and their tokens.
USERS = {"alice": "alice" * 8, "bob": "bob" * 16}


class StandIn(ThreadingHTTPServer):
    """In place of the Claude API: gives `replies` in order, and keeps the requests."""

    def __init__(self):
        super().__init__(("127.0.0.1", 0), StandInHandler)
        self.url = f"http://127.0.0.1:{self.server_port}"
        self.replies = []
        self.requests = []


class StandInHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers["content-length"])
        self.server.requests.append(json.loads(self.rfile.read(length)))
        block = self.server.replies.pop(0)
        reply = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "content": [block],
            "stop_reason": "tool_use" if block["type"] == "tool_use" else "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 1000, "output_tokens": 100},
        }
        body = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        """Nothing: the test shows what goes wrong."""


def search(query: str) -> dict:
    """A reply that asks for a search."""
    name, call_id = "search_paper", "toolu_1"
    return {"type": "tool_use", "id": call_id, "name": name, "input": {"query": query}}


def last(answer: str, *evidence: str) -> dict:
    """The last reply, in the form of a PaperAnswer."""
    fields = {"insufficient_evidence": False, "evidence": evidence, "answer": answer}
    return {"type": "text", "text": json.dumps(fields)}


@contextmanager
def stand_in():
    """A stand-in that runs until the end of the `with`."""
    claude = StandIn()
    Thread(target=claude.serve_forever, daemon=True).start()
    yield claude
    claude.shutdown()
    claude.server_close()


@pytest.fixture
def claude():
    with stand_in() as claude:
        yield claude


@contextmanager
def running(folder: Path, claude: StandIn):
    """The server of this folder, started as docs/usage.md says; gives its URL."""
    with socket.create_server(("127.0.0.1", 0)) as free:
        port = free.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    settings = {
        "ANTHROPIC_API_KEY": "not a key",
        "ANTHROPIC_BASE_URL": claude.url,
        "LANGSMITH_TRACING": "false",
        "AGENT_TOKENS": json.dumps(USERS),
        # The command reports its use to LangChain, and looks for a newer version.
        "LANGGRAPH_CLI_NO_ANALYTICS": "1",
        "LANGGRAPH_NO_VERSION_CHECK": "true",
    }
    command = [sys.executable, "-m", "langgraph_cli", "dev", "--no-browser"]
    log = folder.with_name("server.log")
    with log.open("a") as output:
        server = subprocess.Popen(
            [*command, "--no-reload", "--port", str(port)],
            cwd=folder,
            env=os.environ | settings,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
    try:
        for _ in range(300):
            if server.poll() is not None:
                break
            try:
                httpx.get(f"{url}/ok").raise_for_status()
                break
            except httpx.HTTPError:
                time.sleep(0.2)
        else:
            pytest.fail(f"the server did not start:\n{log.read_text()}")
        if server.poll() is not None:
            pytest.fail(f"the server ended:\n{log.read_text()}")
        yield url
    finally:
        server.terminate()
        server.wait(timeout=30)


def client_of(url: str, user: str):
    """A client that sends this user's token."""
    headers = {"Authorization": f"Bearer {USERS[user]}"}
    return get_sync_client(url=url, api_key=None, headers=headers)


@pytest.fixture
def ask(monkeypatch, capsys, tmp_path):
    """Runs the script with these arguments, and returns what it printed."""
    # Away from the repository, whose .env the script would read.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGENT_TOKENS", json.dumps(USERS))

    def run(url: str, *args: str) -> str:
        fixed = ["--user", "alice", "--url", url, "--yes"]
        monkeypatch.setattr(sys, "argv", ["ask_server.py", *args, *fixed])
        runpy.run_path(str(SCRIPT), run_name="__main__")
        return capsys.readouterr().out

    return run


def test_a_conversation_goes_on_after_the_server_is_started_again(
    server_folder, claude, ask
):
    folder = server_folder(FIRST, SECOND)
    cited = f"{FIRST}:s00:p000"
    claude.replies = [search("fifteen"), last("fifteen words", cited), last("yes")]
    with running(folder, claude) as url:
        printed = ask(url, FIRST, "How many words?")
        assert f"found: {cited}" in printed
        assert f"answered: fifteen words\ncites: {cited}" in printed
        thread = printed.partition("--thread ")[2].strip()

    with running(folder, claude) as url:
        assert "answered_uncited: yes" in ask(url, FIRST, "--thread", thread, "Sure?")
        # Claude was sent the whole conversation.
        roles = [message["role"] for message in claude.requests[-1]["messages"]]
        assert roles == ["user", "assistant", "user", "assistant", "user"]

        # Another paper has another assistant, which cannot go on with it.
        with pytest.raises(SystemExit, match=f"about paper {FIRST}, not {SECOND}"):
            ask(url, SECOND, "--thread", thread, "What does the parser read?")
        assert len(claude.requests) == 3

        # Two assistants, each with a paper of its own. They share one graph.
        with client_of(url, "alice") as client:
            used = {run["assistant_id"] for run in client.runs.list(thread)}
            assistants = [client.assistants.get(assistant_id) for assistant_id in used]
        papers = [assistant["context"]["paper_id"] for assistant in assistants]
        assert sorted(papers) == [SECOND, FIRST]
        assert {assistant["graph_id"] for assistant in assistants} == {"paper_agent"}


def test_the_script_takes_only_an_id_as_a_thread(ask, capsys):
    with pytest.raises(SystemExit):
        ask("http://127.0.0.1:9", FIRST, "--thread", "THREAD_ID", "Sure?")
    assert "invalid UUID value: 'THREAD_ID'" in capsys.readouterr().err


@pytest.fixture(scope="module")
def server(server_folder):
    """One server for all tests below, and a client for each of its users."""
    with (
        stand_in() as claude,
        running(server_folder(FIRST, SECOND), claude) as url,
        client_of(url, "alice") as alice,
        client_of(url, "bob") as bob,
    ):
        yield SimpleNamespace(url=url, claude=claude, alice=alice, bob=bob)


def refused(status: int):
    """The server's answer to a request has to be this one."""
    return pytest.raises(
        httpx.HTTPStatusError, check=lambda error: error.response.status_code == status
    )


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ({"Authorization": f"Bearer {USERS['alice']}"}, 200),
        ({}, 401),
        ({"Authorization": "Bearer " + "x" * 40}, 401),
        ({"Authorization": USERS["alice"]}, 401),
        # LangSmith's own page for looking into a server, Studio, sends this. On a
        # computer, a server lets it in without a token unless langgraph.json forbids it.
        ({"x-auth-scheme": "langsmith"}, 401),
    ],
    ids=["a token", "nothing", "a wrong token", "no Bearer", "Studio"],
)
def test_only_someone_with_a_token_gets_in(server, headers, status):
    reply = httpx.post(f"{server.url}/threads/search", json={}, headers=headers)
    assert reply.status_code == status


def question(text: str) -> dict:
    return {"messages": [{"role": "user", "content": text}]}


@pytest.fixture(scope="module")
def conversation(server):
    """What alice asked: the IDs of her conversation and of the paper's assistant."""
    assistant = server.alice.assistants.create(
        "paper_agent",
        context={"paper_id": FIRST},
        name=FIRST,
        assistant_id=str(uuid5(NAMESPACE_URL, f"https://arxiv.org/abs/{FIRST}")),
    )
    # She would have it belong to bob.
    thread = server.alice.threads.create(metadata={"owner": "bob"})
    ids = {
        "thread_id": thread["thread_id"],
        "assistant_id": assistant["assistant_id"],
    }
    server.claude.replies = [last("fifteen words")]
    server.alice.runs.wait(**ids, input=question("How many words?"))
    return ids


def test_only_its_owner_can_use_a_conversation(server, conversation):
    alice, bob, thread_id = server.alice, server.bob, conversation["thread_id"]
    assert alice.threads.get(thread_id)["metadata"]["owner"] == "alice"
    assert [found["thread_id"] for found in alice.threads.search()] == [thread_id]
    assert bob.threads.search() == []
    # For bob, it is as if there were no such conversation.
    for attempt in (
        lambda: bob.threads.get_state(thread_id),
        lambda: bob.threads.get_history(thread_id),
        lambda: bob.runs.list(thread_id),
        lambda: bob.runs.wait(**conversation, input=question("Sure?")),
        lambda: bob.threads.create(thread_id=thread_id, if_exists="do_nothing"),
    ):
        with refused(404):
            attempt()


def test_what_has_no_rule_is_refused(server, conversation):
    alice, thread_id = server.alice, conversation["thread_id"]
    [run] = alice.runs.list(thread_id)
    for attempt in (
        # Both would take back what the conversation has cost.
        lambda: alice.threads.update_state(thread_id, {"spent_usd": 0.0}),
        lambda: alice.runs.delete(thread_id, run["run_id"]),
        lambda: alice.threads.update(thread_id, metadata={"owner": "bob"}),
        lambda: alice.crons.create(
            conversation["assistant_id"], schedule="* * * * *", input=question("Now?")
        ),
        lambda: alice.store.put_item(["notes"], key="1", value={"a": 1}),
    ):
        with refused(403):
            attempt()


# What a client could ask for beside a question, or in its place.
MORE = {
    "a new cost": {"command": {"update": {"spent_usd": 0.0}}},
    "an earlier checkpoint": {"checkpoint_id": str(uuid4())},
    "a stop before the cost": {"interrupt_after": ["model"]},
    "too few steps": {"config": {"recursion_limit": 4}},
    "another paper": {"context": {"paper_id": SECOND}},
    "a new conversation": {"if_not_exists": "create"},
    "a cost in the input": {"input": question("Sure?") | {"spent_usd": 0.0}},
    "two questions": {"input": {"messages": 2 * question("Sure?")["messages"]}},
    "the ID of a message": {
        "input": {"messages": [{"role": "user", "content": "Sure?", "id": "1"}]}
    },
    "an answer": {"input": {"messages": [{"role": "assistant", "content": "Yes."}]}},
    "no question": {"input": None},
}


@pytest.mark.parametrize("more", MORE.values(), ids=MORE)
def test_a_run_is_one_question_and_nothing_else(server, conversation, more):
    sent = len(server.claude.requests)
    with refused(403):
        server.alice.runs.wait(**conversation, **{"input": question("Sure?")} | more)
    assert len(server.claude.requests) == sent


def test_an_assistant_is_that_of_its_paper(server, conversation):
    second = {
        "graph_id": "paper_agent",
        "context": {"paper_id": SECOND},
        "name": SECOND,
        "assistant_id": str(uuid5(NAMESPACE_URL, f"https://arxiv.org/abs/{SECOND}")),
    }
    closed = "1705.09665"
    for wrong in (
        # Would answer questions about the first paper from the text of the second.
        {"assistant_id": conversation["assistant_id"], "if_exists": "do_nothing"},
        {"name": FIRST},
        {"config": {"recursion_limit": 4}},
        {
            "context": {"paper_id": closed},
            "name": closed,
            "assistant_id": str(
                uuid5(NAMESPACE_URL, f"https://arxiv.org/abs/{closed}")
            ),
        },
    ):
        with refused(403):
            server.alice.assistants.create(**second | wrong)
    with refused(403):
        server.alice.assistants.update(
            conversation["assistant_id"], context={"paper_id": SECOND}
        )
    assert server.alice.assistants.create(**second)["name"] == SECOND

"""The agent's server as it runs on a computer, asked by scripts/ask_server.py.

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

import pytest

# The server is an extra: without it, this file is skipped.
pytest.importorskip("langgraph_api")

import httpx
from langgraph_sdk import get_sync_client

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ask_server.py"
FIRST, SECOND = "1908.04531", "1903.03467"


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


@pytest.fixture
def claude():
    stand_in = StandIn()
    Thread(target=stand_in.serve_forever, daemon=True).start()
    yield stand_in
    stand_in.shutdown()
    stand_in.server_close()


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


@pytest.fixture
def ask(monkeypatch, capsys, tmp_path):
    """Runs the script with these arguments, and returns what it printed."""
    # Away from the repository, whose .env the script would read.
    monkeypatch.chdir(tmp_path)

    def run(url: str, *args: str) -> str:
        monkeypatch.setattr(
            sys, "argv", ["ask_server.py", *args, "--url", url, "--yes"]
        )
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

        # The server made the first of these itself. All three share one graph.
        with get_sync_client(url=url) as client:
            found = client.assistants.search(graph_id="paper_agent")
        papers = [assistant["context"].get("paper_id") for assistant in found]
        assert sorted(papers, key=str) == [SECOND, FIRST, None]


def test_the_script_takes_only_an_id_as_a_thread(ask, capsys):
    with pytest.raises(SystemExit):
        ask("http://127.0.0.1:9", FIRST, "--thread", "THREAD_ID", "Sure?")
    assert "invalid UUID value: 'THREAD_ID'" in capsys.readouterr().err

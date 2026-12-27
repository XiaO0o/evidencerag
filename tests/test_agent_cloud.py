"""What a deployment in LangSmith's cloud is made from, and what a server learns of its user.

The tests put together what would be uploaded. They send nothing.
"""

import json
import os
import re
import runpy
import sys
import tarfile
import tomllib
from pathlib import Path
from unittest.mock import patch

import pytest

# Part of the server extra: without it, this file is skipped.
pytest.importorskip("langgraph_cli")

from dotenv import dotenv_values
from langgraph_cli.archive import create_archive
from langgraph_cli.config import validate_config_file
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

ROOT = Path(__file__).resolve().parents[1]
AGENT_SERVER = ROOT / "deploy" / "agent_server"
PAPER = "1908.04531"
with (ROOT / "pyproject.toml").open("rb") as file:
    PROJECT = tomllib.load(file)["project"]


# The command itself uses something old of a package it needs.
@pytest.mark.filterwarnings("ignore:GitWildMatchPattern:DeprecationWarning")
def test_only_the_files_of_the_server_are_uploaded(server_folder):
    folder = server_folder(PAPER)
    # What else can be in the folder: keys, the conversations of the server on this
    # computer, and files that Python makes.
    for name in (".env", ".langgraph_api/core.sqlite", "__pycache__/agent.pyc"):
        (folder / name).parent.mkdir(exist_ok=True)
        (folder / name).write_text("not for the cloud", encoding="utf-8")

    config = validate_config_file(folder / "langgraph.json")
    with (
        create_archive(folder / "langgraph.json", config) as (archive, _, _),
        tarfile.open(archive) as upload,
    ):
        names = sorted(upload.getnames())
    code, papers = ["agent.py", "auth.py"], "papers.jsonl"
    settings = [".dockerignore", "langgraph.json", "requirements.txt"]
    assert names == sorted([*code, *settings, papers])


def test_the_cloud_has_a_python_that_the_package_runs_on():
    # Without the setting, the command takes an older one.
    config = validate_config_file(AGENT_SERVER / "langgraph.json")
    assert config["python_version"] in SpecifierSet(PROJECT["requires-python"])


def test_the_cloud_installs_the_package_from_one_commit():
    text = (AGENT_SERVER / "requirements.txt").read_text(encoding="utf-8")
    [line] = [line for line in text.splitlines() if not line.startswith("#")]
    package = Requirement(line)
    # The agent extra brings LangChain. The server itself comes with the cloud's image.
    assert (package.name, package.extras) == (PROJECT["name"], {"agent"})
    # The whole ID of a commit: what a branch or a tag stands for can change.
    commit = r"https://github\.com/XiaO0o/evidencerag/archive/[0-9a-f]{40}\.zip"
    assert re.fullmatch(commit, package.url)


# What the scripts below find in .env, all of it made up.
ENV = "# A note.\nLANGSMITH_API_KEY='not a key'\n"


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Runs a script in a folder with a .env of its own."""
    (tmp_path / ".env").write_text(ENV, encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    def run(script: str, *args: str) -> None:
        monkeypatch.setattr(sys, "argv", [script, *args])
        # The script puts what it finds in .env into the environment.
        with patch.dict(os.environ):
            os.environ.pop("AGENT_TOKENS", None)
            runpy.run_path(str(ROOT / "scripts" / script), run_name="__main__")

    return run


def test_every_user_gets_a_token_of_their_own(run, tmp_path, capsys):
    run("add_agent_user.py", "alice")
    run("add_agent_user.py", "bob")
    tokens = json.loads(dotenv_values(tmp_path / ".env")["AGENT_TOKENS"])
    assert list(tokens) == ["alice", "bob"]
    assert tokens["alice"] != tokens["bob"]
    # The server does not start with a shorter one.
    assert min(map(len, tokens.values())) >= 32
    printed = capsys.readouterr().out
    assert not any(token in printed for token in tokens.values())
    # The rest of the file is as it was.
    assert (tmp_path / ".env").read_text(encoding="utf-8").startswith(ENV)

    # A new token would lock out whoever uses the old one.
    with pytest.raises(SystemExit, match="alice already has a token"):
        run("add_agent_user.py", "alice")


def test_a_server_gets_the_token_of_the_user_and_no_key(run, monkeypatch, tmp_path):
    given = []

    def client(**settings):
        given.append(settings)
        sys.exit("no server")

    monkeypatch.setattr("langgraph_sdk.get_sync_client", client)
    run("add_agent_user.py", "alice")
    token = json.loads(dotenv_values(tmp_path / ".env")["AGENT_TOKENS"])["alice"]
    headers = {"Authorization": f"Bearer {token}"}

    def ask(user: str, url: str) -> None:
        run("ask_server.py", PAPER, "Sure?", "--user", user, "--url", url, "--yes")

    for url in ("https://paper-agent-1a2b.us.langgraph.app", "http://127.0.0.1:2024"):
        with pytest.raises(SystemExit, match="no server"):
            ask("alice", url)
        # Without api_key=None, the client would also send the LangSmith key.
        assert given.pop() == {"url": url, "headers": headers, "api_key": None}
    # On the way to another computer, anyone could read it.
    with pytest.raises(SystemExit, match="only over https"):
        ask("alice", "http://paper-agent-1a2b.us.langgraph.app")
    with pytest.raises(SystemExit, match="carol has no token"):
        ask("carol", "http://127.0.0.1:2024")
    assert given == []

"""What a deployment in LangSmith's cloud is made from, and who gets the LangSmith key.

The tests put together what would be uploaded. They send nothing.
"""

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

import httpx
from langgraph_cli.archive import create_archive
from langgraph_cli.config import validate_config_file
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

ROOT = Path(__file__).resolve().parents[1]
AGENT_SERVER = ROOT / "deploy" / "agent_server"
SCRIPT = ROOT / "scripts" / "ask_server.py"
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
    server = ["agent.py", "langgraph.json", "papers.jsonl", "requirements.txt"]
    assert names == [".dockerignore", *server]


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


@pytest.mark.parametrize(
    ("url", "key"),
    [
        ("https://paper-agent-1a2b.us.langgraph.app", "not a key"),
        ("http://127.0.0.1:2024", None),
        # Not encrypted, and somebody else's.
        ("http://paper-agent-1a2b.us.langgraph.app", None),
        ("https://langgraph.app.example.com", None),
    ],
)
def test_only_a_server_in_the_cloud_gets_the_key(url, key, monkeypatch, tmp_path):
    given = {}

    def client(**settings):
        given.update(settings)
        raise httpx.ConnectError("there is no server")

    monkeypatch.setattr("langgraph_sdk.get_sync_client", client)
    monkeypatch.setattr(sys, "argv", ["", PAPER, "Sure?", "--url", url, "--yes"])
    # The script reads the .env of the current folder, here a made-up one.
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("LANGSMITH_API_KEY='not a key'\n", encoding="utf-8")
    with patch.dict(os.environ), pytest.raises(SystemExit, match="no server at"):
        os.environ.pop("LANGSMITH_API_KEY", None)
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert given == {"url": url, "api_key": key}

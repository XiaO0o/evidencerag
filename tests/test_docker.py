"""Tests for the Docker files, read as text: CI builds no image (it would need PyTorch
and the models), so these check what keeps the containers safe and faithful to the
recorded setting."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = (ROOT / "compose.yaml").read_text(encoding="utf-8")
ONLINE = (ROOT / "compose.online.yaml").read_text(encoding="utf-8")
DOCKERFILE = (ROOT / "Dockerfile").read_text(encoding="utf-8")
IGNORED = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()


def service(compose: str, name: str) -> str:
    """The lines of one service in a compose file, up to the next service."""
    found = re.search(
        rf"^  {name}:\n(.*?)(?=^  \w|^\S|\Z)", compose, re.MULTILINE | re.DOTALL
    )
    assert found, name
    return found.group(1)


def test_only_this_computer_reaches_the_api_and_nothing_reaches_the_database():
    (ports,) = re.findall(
        r"^    ports:\n((?:      - .*\n)+)", service(COMPOSE, "api"), re.MULTILINE
    )
    assert ports == '      - "127.0.0.1:8000:8000"\n'
    assert "ports:" not in service(COMPOSE, "db")
    assert "ports:" not in service(COMPOSE, "load")
    assert "ports:" not in ONLINE


def test_the_database_health_check_connects_as_a_role_that_exists():
    # As root, pg_isready's user in the container, every check logs an error.
    assert "- --username\n        - postgres\n" in service(COMPOSE, "db")


def test_the_api_serves_offline_on_the_cpu_by_default():
    api = service(COMPOSE, "api")
    for flag in ("- --offline", "- --device\n      - cpu", "- --host\n      - 0.0.0.0"):
        assert flag in api
    assert "./data:/app/data:ro" in api  # offline, nothing is written


def test_both_compose_files_serve_the_same_recorded_experiment():
    (experiment,) = re.findall(
        r"^x-experiment: &experiment (\S+)$", COMPOSE, re.MULTILINE
    )
    assert (ROOT / experiment / "results.json").exists()
    assert f"      - {experiment}\n" in ONLINE


def test_online_the_key_comes_only_from_the_shell():
    online = service(ONLINE, "api")
    assert "--offline" not in online
    assert (
        "ANTHROPIC_API_KEY: ${ANTHROPIC_API_KEY:?set ANTHROPIC_API_KEY in this shell"
        in online
    )
    assert not re.search(r"sk-ant|api[_-]?key\s*=", ONLINE + COMPOSE, re.IGNORECASE)


def test_the_data_and_secrets_never_go_into_the_image():
    for pattern in ("data/", ".env", ".venv/"):
        assert pattern in IGNORED
    copied = re.findall(r"^COPY (?:--\S+ )*(\S+)", DOCKERFILE, re.MULTILINE)
    assert not any(path.startswith(("data", ".git", ".env")) for path in copied)
    assert ".git" not in IGNORED  # the commit is read from it, and not copied


def test_the_image_runs_offline_as_a_user_without_root_rights():
    final = DOCKERFILE.rsplit("\nFROM ", 1)[1]
    assert "HF_HUB_OFFLINE=1" in final
    assert re.search(r"^USER (?!root)\S+$", final, re.MULTILINE)
    assert "--index-url https://download.pytorch.org/whl/cpu" in DOCKERFILE


def test_the_image_pins_the_libraries_that_ranked_the_contexts():
    answers = json.loads(
        (ROOT / "experiments/2026-12-11_answers-opus-v1-k10/config.json").read_text()
    )
    retrieval = ROOT / "experiments" / answers["contexts"]["retrieval"]
    recorded = json.loads((retrieval / "run.json").read_text())["packages"]
    pinned = dict(
        line.split("==")
        for line in (ROOT / "docker/constraints.txt").read_text().splitlines()
        if "==" in line and not line.startswith("#")
    )
    assert recorded  # torch, sentence-transformers, transformers, numpy, ...
    for name, version in recorded.items():
        assert pinned[name] == version, name

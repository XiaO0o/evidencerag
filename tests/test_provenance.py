"""Tests for provenance: the code version, from git or from the Docker image's build file."""

import json
import subprocess

from evidencerag import provenance


def test_the_git_state_names_the_commit_of_this_repository():
    state = provenance.git_state()
    assert len(state["git_commit"]) == 40
    assert isinstance(state["uncommitted_code_changes"], bool)


def test_without_git_the_state_the_image_was_built_from(tmp_path, monkeypatch):
    built = tmp_path / "build.json"
    built.write_text(
        json.dumps({"git_commit": "a" * 40, "uncommitted_code_changes": False})
    )
    monkeypatch.setattr(provenance, "BUILD", built)

    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")  # as in the image, which has no git

    monkeypatch.setattr(subprocess, "run", no_git)
    assert provenance.git_state() == {
        "git_commit": "a" * 40,
        "uncommitted_code_changes": False,
    }


def test_outside_a_repository_the_built_state_or_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(provenance, "BUILD", tmp_path / "build.json")
    assert provenance.git_state() == {
        "git_commit": None,
        "uncommitted_code_changes": None,
    }
    (tmp_path / "build.json").write_text(
        json.dumps({"git_commit": "b" * 40, "uncommitted_code_changes": True})
    )
    assert provenance.git_state() == {
        "git_commit": "b" * 40,
        "uncommitted_code_changes": True,
    }


def test_the_platform_names_the_system_python_and_libraries():
    state = provenance.platform_state()
    assert set(state) == {"system", "machine", "python", "packages"}
    assert set(state["packages"]) == set(provenance.PACKAGES)
    assert state["packages"]["numpy"]  # installed wherever the tests run

"""Where a recorded result comes from: the code version it was produced with."""

import json
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

CODE_PATHS = ("src", "scripts", "pyproject.toml")
# Written into the Docker image when it is built, from the build context's git state,
# since the image holds neither git nor .git (see the Dockerfile).
BUILD = Path(__file__).with_name("build.json")
# The libraries that can change the numbers of the retriever's models.
PACKAGES = ("torch", "sentence-transformers", "transformers", "numpy")


def git_state() -> dict:
    """The commit the code is at, and whether code files differ from that commit.

    Without git or a repository, as in the Docker image, the state the image was built
    from; without that either, both are None.
    """

    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=False
        )

    try:
        head = git("rev-parse", "HEAD")
    except FileNotFoundError:  # git itself is not installed
        return built_state()
    if head.returncode != 0:
        return built_state()
    status = git("status", "--porcelain", "--", *CODE_PATHS)
    return {
        "git_commit": head.stdout.strip(),
        "uncommitted_code_changes": bool(status.stdout.strip()),
    }


def built_state() -> dict:
    """The git state recorded when the Docker image was built, or None for both."""
    if not BUILD.exists():
        return {"git_commit": None, "uncommitted_code_changes": None}
    built = json.loads(BUILD.read_text(encoding="utf-8"))
    return {
        "git_commit": built["git_commit"],
        "uncommitted_code_changes": built["uncommitted_code_changes"],
    }


def platform_state() -> dict:
    """The system, Python and libraries that ran the models, such as in a container."""

    def installed(name: str) -> str | None:
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "packages": {name: installed(name) for name in PACKAGES},
    }

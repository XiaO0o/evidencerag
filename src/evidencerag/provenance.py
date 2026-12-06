"""Where a recorded result comes from: the code version it was produced with."""

import subprocess

CODE_PATHS = ("src", "scripts", "pyproject.toml")


def git_state() -> dict:
    """The commit the code is at, and whether code files differ from that commit."""

    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=False
        )

    head = git("rev-parse", "HEAD")
    if head.returncode != 0:
        return {"git_commit": None, "uncommitted_code_changes": None}
    status = git("status", "--porcelain", "--", *CODE_PATHS)
    return {
        "git_commit": head.stdout.strip(),
        "uncommitted_code_changes": bool(status.stdout.strip()),
    }

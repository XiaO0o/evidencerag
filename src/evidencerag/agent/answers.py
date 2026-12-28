"""The agent's answers to a list of questions, kept in a file.

Every answer was paid for, so it is written to the file as soon as it is there. After an
interruption, only the questions without an answer have to be asked. The judgments of a
model on these answers are kept in the same way (evidencerag.agent.judge).

An answer can quote its paper. The files are in data/, which Git ignores.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

from evidencerag.agent.build import found_ids
from evidencerag.agent.run import Run
from evidencerag.ask import AskError


class OtherVersion(AskError):
    """What is in a file is from another version of the agent, or of the judge."""


class Kept:
    """What was paid for with one version of something, in the file `path`.

    `version` says which one. If it was changed since the file was begun, what is in there
    is not from the one there is now.
    """

    whose = "answers of another version of the agent"

    def __init__(self, path: Path, version: dict):
        self.path = path
        self.kept = {
            "began": datetime.now(UTC).isoformat(),
            "version": version,
            "runs": [],
        }
        if path.exists():
            self.kept = json.loads(path.read_text(encoding="utf-8"))
            if self.kept.get("version") != version:
                raise OtherVersion(
                    f"{path} has the {self.whose}: take another name for this one"
                )

    @property
    def runs(self) -> list[dict]:
        """All that is kept, in the order it was paid for."""
        return self.kept["runs"]

    @property
    def spent_usd(self) -> float:
        return sum(run["cost_usd"] for run in self.runs)

    def keep(self, run: dict) -> dict:
        """Write one more to the file, and return it."""
        self.runs.append(run)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.kept, ensure_ascii=False, indent=1)
        # First beside it: an interruption then leaves one of the two files whole.
        beside = self.path.with_suffix(".new")
        beside.write_text(text + "\n", encoding="utf-8")
        beside.replace(self.path)
        return run


class Answers(Kept):
    """The agent's answers. Their version is evidencerag.agent.run.version."""

    def add(self, question_id: str, question: str, run: Run) -> dict:
        """Write an answer to the file, and return what is kept of it."""
        return self.keep(
            {
                "question_id": question_id,
                "question": question,
                "outcome": run.outcome,
                "answer": run.answer.text,
                "evidence": list(run.answer.evidence),
                # All that its searches found: was the right paragraph among it?
                "found": sorted(found_ids(run.messages)),
                "requests": sum(message.type == "ai" for message in run.messages),
                "usage": run.usage,
                "cost_usd": run.cost_usd,
            }
        )

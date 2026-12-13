"""Stored API requests and their responses, one file per request.

Every request sent to the Claude API is kept with its raw response under
data/responses/, in a file named by the request's key: the SHA-256 of the request
together with a repeat number, so that the same request can be sent again on purpose
(to measure how much answers vary) without replacing the first response.

Nothing here calls the API. scripts/generate_answers.py sends the requests of answer
experiments and stores their responses, and the experiments only read them. The ask
service behind the API (evidencerag.ask) reads them too, and stores the responses to
new questions in a store of their own, under data/responses-ask/. A stored response is
never replaced. The files hold paper text, so they are not committed.
"""

import hashlib
import json
import os
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path

RESPONSES_DIR = Path("data/responses")
VIA = ("batch", "direct")


def request_key(request: dict, repeat: int = 1) -> str:
    """SHA-256 of the request and the repeat number, independent of key order."""
    if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 1:
        raise ValueError(f"repeat must be a positive whole number, got {repeat!r}")
    canonical = json.dumps(
        {"repeat": repeat, "request": request},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ResponseStore:
    """Requests and responses under a directory, by key."""

    def __init__(self, root: Path = RESPONSES_DIR):
        self.root = Path(root)

    def path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def __contains__(self, key: str) -> bool:
        return self.path(key).exists()

    def get(self, key: str) -> dict | None:
        """The stored entry, or None: key, repeat, request, response, via, batch ID, time."""
        path = self.path(key)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def missing(self, keys: Iterable[str]) -> list[str]:
        """The keys not stored yet, each once, in the order they first appear.

        Two questions can make the same request, such as one question asked twice
        about the same paper. Its key then appears twice, but the request is sent once
        and both questions read the one response.
        """
        return [key for key in dict.fromkeys(keys) if key not in self]

    def put(
        self,
        request: dict,
        repeat: int,
        response: dict,
        via: str,
        batch_id: str | None = None,
    ) -> str:
        """Store a response under the key of its request; return the key.

        The file is written whole or not at all, and an existing one is never replaced.
        """
        if via not in VIA:
            raise ValueError(f"via must be one of {VIA}, got {via!r}")
        key = request_key(request, repeat)
        path = self.path(key)
        if path.exists():
            raise FileExistsError(
                f"{path} is already stored; responses are not replaced"
            )
        entry = {
            "key": key,
            "repeat": repeat,
            "request": request,
            "response": response,
            "via": via,
            "batch_id": batch_id,
            "stored_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        partial.write_text(
            json.dumps(entry, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        os.replace(partial, path)
        return key

    def entries(self) -> Iterator[dict]:
        """Every stored entry, in order of key."""
        for path in sorted(self.root.glob("*/*.json")):
            yield json.loads(path.read_text(encoding="utf-8"))

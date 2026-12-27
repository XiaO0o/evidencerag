"""The papers whose text may leave this computer: those under CC BY or CC0.

Most papers on arXiv have a license that lets arXiv pass them on, and nobody else. So a
server in the cloud gets only the papers listed here, and only their text may be in a
trace. All are in the train split. The licenses are those arXiv gives for each paper, read
in December 2026.
"""

import json
from importlib.resources import files


def open_papers() -> dict[str, str]:
    """The URL of each paper's license, by paper ID."""
    path = files(__package__).joinpath("open_papers.json")
    return json.loads(path.read_text(encoding="utf-8"))

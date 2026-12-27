"""The papers whose text may leave this computer: those under CC BY or CC0.

Most papers on arXiv have a license that lets arXiv pass them on, and nobody else. So a
server in the cloud gets only the papers listed here, and only their text may be in a
trace. All are in the train split. The licenses are those arXiv gives for each paper, read
in December 2026.
"""

import json
from importlib.resources import files

# The agent is going to be evaluated on a random sample of questions about the other open
# papers. The questions about these 14 are not in it, so they can be asked before.
OUTSIDE_SAMPLE = frozenset(
    {
        "1903.12495",
        "1905.01715",
        "1905.11901",
        "1907.02030",
        "1907.06458",
        "1907.08501",
        "1908.04531",
        "1908.10275",
        "1909.03526",
        "1909.04625",
        "1909.05246",
        "1909.08191",
        "1909.08824",
        "2002.02427",
    }
)


def open_papers() -> dict[str, str]:
    """The URL of each paper's license, by paper ID."""
    path = files(__package__).joinpath("open_papers.json")
    return json.loads(path.read_text(encoding="utf-8"))

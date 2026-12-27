"""Write the papers of the agent's server to deploy/agent_server/papers.jsonl.

Usage:
    python scripts/pack_agent_server.py

The server can run in the cloud, so it gets only the papers whose license lets their text
be passed on (evidencerag.agent.open_papers). The file has the lines of these papers from
the train corpus, unchanged. It is paper text, so Git ignores it: run this again after a
fresh clone. Run from the repository root, after scripts/process_qasper.py.
"""

import json
import sys
from pathlib import Path

from evidencerag.agent.open_papers import open_papers
from evidencerag.qasper_source import VERSION

CORPUS = Path("data/processed") / f"qasper-v{VERSION}" / "corpus-train.jsonl"
PAPERS = Path("deploy/agent_server/papers.jsonl")


def main() -> None:
    if not CORPUS.exists():
        sys.exit(f"{CORPUS} not found; run scripts/process_qasper.py first")
    wanted = open_papers()
    kept, found = [], set()
    with CORPUS.open(encoding="utf-8") as corpus:
        for line in corpus:
            paper_id = json.loads(line)["paper_id"]
            if paper_id in wanted:
                kept.append(line)
                found.add(paper_id)
    if missing := wanted.keys() - found:
        sys.exit(f"not in {CORPUS}: {', '.join(sorted(missing))}")
    PAPERS.write_text("".join(kept), encoding="utf-8")
    size = PAPERS.stat().st_size / 1_000_000
    print(f"{len(found)} papers, {len(kept):,} paragraphs, {size:.1f} MB: {PAPERS}")


if __name__ == "__main__":
    main()

"""The graph of the agent's server; langgraph.json tells the server where it is.

The server loads this file once, when it starts, and then uses `agent` for every run.
"""

from pathlib import Path

from evidencerag.agent.build import build_agent
from evidencerag.agent.open_papers import open_papers
from evidencerag.agent.run import claude_model
from evidencerag.agent.serve import Served
from evidencerag.retrieval import load_corpus, make_retriever

# The papers of the server. Written by scripts/pack_agent_server.py, ignored by Git.
PAPERS = Path(__file__).with_name("papers.jsonl")
# That of experiments/2026-11-17_bm25-combined, which scripts/ask_agent.py searches with.
RETRIEVER = {
    "method": "bm25",
    "k1": 1.5,
    "b": 0.75,
    "stemmer": "snowball-english",
    "rank_abstract": False,
    "index_section_names": True,
}

papers = load_corpus(PAPERS)
if closed := papers.keys() - open_papers().keys():
    raise ValueError(f"the text of these papers may not be passed on: {sorted(closed)}")
# The agent of scripts/ask_agent.py, without a checkpointer: the server keeps the
# conversations, and puts in its own.
agent = build_agent(
    claude_model(),
    papers,
    make_retriever(RETRIEVER),
    extra_middleware=[Served(papers)],
)

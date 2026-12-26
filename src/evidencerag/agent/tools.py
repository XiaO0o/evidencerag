"""The agent's search tool: it finds paragraphs of one paper for the model to read.

The model sees the tool's name, its docstring and its argument `query`. Which paper is
searched is not an argument: the code that runs the agent says so in a Context, so the
model cannot search another paper. How to search is the code's choice too.

A result has two parts. The model reads the paragraphs, each with its ID and section, and
each in a block of its own. The code gets the list of those IDs (the message's artifact),
to check later that the answer cites only paragraphs the tool returned.
"""

import html
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from langchain.tools import BaseTool, ToolRuntime, tool

# Paragraphs in one result. The baseline reads ten, from its only search.
TOP_K = 5
NOTHING_FOUND = "No paragraph shares a word with this query. Try other words."


@dataclass(frozen=True)
class Context:
    """What the code gives one run of the agent, and the model cannot change."""

    paper_id: str


def as_block(result: dict) -> dict:
    """A paragraph as the model reads it, with its ID and section name."""
    section = result["section_name"]
    attribute = f' section="{html.escape(section, quote=True)}"' if section else ""
    text = (
        f'<paragraph id="{result["paragraph_id"]}"{attribute}>\n'
        f"{result['text']}\n</paragraph>"
    )
    return {"type": "text", "text": text}


def make_search_tool(
    papers: Mapping[str, list[dict]],
    retriever: Callable[..., list[dict]],
    top_k: int = TOP_K,
) -> BaseTool:
    """The tool search_paper, over these papers and with this retriever.

    `papers` gives a paper's units by its ID. `retriever` is one of
    evidencerag.retrieval, called as retriever(units, query, top_k=...).
    """

    @tool(response_format="content_and_artifact")
    def search_paper(query: str, runtime: ToolRuntime[Context]):
        """Search this paper for paragraphs you can cite to answer the question.

        Args:
            query: Use a few specific terms the authors are likely to use, such as
                "training set size". If the results are unhelpful, try synonyms
                or terms from the returned paragraphs.
        """
        # Which paper: from the context of the run, not from the model.
        units = papers[runtime.context.paper_id]
        # Its best paragraphs for the query, at most top_k.
        results = retriever(units, query, top_k=top_k)
        found = [result["paragraph_id"] for result in results]
        # The blocks are in the order of the IDs.
        return [as_block(result) for result in results] or NOTHING_FOUND, found

    return search_paper

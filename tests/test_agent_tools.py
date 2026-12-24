import pytest

# LangChain is an extra: without it, this file is skipped.
pytest.importorskip("langchain")

from langchain.agents import create_agent
from langchain.messages import AIMessage, ToolCall, ToolMessage

from evidencerag.agent.tools import Context, as_text, make_search_tool
from evidencerag.retrieval import search_bm25


@pytest.fixture
def search(made_up_papers, scripted_model):
    """Makes an agent search a paper once, and returns the message the tool gave it."""

    def run(paper_id: str, query: str, top_k: int = 5) -> ToolMessage:
        call = ToolCall(name="search_paper", args={"query": query}, id="call_1")
        agent = create_agent(
            scripted_model(AIMessage("", tool_calls=[call]), AIMessage("An answer.")),
            tools=[make_search_tool(made_up_papers, search_bm25, top_k)],
            context_schema=Context,
        )
        result = agent.invoke(
            {"messages": [{"role": "user", "content": "A question?"}]},
            context=Context(paper_id=paper_id),
        )
        return result["messages"][2]

    return run


def test_the_model_sees_the_query_but_not_the_paper(made_up_papers):
    tool = make_search_tool(made_up_papers, search_bm25)
    assert tool.name == "search_paper"
    assert list(tool.args) == ["query"]
    assert tool.args["query"]["type"] == "string"
    # The docstring is what the model reads about the tool, so it explains the query.
    assert "query" in tool.description


def test_a_search_stays_in_the_paper_of_the_run(search):
    # "the" is in both papers, and "trees" only in b.
    assert set(search("a", "the").artifact) == {"a:s00:p000", "a:s00:p001"}
    assert search("b", "the").artifact == ["b:s00:p000"]
    assert search("b", "trees").artifact == ["b:s00:p000"]
    assert search("a", "trees").artifact == []


def test_a_search_returns_at_most_top_k_paragraphs(search):
    assert len(search("a", "the", top_k=1).artifact) == 1


def test_the_model_reads_each_paragraph_with_its_id_and_section(search):
    assert search("a", "training days").content == (
        '<paragraph id="a:s01:p000" section="Experiments ::: Setup">\n'
        "Training took two days.\n"
        "</paragraph>"
    )
    # This one has no section name.
    assert search("a", "fifteen").content == (
        '<paragraph id="a:s00:p000">\nThe seed lexicon has fifteen words.\n</paragraph>'
    )


def test_a_search_that_finds_nothing_says_so(search):
    assert "Try other words" in search("a", "trees").content
    assert as_text([]) == search("a", "trees").content

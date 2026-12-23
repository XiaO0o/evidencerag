import pytest

# LangChain is an extra: without it, this file is skipped.
pytest.importorskip("langchain")

from langchain.agents import create_agent
from langchain.messages import AIMessage, ToolCall
from langchain.tools import tool
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel


class FakeModel(GenericFakeChatModel):
    """Gives prepared replies in order, so the test needs no key and costs nothing."""

    def bind_tools(self, tools, **kwargs):
        return self


@tool
def search_paper(query: str) -> str:
    """Search the paper for paragraphs about the query."""
    return "The dataset has 3600 comments."


def test_agent_runs_the_tool_then_answers():
    # The first reply asks for search_paper, with the query "dataset size".
    first_reply = AIMessage(
        content="",
        tool_calls=[
            ToolCall(name="search_paper", args={"query": "dataset size"}, id="call_1")
        ],
    )
    # The second reply asks for no tool, so the loop ends. It says "3600 comments".
    second_reply = AIMessage(content="3600 comments")
    model = FakeModel(messages=iter([first_reply, second_reply]))

    # The agent has this model and one tool, search_paper.
    agent = create_agent(model, tools=[search_paper])

    result = agent.invoke(
        {"messages": [{"role": "user", "content": "How large is the dataset?"}]}
    )

    # The types of the four messages, in order.
    assert [message.type for message in result["messages"]] == [
        "human",
        "ai",
        "tool",
        "ai",
    ]
    # The tool really ran: what it returned is in the list.
    assert result["messages"][2].content == "The dataset has 3600 comments."
    assert result["messages"][-1].content == "3600 comments"

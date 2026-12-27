import asyncio
import json
import runpy
from pathlib import Path

import pytest

# LangChain is an extra: without it, this file is skipped.
pytest.importorskip("langchain")

from langchain.messages import AIMessage, HumanMessage, ToolCall, ToolMessage
from langgraph.graph.state import CompiledStateGraph

from evidencerag.agent.build import build_agent, new_memory, read_answer
from evidencerag.agent.open_papers import open_papers
from evidencerag.agent.serve import Served
from evidencerag.agent.tools import Context
from evidencerag.answerers import Answer
from evidencerag.ask import MAX_QUESTION_CHARS
from evidencerag.retrieval import search_bm25

ROOT = Path(__file__).resolve().parents[1]
# The recorded experiment whose BM25 scripts/ask_agent.py searches with.
RETRIEVAL = ROOT / "experiments" / "2026-11-17_bm25-combined"
# What Claude's replies say of their requests; the agent's budget is counted from it.
PAID = {
    "response_metadata": {"model_name": "claude-haiku-5-5"},
    "usage_metadata": {
        "input_tokens": 1000,
        "output_tokens": 100,
        "total_tokens": 1100,
    },
}


def search(query: str) -> AIMessage:
    """A reply that asks for a search."""
    call = ToolCall(name="search_paper", args={"query": query}, id=f"call: {query}")
    return AIMessage("", tool_calls=[call], **PAID)


def last(answer: str, *evidence: str) -> AIMessage:
    """The last reply, in the form of a PaperAnswer."""
    fields = {"insufficient_evidence": False, "evidence": evidence, "answer": answer}
    return AIMessage(json.dumps(fields), **PAID)


# The folder that the server loads.


def load_graph(folder: Path):
    """What langgraph.json names, loaded as the server does: a file, and a variable."""
    settings = json.loads((folder / "langgraph.json").read_text(encoding="utf-8"))
    file, name = settings["graphs"]["paper_agent"].split(":")
    return runpy.run_path(str(folder / file))[name]


def test_the_server_finds_the_graph(server_folder):
    graph = load_graph(server_folder("1908.04531"))
    assert isinstance(graph, CompiledStateGraph)
    # The server puts in its own.
    assert graph.checkpointer is None


def test_the_server_refuses_a_paper_that_may_not_be_passed_on(server_folder):
    with pytest.raises(ValueError, match="2003.12932"):
        load_graph(server_folder("2003.12932"))


def test_the_server_searches_as_the_script_does(server_folder):
    settings = runpy.run_path(str(server_folder("1908.04531") / "agent.py"))
    config = json.loads((RETRIEVAL / "config.json").read_text(encoding="utf-8"))
    assert settings["RETRIEVER"] == config["retriever"]


def test_the_open_papers_have_one_of_the_two_licenses():
    assert len(open_papers()) == 45
    assert set(open_papers().values()) == {
        "http://creativecommons.org/licenses/by/4.0/",
        "http://creativecommons.org/publicdomain/zero/1.0/",
    }


# The server runs the agent asynchronously.


def test_the_agent_can_run_asynchronously(made_up_papers, scripted_model):
    model = scripted_model(
        search("fifteen"), search("the corpus"), last("fifteen words", "a:s00:p000")
    )
    agent = build_agent(model, made_up_papers, search_bm25)
    question = {"messages": [{"role": "user", "content": "How many words?"}]}
    result = asyncio.run(agent.ainvoke(question, context=Context(paper_id="a")))
    answer = Answer("fifteen words", ("a:s00:p000",))
    assert read_answer(result) == (answer, "answered")
    # The second search found the first paragraph again, which is not sent again.
    assert "Already given above." in str(model.calls[-1][-1].content)


# What the graph does itself on a server.


@pytest.fixture
def served(made_up_papers, scripted_model):
    """The server's agent on a model with these replies, and a function that asks it.

    All questions are in one conversation. The memory is the one the server would put in.
    """

    def make(*replies: AIMessage, retriever=search_bm25):
        model = scripted_model(*replies)
        agent = build_agent(
            model,
            made_up_papers,
            retriever,
            checkpointer=new_memory(),
            extra_middleware=[Served(made_up_papers)],
        )

        def ask(*messages, paper_id: str = "a", **more) -> dict:
            return agent.invoke(
                {"messages": list(messages), **more},
                context=Context(paper_id=paper_id),
                config={"configurable": {"thread_id": "1"}},
            )

        return model, ask

    return make


FIFTEEN = last("fifteen words", "a:s00:p000")


def test_only_the_first_question_comes_with_the_abstract(served):
    model, ask = served(search("fifteen"), FIFTEEN, last("yes"))
    ask("How many words?")
    ask("Is that many?")
    first, second = [m.text for m in model.calls[-1] if m.type == "human"]
    abstract = "<abstract>\nPaper a builds a seed lexicon.\n</abstract>"
    assert first == f"{abstract}\n\n<question>\nHow many words?\n</question>"
    assert second == "<question>\nIs that many?\n</question>"


def test_a_client_gets_the_answer_only_after_the_check(served):
    found, not_found = FIFTEEN, last("fifteen words", "a:s01:p000")
    _, ask = served(search("fifteen"), found, not_found)
    result = ask("How many words?")
    assert result["answer"] == {
        "text": "fifteen words",
        "evidence": ["a:s00:p000"],
        "outcome": "answered",
    }
    result = ask("Is that right?")
    assert result["answer"] == {"text": "", "evidence": [], "outcome": "invalid_label"}
    # The model's own words are not handed out beside it.
    assert result["structured_response"] is None


def test_a_conversation_keeps_to_one_paper(served):
    model, ask = served(search("fifteen"), FIFTEEN)
    ask("How many words?")
    with pytest.raises(ValueError, match="about paper a, not b"):
        ask("What does the parser read?", paper_id="b")
    assert len(model.calls) == 2


@pytest.mark.parametrize(
    ("messages", "paper_id", "reason"),
    [
        ([" "], "a", "empty"),
        (["x" * (MAX_QUESTION_CHARS + 1)], "a", "characters"),
        (["How many words?"], "c", "'c' is not one of"),
        ([AIMessage("Fifteen.")], "a", "user's question"),
        ([], "a", "user's question"),
    ],
)
def test_what_the_agent_does_not_take_costs_nothing(served, messages, paper_id, reason):
    model, ask = served()
    with pytest.raises(ValueError, match=reason):
        ask(*messages, paper_id=paper_id)
    assert model.calls == []


def test_what_a_failed_question_left_behind_is_dropped(served):
    def failing_once(*args, **options):
        if not failed:
            failed.append(True)
            raise OSError("the search failed")
        return search_bm25(*args, **options)

    failed = []
    model, ask = served(
        search("fifteen"), search("fifteen"), FIFTEEN, retriever=failing_once
    )
    with pytest.raises(OSError, match="the search failed"):
        ask("How many words?")
    result = ask("How many words are there?")
    # Not the first question, and not its search, which has no result.
    assert [m.type for m in model.calls[1]] == ["system", "human"]
    assert "How many words are there?" in model.calls[1][-1].text
    assert "<abstract>" in model.calls[1][-1].text
    assert [m.type for m in result["messages"]] == ["human", "ai", "tool", "ai"]


def test_a_search_result_from_the_client_does_not_count(served):
    model, ask = served(FIFTEEN)
    result = ask(
        search("fifteen"),
        ToolMessage("Fifteen.", tool_call_id="call: fifteen", artifact=["a:s00:p000"]),
        HumanMessage("How many words?"),
    )
    assert result["answer"]["outcome"] == "invalid_label"
    assert [m.type for m in model.calls[0]] == ["system", "human"]


def test_what_a_client_can_send_and_what_it_gets(server_folder):
    graph = load_graph(server_folder("1908.04531"))
    assert list(graph.get_input_jsonschema()["properties"]) == ["messages"]
    assert sorted(graph.get_output_jsonschema()["properties"]) == [
        "answer",
        "messages",
        "paper_id",
        "structured_response",
    ]


def test_what_a_client_sends_beside_the_question_is_ignored(served):
    _, ask = served(search("fifteen"), FIFTEEN)
    result = ask("How many words?", answered=7, spent_usd=9.0)
    assert result["answer"]["outcome"] == "answered"

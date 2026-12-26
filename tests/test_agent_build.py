import json

import pytest

# LangChain is an extra: without it, this file is skipped.
pytest.importorskip("langchain")

from langchain.messages import AIMessage, ToolCall

from evidencerag.agent.build import SYSTEM_PROMPT, build_agent, read_answer
from evidencerag.agent.tools import NOTHING_FOUND, Context
from evidencerag.answerers import REFUSED, Answer
from evidencerag.claude_answers import PROMPTS
from evidencerag.retrieval import search_bm25

# What Claude's replies say of their requests; the agent's budget is counted from it.
PAID = {
    "response_metadata": {"model_name": "claude-haiku-5-5"},
    "usage_metadata": {
        "input_tokens": 1000,
        "output_tokens": 100,
        "total_tokens": 1100,
    },
}


def search(*queries: str, argument: str = "query") -> AIMessage:
    """A reply that asks for a search, or for several at once."""
    calls = [
        ToolCall(name="search_paper", args={argument: query}, id=f"call: {query}")
        for query in queries
    ]
    return AIMessage("", tool_calls=calls, **PAID)


def last(answer: str = "", evidence: tuple = (), insufficient: bool = False):
    """The last reply, in the form of a PaperAnswer."""
    fields = {
        "insufficient_evidence": insufficient,
        "evidence": list(evidence),
        "answer": answer,
    }
    return AIMessage(json.dumps(fields), **PAID)


@pytest.fixture
def ask(made_up_papers, scripted_model):
    """Asks the agent about paper a, on a model that gives these replies.

    Returns the model and what the agent returned.
    """

    def run(*replies: AIMessage):
        model = scripted_model(*replies)
        agent = build_agent(model, made_up_papers, search_bm25)
        result = agent.invoke(
            {"messages": [{"role": "user", "content": "How many words?"}]},
            context=Context(paper_id="a"),
        )
        return model, result

    return run


def test_the_answer_and_its_citations_are_read(ask):
    _, result = ask(search("fifteen"), last("fifteen words", ["a:s00:p000"]))
    answer = Answer("fifteen words", ("a:s00:p000",))
    assert read_answer(result) == (answer, "answered")


def test_a_paragraph_from_any_search_can_be_cited(ask):
    _, result = ask(
        search("fifteen"),
        search("days"),
        last("fifteen words", ["a:s01:p000", "a:s00:p000", "a:s01:p000"]),
    )
    # A repeated citation is counted once.
    answer = Answer("fifteen words", ("a:s01:p000", "a:s00:p000"))
    assert read_answer(result) == (answer, "answered")


@pytest.mark.parametrize("cited", ["a:s01:p000", "b:s00:p000", "P1"])
def test_a_citation_the_tool_did_not_return_is_a_refusal(ask, cited):
    # The first is a paragraph of the paper, but no search returned it.
    _, result = ask(search("fifteen"), last("fifteen", ["a:s00:p000", cited]))
    assert read_answer(result) == (REFUSED, "invalid_label")


def test_a_search_that_failed_returned_nothing(ask):
    # A wrong argument: the model is told so, and that message has no artifact.
    _, result = ask(
        search("fifteen", argument="words"),
        search("fifteen"),
        last("fifteen", ["a:s00:p000"]),
    )
    assert next(m.artifact for m in result["messages"] if m.type == "tool") is None
    assert read_answer(result) == (Answer("fifteen", ("a:s00:p000",)), "answered")


def results(messages) -> list[list[str]]:
    """The searches' results among these messages: the text of each block."""
    return [
        [block["text"] for block in message.content]
        for message in messages
        if message.type == "tool"
    ]


LEXICON = (
    '<paragraph id="a:s00:p000">\nThe seed lexicon has fifteen words.\n</paragraph>'
)
CORPUS = '<paragraph id="a:s00:p001">\nThe corpus is web text.\n</paragraph>'
LEXICON_AGAIN = '<paragraph id="a:s00:p000">Already given above.</paragraph>'


@pytest.mark.parametrize(
    "searches",
    [
        # One after the other, and both at once.
        [search("fifteen"), search("the corpus")],
        [search("fifteen", "the corpus")],
    ],
)
def test_a_paragraph_found_again_is_named_but_not_sent_again(ask, searches):
    model, result = ask(*searches, last("fifteen words", ["a:s00:p000"]))
    assert results(model.calls[-1]) == [[LEXICON], [CORPUS, LEXICON_AGAIN]]
    # The conversation keeps what the tool returned.
    assert results(result["messages"]) == [[LEXICON], [CORPUS, LEXICON]]
    assert read_answer(result)[1] == "answered"


def test_a_search_that_found_nothing_is_sent_as_it_is(ask):
    model, _ = ask(search("trees"), last(insufficient=True))
    assert model.calls[-1][-1].text == NOTHING_FOUND


def test_declined_empty_and_uncited_answers_are_told_apart(ask):
    _, result = ask(search("trees"), last(insufficient=True))
    assert read_answer(result) == (REFUSED, "declined")
    _, result = ask(search("fifteen"), last(" ", ["a:s00:p000"]))
    assert read_answer(result) == (REFUSED, "empty_answer")
    _, result = ask(search("fifteen"), last("fifteen"))
    assert read_answer(result) == (Answer("fifteen"), "answered_uncited")


def test_the_model_gets_the_prompt_and_the_form_of_the_answer(ask):
    model, _ = ask(search("fifteen"), last("fifteen", ["a:s00:p000"]))
    # The system prompt comes first in every call.
    assert [call[0].type for call in model.calls] == ["system", "system"]
    assert model.calls[0][0].content == SYSTEM_PROMPT
    # The form is the provider's structured output, and not a second tool.
    assert model.tool_names == ["search_paper"]
    form = model.options["response_format"]["json_schema"]["schema"]
    assert form["required"] == ["insufficient_evidence", "evidence", "answer"]
    assert form["properties"]["evidence"]["items"] == {"type": "string"}
    assert form["properties"]["answer"]["type"] == "string"
    assert all("description" in field for field in form["properties"].values())


def test_the_rules_for_answering_are_those_of_the_baseline():
    heading = "\n\nHow to answer:\n"
    assert SYSTEM_PROMPT.split(heading)[1] == PROMPTS["v1"].split(heading)[1]

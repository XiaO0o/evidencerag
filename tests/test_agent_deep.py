import json
from itertools import pairwise
from pathlib import Path

import pytest

# Deep Agents is an extra of its own: without it, this file is skipped.
pytest.importorskip("deepagents")

from deepagents.backends import FilesystemBackend
from deepagents.middleware.skills import SkillsMiddleware
from langchain.messages import AIMessage, ToolCall
from langchain_anthropic import ChatAnthropic
from langchain_core.outputs import ChatGeneration, ChatResult

from evidencerag.agent import deep
from evidencerag.agent.build import new_memory
from evidencerag.agent.middleware import reply_cost
from evidencerag.agent.run import MODEL, ask_agent
from evidencerag.answerers import REFUSED, Answer
from evidencerag.retrieval import search_bm25

FOLDER = Path(__file__).parents[1] / deep.FOLDER
SKILL = "/agent/skills/paper-brief/SKILL.md"
QUESTION = "How many words?"
BRIEF = "Write a brief of this paper."


def reply(content="", *calls: ToolCall, stop="end_turn") -> AIMessage:
    """A reply as Claude's come back: text, or calls of tools."""
    return AIMessage(
        content,
        tool_calls=list(calls),
        response_metadata={"model_name": MODEL, "stop_reason": stop},
        usage_metadata={
            "input_tokens": 1000,
            "output_tokens": 100,
            "total_tokens": 1100,
        },
    )


def call(tool: str, **args) -> ToolCall:
    return ToolCall(name=tool, args=args, id=f"{tool} {args}")


def search(query: str) -> AIMessage:
    return reply("", call("search_paper", query=query))


def last(*points: tuple[str, str, list[str]]) -> AIMessage:
    """The last reply, with these points: heading, text and evidence."""
    keys = ("heading", "text", "evidence")
    return reply(
        json.dumps({"points": [dict(zip(keys, p, strict=True)) for p in points]})
    )


FIFTEEN = last(("", "fifteen words", ["a:s00:p000"]))


@pytest.fixture
def talk(made_up_papers):
    """A deep agent on a Claude that gives these replies, and how to ask it questions.

    Returns the requests it would have sent, and ask(question). Nothing is sent.
    """

    def start(*replies: AIMessage, folder=FOLDER, **options):
        sent = []
        given = iter(replies)

        class Claude(ChatAnthropic):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                sent.append(self._get_request_payload(messages, stop=stop, **kwargs))
                return ChatResult(generations=[ChatGeneration(message=next(given))])

        agent = deep.build_deep_agent(
            Claude(model=MODEL, api_key="none"),
            made_up_papers,
            search_bm25,
            folder=folder,
            checkpointer=new_memory(deep.Points),
            **options,
        )

        def ask(question=QUESTION, **approval):
            return ask_agent(
                agent,
                made_up_papers,
                "a",
                question,
                read=deep.read_points,
                **approval,
            )

        return sent, ask

    return start


def system(request: dict) -> str:
    """The system prompt of a request."""
    return "".join(block["text"] for block in request["system"])


def load_skills() -> list[dict]:
    """The names and descriptions of the skills, as the harness reads them."""
    backend = FilesystemBackend(root_dir=FOLDER, virtual_mode=True)
    loader = SkillsMiddleware(backend=backend, sources=["/skills/"])
    return loader.before_agent({"messages": []}, None, {})["skills_metadata"]


def skill_body() -> str:
    """What the skill's SKILL.md says after its name and description."""
    text = (FOLDER / "skills/paper-brief/SKILL.md").read_text(encoding="utf-8")
    return text.split("---\n", 2)[2].strip()


def test_a_question_is_answered_with_its_citation(talk):
    _, ask = talk(search("fifteen"), FIFTEEN)
    run = ask()
    answer = Answer("- fifteen words [a:s00:p000]", ("a:s00:p000",))
    assert (run.answer, run.outcome) == (answer, "answered")
    assert run.cost_usd == pytest.approx(2 * reply_cost(reply()))


def test_the_model_can_search_and_read_files_and_nothing_else(talk):
    # The harness has seven more tools: six that list, find, write and delete files, and
    # one that hands work to a subagent.
    sent, ask = talk(search("fifteen"), FIFTEEN)
    ask()
    assert [tool["name"] for tool in sent[0]["tools"]] == ["read_file", "search_paper"]


def test_only_the_agents_folder_can_be_read(talk, tmp_path):
    folder = tmp_path / "agent"
    folder.mkdir()
    (folder / "instructions.md").write_text("A rule.\n", encoding="utf-8")
    (folder / "skills").mkdir()
    secret = tmp_path / ".env"
    secret.write_text("KEY=made up\n", encoding="utf-8")
    paths = [str(secret), "/agent/../.env", "../.env", "/agent" + str(secret)]
    sent, ask = talk(
        reply("", *[call("read_file", file_path=path) for path in paths]),
        reply("", call("read_file", file_path="/agent/instructions.md")),
        FIFTEEN,
        folder=folder,
    )
    results = [m for m in ask().messages if m.type == "tool"]
    assert [m.status for m in results] == ["error"] * 4 + ["success"]
    assert "A rule." in results[-1].text
    assert "made up" not in json.dumps(sent)


def test_the_limits_of_the_other_agent_hold(talk):
    searches = [search(f"fifteen {n}") for n in range(50)]
    sent, ask = talk(*searches, budget_usd=1)
    run = ask()
    assert (run.answer, run.outcome) == (REFUSED, "too_many_rounds")
    assert len(sent) == deep.MAX_REQUESTS
    sent, ask = talk(*searches, budget_usd=3 * reply_cost(reply()))
    run = ask()
    assert (run.answer, run.outcome) == (REFUSED, "over_budget")
    assert len(sent) == 3


def test_it_asks_before_it_sends(talk):
    sent, ask = talk(search("fifteen"), FIFTEEN, ask_first=True)
    assert ask().outcome == "not_approved"
    assert sent == []
    asked = []
    run = ask(approve=lambda what: asked.append(what["question"]) or True)
    assert run.outcome == "answered"
    assert asked == [
        f"Send it? That is at most {deep.MAX_REQUESTS} paid requests.",
    ]


def test_the_harness_can_load_every_skill(caplog):
    # When it skips a SKILL.md or shortens a description, it only writes a warning.
    names = [skill["name"] for skill in load_skills()]
    assert names == sorted(
        path.parent.name for path in FOLDER.glob("skills/*/SKILL.md")
    )
    assert caplog.messages == []


def test_a_question_does_not_load_the_skill(talk):
    [skill] = load_skills()
    sent, ask = talk(search("fifteen"), FIFTEEN)
    ask()
    rules = (FOLDER / "instructions.md").read_text(encoding="utf-8").strip()
    for request in sent:
        # The instructions are there as a whole, the skill with its name and description.
        assert rules in system(request)
        assert f"**{skill['name']}**: {skill['description']}" in system(request)
        assert SKILL in system(request)
        assert skill_body().splitlines()[-1] not in json.dumps(request)


def test_the_skill_is_read_for_a_brief_and_the_start_of_the_request_stays(talk):
    sent, ask = talk(
        search("fifteen"),
        FIFTEEN,
        reply("", call("read_file", file_path=SKILL)),
        last(("Data", "The lexicon has fifteen words.", ["a:s00:p000"])),
    )
    ask()
    run = ask(BRIEF)
    # The model gets the instructions as the result of its call.
    result = next(m for m in run.messages if m.type == "tool")
    assert skill_body() in result.text
    # The system prompt does not change, so the cache still fits.
    for before, after in pairwise(sent):
        assert (after["tools"], after["system"]) == (before["tools"], before["system"])
        assert after["messages"][: len(before["messages"])] == before["messages"]


def test_every_point_of_a_brief_is_checked(talk):
    _, ask = talk(
        reply(
            "",
            call("search_paper", query="fifteen"),
            call("search_paper", query="days"),
        ),
        last(
            ("Data", "The lexicon has fifteen words.", ["a:s00:p000"]),
            ("Data", "It was checked by hand.", []),
            ("Data", "The corpus is web text.", ["a:s00:p000", "a:s00:p001"]),
            ("Method", "Training took two days.", ["a:s01:p000", "a:s00:p000"]),
            ("Results", "It beats the others.", ["a:s00:p001"]),
        ),
    )
    run = ask(BRIEF)
    assert run.outcome == "answered"
    assert run.answer.evidence == ("a:s00:p000", "a:s01:p000")
    assert run.answer.text == (
        "## Data\n\n- The lexicon has fifteen words. [a:s00:p000]\n\n"
        "## Method\n\n- Training took two days. [a:s01:p000, a:s00:p000]\n\n"
        "Left out, because no search found what they cite: 3."
    )


@pytest.mark.parametrize(
    ("points", "outcome"),
    [
        ([], "declined"),
        ([("", "It beats the others.", ["a:s00:p001"])], "invalid_label"),
    ],
)
def test_a_reply_without_a_point_that_holds_is_a_refusal(talk, points, outcome):
    _, ask = talk(search("fifteen"), last(*points))
    run = ask()
    assert (run.answer, run.outcome) == (REFUSED, outcome)


@pytest.mark.parametrize(
    ("content", "stop", "outcome"),
    [
        ('{"points', "max_tokens", "max_tokens"),
        ("", "refusal", "safety_refusal"),
        ("fifteen words", "end_turn", "invalid_reply"),
    ],
)
def test_a_last_reply_that_cannot_be_read_is_a_refusal(talk, content, stop, outcome):
    _, ask = talk(search("fifteen"), reply(content, stop=stop))
    run = ask()
    assert (run.answer, run.outcome) == (REFUSED, outcome)

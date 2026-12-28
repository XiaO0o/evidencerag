import json
import runpy
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import parse_qs
from uuid import uuid4

import pytest

# LangChain is an extra: without it, this file is skipped.
pytest.importorskip("langchain")

from anthropic import AnthropicError
from langchain.messages import AIMessage, ToolCall
from langchain_anthropic import ChatAnthropic
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tracers.langchain import wait_for_all_tracers
from langsmith.utils import get_env_var

from evidencerag import answer_scoring as scoring
from evidencerag.agent import evaluate, run, tracing
from evidencerag.agent.answers import Answers, OtherVersion
from evidencerag.agent.build import build_agent
from evidencerag.retrieval import search_bm25

# LangSmith's library warns of what it does itself. As errors, these two warnings would
# stop an experiment that is not uploaded, and lose the shares of one that is.
pytestmark = [
    pytest.mark.filterwarnings("ignore:'upload_runs' parameter is in beta"),
    pytest.mark.filterwarnings("ignore:The following arguments are no longer used"),
]

ROOT = Path(__file__).resolve().parents[1]
AGENT_TAG = str(uuid4())
NOW = "2027-01-01T00:00:00Z"


def answer(**given) -> dict:
    """An annotator's answer, as in the processed annotations."""
    evidence = given.pop("evidence", [])
    return {
        "unanswerable": False,
        "extractive_spans": [],
        "yes_no": None,
        "free_form_answer": "",
        "evidence": [{"text": text} for text in evidence],
    } | given


def question(name: str, paper_id: str, *answers: dict) -> dict:
    return {
        "question_id": name,
        "paper_id": paper_id,
        "question": f"What about {name}?",
        "answers": list(answers),
    }


FIFTEEN = "The seed lexicon has fifteen words."
# The ID of that paragraph.
FIRST = "a:s00:p000"
SPAN = answer(extractive_spans=["fifteen words"], evidence=[FIFTEEN])
FREE = answer(free_form_answer="It has 15.", evidence=[FIFTEEN, "Method"])
NOTHING = answer(unanswerable=True)
QUESTIONS = [
    question("size", "a", SPAN),
    question("both", "a", FREE, SPAN),
    question("missing", "b", NOTHING),
    question("trees", "b", answer(yes_no=True, evidence=["The parser reads trees."])),
]


def given(answer: str = "", *cited: str) -> dict:
    """What the agent gives for a question. Without an answer, it declined."""
    return {"answer": answer, "evidence": list(cited)}


def kept_run(name: str, answer: str = "", *cited: str) -> dict:
    """What scripts/trace_questions.py keeps of a question that it asked."""
    return given(answer, *cited) | {
        "question_id": name,
        "thread_id": f"a/{name}",
        "outcome": "answered" if answer else "declined",
        "usage": {"claude-made-up": {"input_tokens": 1000}},
        "cost_usd": 0.001,
    }


# The answers to the questions about paper a. The second one was declined.
RUNS = [kept_run("size", "Fifteen words in the lexicon", FIRST), kept_run("both")]


def reply(answer: str = "", *cited: str, search: str | None = None) -> AIMessage:
    """A reply as Claude's come back, for $0.00015: a search, or the last one."""
    last = {"insufficient_evidence": not answer, "evidence": cited, "answer": answer}
    search_call = ToolCall(name="search_paper", args={"query": search}, id="call")
    return AIMessage(
        "" if search else json.dumps(last),
        tool_calls=[search_call] if search else [],
        response_metadata={"model_name": run.MODEL, "stop_reason": "end_turn"},
        usage_metadata={
            "input_tokens": 1000,
            "output_tokens": 100,
            "total_tokens": 1100,
        },
    )


def claude(*replies: AIMessage) -> tuple[ChatAnthropic, list]:
    """Claude's chat model, but with these replies, and the list of what it is asked."""
    asked = []

    class Claude(ChatAnthropic):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            asked.append(messages)
            message = replies[len(asked) - 1]
            return ChatResult(generations=[ChatGeneration(message=message)])

    return Claude(model=run.MODEL, api_key="sk-ant-made-up"), asked


# What Claude replies to the same questions, if it is asked now: it searches and answers
# the first one, and declines the second.
REPLIES = [reply(search="lexicon"), reply("fifteen words", FIRST), reply()]

# How LangSmith's library is told to send traces: many in one body of JSON.
HOW_TO_SEND = {
    "use_multipart_endpoint": False,
    "size_limit": 100,
    "scale_up_nthreads_limit": 1,
    "scale_up_qsize_trigger": 1000,
    "scale_down_nempty_trigger": 4,
}


class StandInHandler(BaseHTTPRequestHandler):
    """LangSmith's datasets and experiments, as far as they are used here."""

    def do_GET(self):
        path, _, query = self.path.partition("?")
        asked = parse_qs(query)
        if path == "/info":
            self.give({"batch_ingest_config": HOW_TO_SEND})
        elif path == "/api/v1/agents/evidencerag":
            self.give({"id": "evidencerag", "tag_value_id": AGENT_TAG})
        elif path == "/datasets":
            self.give([d for d in self.server.datasets if [d["name"]] == asked["name"]])
        elif path == "/examples":
            first, most = int(asked["offset"][0]), int(asked["limit"][0])
            splits = asked.get("splits")
            found = [
                example
                for example in self.server.examples
                if [example["dataset_id"]] == asked["dataset"]
                and (splits is None or example["split"] in splits)
            ]
            self.give(found[first : first + most])
        elif path.startswith("/sessions/"):
            self.give(self.server.experiment)
        else:
            self.give([])

    def do_POST(self):
        sent = json.loads(self.rfile.read(int(self.headers["content-length"])))
        self.server.posts.append((self.path, sent))
        if self.path == "/datasets":
            made = sent | {"id": str(uuid4()), "created_at": NOW}
            self.server.datasets.append(made)
            self.give(made)
        elif self.path == "/examples/bulk":
            now = {"created_at": NOW, "modified_at": NOW}
            made = [example | now | {"id": str(uuid4())} for example in sent]
            self.server.examples += made
            self.give(made)
        elif self.path.startswith("/sessions"):
            # An experiment. It is made, and changed when it ends.
            self.server.experiment |= {k: v for k, v in sent.items() if v is not None}
            self.give(self.server.experiment)
        else:
            # Its traces and its scores.
            self.give({})

    do_PATCH = do_POST

    def give(self, value):
        body = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        """Nothing: the test shows what goes wrong."""


@pytest.fixture(autouse=True)
def open_papers(monkeypatch):
    """Of the made-up papers, a and b are open. The agent may be improved with a."""
    monkeypatch.setattr(tracing, "open_papers", lambda: {"a": "CC BY", "b": "CC0"})
    monkeypatch.setattr(evaluate, "OUTSIDE_SAMPLE", {"a"})


@pytest.fixture
def examples(made_up_papers) -> list[dict]:
    return [evaluate.example(q, made_up_papers[q["paper_id"]]) for q in QUESTIONS]


@pytest.fixture
def langsmith(monkeypatch):
    """The stand-in, running on this computer."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), StandInHandler)
    server.posts, server.datasets, server.examples = [], [], []
    server.experiment = {"tenant_id": str(uuid4())}
    Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    monkeypatch.setenv("LANGSMITH_ENDPOINT", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2-made-up")
    get_env_var.cache_clear()
    tracing.client.cache_clear()
    yield server
    if tracing.client.cache_info().currsize:
        tracing.client().close()
    tracing.client.cache_clear()
    server.shutdown()
    server.server_close()
    monkeypatch.undo()
    get_env_var.cache_clear()


def test_the_agent_is_given_the_paper_and_the_question_and_nothing_else(examples):
    assert examples[0]["inputs"] == {"paper_id": "a", "question": "What about size?"}


def test_the_evaluators_are_given_what_every_annotator_answered(examples):
    # The paragraph is given by its ID. The name of a section has none.
    assert examples[1]["reference_outputs"] == {
        "answers": [
            {
                "answer": "It has 15.",
                "evidence": ["a:s00:p000", "Method"],
                "type": "abstractive",
            },
            {
                "answer": "fifteen words",
                "evidence": ["a:s00:p000"],
                "type": "extractive",
            },
        ]
    }


def test_the_questions_to_compare_on_are_kept_apart(examples):
    splits = [example["split"] for example in examples]
    assert splits == ["practice", "practice", "comparison", "comparison"]


def test_an_example_says_which_question_it_is_and_of_which_kind(examples):
    kinds = [example["metadata"]["answer_type"] for example in examples]
    assert kinds == ["extractive", "abstractive or extractive", "none", "boolean"]
    assert examples[3]["metadata"]["question_id"] == "trees"


@pytest.mark.parametrize(
    "cited",
    [[], ["a:s00:p000"], ["a:s00:p000", "a:s01:p000"], ["a:s00:p001"]],
)
def test_the_ids_give_the_same_scores_as_the_texts(examples, made_up_papers, cited):
    # The baseline compares the texts of the paragraphs, as QASPER's own script does.
    texts = {unit["paragraph_id"]: unit["text"] for unit in made_up_papers["a"]}
    by_text = [
        scoring.reference(a | {"evidence": [entry["text"] for entry in a["evidence"]]})
        for a in QUESTIONS[1]["answers"]
    ]
    by_id = examples[1]["reference_outputs"]["answers"]
    expected = scoring.score("fifteen", [texts[place] for place in cited], by_text)
    assert scoring.score("fifteen", cited, by_id) == expected


def test_a_paper_that_is_not_open_does_not_get_into_the_dataset(made_up_papers):
    with pytest.raises(tracing.NotOpen, match="'c' cannot be traced"):
        evaluate.example(question("layers", "c", NOTHING), made_up_papers["a"])


def test_the_dataset_is_made_under_the_agent_and_filled(langsmith, examples):
    assert evaluate.upload(examples) == 4
    [dataset] = langsmith.datasets
    assert dataset["name"] == "qasper-open-papers"
    assert dataset["tag_value_ids"] == [AGENT_TAG]
    sent = [
        {
            "inputs": example["inputs"],
            "reference_outputs": example["outputs"],
            "split": example["split"],
            "metadata": example["metadata"],
        }
        for example in langsmith.examples
    ]
    assert sent == examples


def test_a_question_that_is_there_is_not_sent_again(langsmith, examples):
    # The first time, only one got there.
    assert evaluate.upload(examples[:1]) == 1
    assert evaluate.upload(examples) == 3
    assert evaluate.upload(examples) == 0
    assert (len(langsmith.datasets), len(langsmith.examples)) == (1, 4)


def test_the_script_uploads_the_questions_about_open_papers(
    langsmith, made_up_corpus, monkeypatch, tmp_path, capsys
):
    # Paper b is not open now, so its questions stay here.
    monkeypatch.setattr(tracing, "open_papers", lambda: {"a": "CC BY"})
    monkeypatch.setattr("evidencerag.agent.open_papers.open_papers", lambda: {"a": ""})
    for name, rows in {
        "corpus": made_up_corpus["train"],
        "annotations": QUESTIONS,
    }.items():
        lines = "".join(json.dumps(row) + "\n" for row in rows)
        (tmp_path / f"{name}-train.jsonl").write_text(lines, encoding="utf-8")
    # Not in the repository: there, the script would read the real .env.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["upload_dataset.py", "--processed", "."])
    runpy.run_path(str(ROOT / "scripts" / "upload_dataset.py"), run_name="__main__")
    assert "qasper-open-papers: 2 questions, 2 of them new." in capsys.readouterr().out
    assert {example["inputs"]["paper_id"] for example in langsmith.examples} == {"a"}


def test_an_answer_is_scored_against_the_annotators_answer(examples):
    # It has both words of "fifteen words", and two more: "the" does not count.
    outputs = given("Fifteen words in the lexicon", "a:s00:p000")
    assert evaluate.f1_scores(outputs, examples[0]["reference_outputs"]) == [
        {"key": "answer_f1", "score": pytest.approx(2 / 3)},
        {"key": "evidence_f1", "score": 1.0},
    ]


def test_an_answer_is_scored_against_every_annotator_and_the_best_counts(examples):
    # The first one said "It has 15.", and the second one said "fifteen words".
    for answer in ("It has 15.", "fifteen words"):
        [answer_f1, _] = evaluate.f1_scores(
            given(answer), examples[1]["reference_outputs"]
        )
        assert answer_f1["score"] == 1.0


def test_declining_scores_only_if_the_paper_has_no_answer(examples):
    # The paper answers the question "size", and it does not answer "missing".
    for place, score in ((0, 0.0), (2, 1.0)):
        found = evaluate.f1_scores(given(), examples[place]["reference_outputs"])
        assert [result["score"] for result in found] == [score, score]


def test_the_words_of_an_answer_are_counted():
    assert evaluate.words(given("Fifteen words in the lexicon")) == 5
    assert evaluate.words(given()) == 0


def test_the_shares_that_were_declined_are_for_the_whole_experiment(examples):
    # One question has no answer in its paper, and three have one.
    outputs = [given(), given("15"), given(), given("Yes")]
    right = [example["reference_outputs"] for example in examples]
    assert evaluate.declined(outputs, right) == [
        {"key": "declined_unanswerable", "score": 1.0},
        {"key": "declined_answerable", "score": pytest.approx(1 / 3)},
    ]


def test_a_question_the_annotators_disagree_on_is_in_neither_share():
    disputed = {"answers": [evaluate.reference(a, {}) for a in (NOTHING, SPAN)]}
    answerable = {"answers": [evaluate.reference(SPAN, {})]}
    # No question here is without an answer, so there is no share of those.
    assert evaluate.declined([given(), given("15")], [disputed, answerable]) == [
        {"key": "declined_answerable", "score": 0.0}
    ]


def test_the_questions_of_one_split_are_read_from_the_dataset(langsmith, examples):
    evaluate.upload(examples)
    found = evaluate.questions("practice")
    assert [example.metadata["question_id"] for example in found] == ["size", "both"]


@pytest.fixture
def practice(langsmith, examples) -> list:
    """The two questions of the split "practice", read back from the dataset."""
    evaluate.upload(examples)
    langsmith.posts.clear()
    return evaluate.questions("practice")


def sent_to(langsmith, path: str) -> list[dict]:
    """What was sent to the pages of LangSmith that begin with `path`."""
    # LangChain has a client of its own, for traces that nobody set up.
    wait_for_all_tracers()
    tracing.client().flush(timeout=10)
    return [body for place, body in langsmith.posts if place.startswith(path)]


def test_an_experiment_scores_every_answer(practice):
    rows = evaluate.experiment(
        evaluate.kept(RUNS), practice, "test", upload=False, about={}
    )
    scores = {
        row["example"].metadata["question_id"]: {
            result.key: result.score for result in row["evaluation_results"]["results"]
        }
        for row in rows
    }
    assert scores == {
        "size": {"answer_f1": pytest.approx(2 / 3), "evidence_f1": 1, "words": 5},
        "both": {"answer_f1": 0, "evidence_f1": 0, "words": 0},
    }


def test_the_shares_of_an_experiment_are_kept_with_it(langsmith, practice, caplog):
    evaluate.experiment(evaluate.kept(RUNS), practice, "test", upload=True, about={})
    # The score of an answer is sent with the ID of its trace. A share has none.
    shares = [
        (score["key"], score["score"])
        for score in sent_to(langsmith, "/feedback")
        if not score.get("trace_id")
    ]
    assert shares == [("declined_answerable", 0.5)]
    # An evaluator that fails is only logged.
    assert not [record for record in caplog.records if record.levelname == "ERROR"]


def test_without_upload_nothing_is_sent(langsmith, practice):
    evaluate.experiment(evaluate.kept(RUNS), practice, "test", upload=False, about={})
    assert sent_to(langsmith, "/") == []


def test_an_uploaded_experiment_has_a_trace_and_scores_for_each_answer(
    langsmith, practice
):
    evaluate.experiment(
        evaluate.kept(RUNS), practice, "test", upload=True, about={"models": ["m"]}
    )
    made = sent_to(langsmith, "/sessions")[0]
    assert made["name"].startswith("test-")
    assert made["extra"]["metadata"]["models"] == ["m"]
    traces = [
        trace for body in sent_to(langsmith, "/runs/batch") for trace in body["post"]
    ]
    # One for each question, and none for the scores: LangSmith takes money for each.
    assert [trace["inputs"]["question"] for trace in traces] == [
        "What about size?",
        "What about both?",
    ]
    assert traces[0]["outputs"] == given("Fifteen words in the lexicon", FIRST) | {
        "outcome": "answered",
        "cost_usd": 0.001,
    }
    scores = [s for s in sent_to(langsmith, "/feedback") if s.get("trace_id")]
    assert [score["key"] for score in scores] == [
        "answer_f1",
        "evidence_f1",
        "words",
    ] * 2


def test_the_author_of_the_code_is_not_sent(langsmith, practice):
    evaluate.experiment(evaluate.kept(RUNS), practice, "test", upload=True, about={})
    commits = [
        body["extra"]["metadata"]["git"]
        for body in sent_to(langsmith, "/sessions")
        if body.get("extra")
    ]
    assert commits
    for commit in commits:
        assert "commit" in commit
        assert not {"author_name", "author_email"} & set(commit)


@pytest.fixture
def answers(tmp_path) -> Answers:
    """No answers yet, of one version of the agent."""
    return Answers(tmp_path / "new" / "test.json", {"prompt": "the first"})


@pytest.fixture
def live(made_up_papers, answers):
    """What asks the agent, if Claude gives these replies, and what Claude is asked."""

    def start(*replies: AIMessage, budget_usd: float = 1):
        model, asked = claude(*replies)
        agent = build_agent(model, made_up_papers, search_bm25)
        return evaluate.live(agent, made_up_papers, answers, budget_usd), asked

    return start


def test_an_experiment_can_ask_the_agent_itself(practice, live):
    target, asked = live(*REPLIES)
    rows = evaluate.experiment(target, practice, "test", upload=False, about={})
    assert [row["run"].outputs for row in rows] == [
        {
            "answer": "fifteen words",
            "evidence": [FIRST],
            "outcome": "answered",
            "cost_usd": pytest.approx(0.0003),
        },
        {
            "answer": "",
            "evidence": [],
            "outcome": "declined",
            "cost_usd": pytest.approx(0.00015),
        },
    ]
    # Each question begins a conversation, with the abstract of its paper.
    first, _, second = [messages[1].content for messages in asked]
    for message, question in (
        (first, "What about size?"),
        (second, "What about both?"),
    ):
        assert "Paper a builds a seed lexicon." in message
        assert question in message


def test_the_steps_of_the_agent_are_in_the_trace_of_its_question(
    langsmith, practice, live
):
    target, _ = live(*REPLIES)
    evaluate.experiment(target, practice, "test", upload=True, about={})
    records = [
        record for body in sent_to(langsmith, "/runs/batch") for record in body["post"]
    ]
    traces = [record for record in records if not record.get("parent_run_id")]
    # As before, there is one trace for each question: LangSmith takes money for each.
    assert [trace["inputs"]["question"] for trace in traces] == [
        "What about size?",
        "What about both?",
    ]
    steps = [
        [r["run_type"] for r in records if r["trace_id"] == trace["id"]]
        for trace in traces
    ]
    assert [(s.count("llm"), s.count("tool")) for s in steps] == [(2, 1), (1, 0)]
    # LangSmith puts together what has the same thread, and these are two conversations.
    graphs = [record for record in records if record["name"] == "LangGraph"]
    threads = {graph["extra"]["metadata"]["thread_id"] for graph in graphs}
    assert len(threads) == 2


def test_without_upload_the_steps_of_the_agent_are_not_sent_either(
    langsmith, practice, live
):
    target, _ = live(*REPLIES)
    evaluate.experiment(target, practice, "test", upload=False, about={})
    assert sent_to(langsmith, "/") == []


def test_what_the_searches_found_is_kept_with_the_answer(practice, live, answers):
    target, _ = live(*REPLIES)
    evaluate.experiment(target, practice, "test", upload=False, about={})
    first, second = answers.runs
    # The first question took a search and an answer. The second one was declined at once.
    assert (first["requests"], second["requests"]) == (2, 1)
    # Everything that was found is there, and not only what the answer cites.
    assert set(first["found"]) > set(first["evidence"]) == {FIRST}
    assert second["found"] == []


def test_an_answer_that_is_kept_is_not_paid_for_again(practice, live, answers):
    target, _ = live(*REPLIES)
    before = evaluate.experiment(target, practice, "test", upload=False, about={})
    # As if the script was started again: the answers are read from the file.
    answers.__init__(answers.path, answers.kept["version"])
    target, asked = live()
    after = evaluate.experiment(target, practice, "test", upload=False, about={})
    assert asked == []
    assert [row["run"].outputs for row in after] == [
        row["run"].outputs for row in before
    ]


def test_an_experiment_stops_when_its_budget_is_spent(practice, live, answers):
    # The first question costs $0.0003, so the second one is not asked.
    target, asked = live(*REPLIES, budget_usd=0.0002)
    with pytest.raises(evaluate.Stopped, match=r"\$0.0003 is spent"):
        evaluate.experiment(target, practice, "test", upload=False, about={})
    assert len(asked) == 2
    # The answer that was paid for is in the file.
    [kept] = json.loads(answers.path.read_text(encoding="utf-8"))["runs"]
    assert (kept["question_id"], kept["answer"]) == ("size", "fifteen words")


def test_an_experiment_stops_when_the_claude_api_fails(practice, live, monkeypatch):
    asked = []

    def fails(agent, papers, paper_id, question, *more, **options):
        asked.append(question)
        raise AnthropicError("no credit")

    monkeypatch.setattr(evaluate, "ask_agent", fails)
    target, _ = live()
    with pytest.raises(evaluate.Stopped, match="the Claude API failed: no credit"):
        evaluate.experiment(target, practice, "test", upload=False, about={})
    # The next question would fail too.
    assert asked == ["What about size?"]


def test_the_answers_of_another_version_are_not_taken(live, practice, answers):
    target, _ = live(*REPLIES)
    evaluate.experiment(target, practice, "test", upload=False, about={})
    with pytest.raises(OtherVersion, match="take another name"):
        Answers(answers.path, {"prompt": "the second"})


@pytest.fixture
def evaluate_agent(practice, monkeypatch, tmp_path):
    """Runs the script with these kept answers, and `reply` to what it asks."""
    # Not in the repository: there, the script would read the real .env.
    monkeypatch.chdir(tmp_path)

    def start(runs: list[dict], *arguments: str, reply: str = "") -> None:
        record = tmp_path / "data/agent-runs/open-papers.json"
        record.parent.mkdir(parents=True, exist_ok=True)
        began = "2026-12-27T17:34:56+00:00"
        record.write_text(json.dumps({"began": began, "runs": runs}), encoding="utf-8")
        monkeypatch.setattr("builtins.input", lambda question: reply)
        monkeypatch.setattr(sys, "argv", ["evaluate_agent.py", *arguments])
        runpy.run_path(str(ROOT / "scripts" / "evaluate_agent.py"), run_name="__main__")

    return start


def test_the_script_prints_the_scores_and_sends_nothing(
    langsmith, evaluate_agent, capsys
):
    evaluate_agent(RUNS)
    lines = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert ["all", "2", "33.3%", "50.0%", "2.5"] in lines
    assert ["extractive", "1", "66.7%", "100.0%", "5.0"] in lines
    assert ["declined_answerable:", "50.0%"] in lines
    assert sent_to(langsmith, "/") == []


def test_the_script_says_the_price_and_asks_before_it_uploads(
    langsmith, evaluate_agent, capsys
):
    with pytest.raises(SystemExit, match="Nothing was sent"):
        evaluate_agent(RUNS, "--upload", reply="n")
    assert "2 questions" in capsys.readouterr().out
    assert sent_to(langsmith, "/") == []


def test_the_script_uploads_the_experiment_after_a_yes(langsmith, evaluate_agent):
    evaluate_agent(RUNS, "--upload", reply="y")
    made = sent_to(langsmith, "/sessions")[0]
    assert made["name"].startswith("agent-2026-12-27-")
    assert made["extra"]["metadata"]["models"] == ["claude-made-up"]


def test_the_script_wants_an_answer_to_every_question(langsmith, evaluate_agent):
    with pytest.raises(SystemExit, match="1 of 2 questions have no answer"):
        evaluate_agent(RUNS[:1], "--upload", reply="y")
    assert sent_to(langsmith, "/") == []


def test_the_script_stops_if_a_score_is_missing(evaluate_agent, monkeypatch):
    def broken(outputs: dict) -> int:
        raise ValueError("made up")

    monkeypatch.setattr(evaluate, "words", broken)
    with pytest.raises(SystemExit, match="words is missing for some questions"):
        evaluate_agent(RUNS)


@pytest.fixture
def ask_now(evaluate_agent, made_up_corpus, monkeypatch, tmp_path):
    """Runs the script with --ask short. Claude gives the prepared replies.

    It has what Claude was asked (`asked`), and the file with the answers (`path`).
    """
    lines = "".join(json.dumps(unit) + "\n" for unit in made_up_corpus["train"])
    (tmp_path / "corpus-train.jsonl").write_text(lines, encoding="utf-8")
    (tmp_path / "experiments").symlink_to(ROOT / "experiments")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-made-up")
    model, asked = claude(*REPLIES)
    monkeypatch.setattr(run, "claude_model", lambda: model)

    def start(*arguments: str, reply: str = "y"):
        options = ("--ask", "short", "--processed", ".", *arguments)
        evaluate_agent([], *options, reply=reply)

    start.asked, start.path = asked, tmp_path / "data/agent-runs/short.json"
    return start


def test_the_script_asks_the_agent_after_a_yes(langsmith, ask_now, capsys):
    ask_now()
    printed = capsys.readouterr().out
    assert f"2 questions to ask, with paid requests to {run.MODEL}" in printed
    lines = [line.split() for line in printed.splitlines()]
    assert ["all", "2", "50.0%", "50.0%", "1.0"] in lines
    kept = json.loads(ask_now.path.read_text(encoding="utf-8"))
    assert [answer["question_id"] for answer in kept["runs"]] == ["size", "both"]
    assert sent_to(langsmith, "/") == []


def test_the_script_can_ask_the_questions_of_the_comparison(langsmith, ask_now):
    ask_now("--split", "comparison")
    kept = json.loads(ask_now.path.read_text(encoding="utf-8"))
    assert [answer["question_id"] for answer in kept["runs"]] == ["missing", "trees"]


def test_the_questions_of_the_comparison_have_no_answers_from_before(
    evaluate_agent, capsys
):
    with pytest.raises(SystemExit):
        evaluate_agent(RUNS, "--split", "comparison")
    assert "--split comparison needs --ask" in capsys.readouterr().err


def test_the_script_asks_nothing_without_a_yes(langsmith, ask_now):
    with pytest.raises(SystemExit, match="Nothing was sent"):
        ask_now("--upload", reply="")
    assert ask_now.asked == []
    assert not ask_now.path.exists()
    assert sent_to(langsmith, "/") == []


def test_an_uploaded_experiment_says_which_version_was_asked(langsmith, ask_now):
    ask_now("--upload")
    made = sent_to(langsmith, "/sessions")[0]
    assert made["name"].startswith("agent-short-")
    # LangSmith shows these two in its table of experiments.
    about = made["extra"]["metadata"]
    assert (about["models"], about["prompts"]) == ([run.MODEL], ["short"])


def test_a_new_prompt_needs_a_new_name(ask_now, monkeypatch):
    ask_now()
    monkeypatch.setattr(run, "SYSTEM_PROMPT", "Be brief.")
    with pytest.raises(SystemExit, match="another version of the agent"):
        ask_now()


def test_the_script_can_go_on_after_it_stopped(ask_now, capsys):
    with pytest.raises(SystemExit, match="1 answers are kept in .* to go on"):
        ask_now("--budget", "0.0002", "--upload")
    printed = capsys.readouterr().out
    assert "Stopped: $0.0003 is spent." in printed
    assert "The experiment in LangSmith is not complete" in printed
    ask_now()
    assert "1 questions to ask" in capsys.readouterr().out
    assert len(ask_now.asked) == 3


def test_the_script_needs_the_key_for_claude_only_to_ask(
    ask_now, evaluate_agent, monkeypatch
):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    evaluate_agent(RUNS)
    with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY is not set"):
        ask_now()


def test_the_name_of_a_version_cannot_be_a_path(ask_now, capsys):
    with pytest.raises(SystemExit):
        ask_now("--ask", "../short")
    assert "small letters, digits and hyphens" in capsys.readouterr().err

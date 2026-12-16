"""Tests for the ask service behind POST /ask, with a stand-in retriever and Claude.

Nothing here calls the API or needs the anthropic package or PyTorch: responses are
written by hand in the form the Messages API returns them.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from evidencerag import ask
from evidencerag import claude_answers as claude
from evidencerag.responses import ResponseStore, request_key

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
FULL_RUN = "2026-12-11_answers-opus-v1-k10"
PAPER = "1909.00694"
SETTINGS = claude.Settings(
    model="claude-opus-5-5", effort="medium", prompt="v1", max_tokens=16_000
)
SETTING = ask.Setting(
    experiment=FULL_RUN,
    retrieval="2026-12-05_rerank-qwen3",
    retriever={"method": "stand-in"},
    k=2,
    answerer=SETTINGS,
)


def unit(paragraph_id, section_name, text):
    return {
        "paragraph_id": f"{PAPER}:{paragraph_id}",
        "paper_id": PAPER,
        "section_index": 0,
        "paragraph_index": 0,
        "section_name": section_name,
        "text": text,
    }


ABSTRACT = unit("abs", "Abstract", "We learn affective events.")
INTRODUCTION = unit("s00:p000", "Introduction", "Affective events affect people.")
LEXICON = unit("s04:p001", "Seed Lexicon", "The seed lexicon has 15 words.")
TRAINING = unit("s05:p000", None, "We train on ACP.")
UNITS = [ABSTRACT, INTRODUCTION, LEXICON, TRAINING]
QUESTION = "What is the seed lexicon?"
REPLY = {"insufficient_evidence": False, "evidence": ["P1"], "answer": "15 words"}
# $0.014 at the standard prices of Opus 5.5: $4 and $20 per million tokens.
USAGE = {"input_tokens": 3_000, "output_tokens": 100, "service_tier": "standard"}


def response(reply=REPLY):
    """A response as the Messages API returns it."""
    return {
        "id": "msg_01",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": [{"type": "text", "text": json.dumps(reply)}],
        "stop_reason": "end_turn",
        "usage": USAGE,
    }


class Retriever:
    """Ranks the paper's units in a fixed order; records how it was called."""

    def __init__(self, ranking):
        self.ranking = [u["paragraph_id"] for u in ranking]
        self.calls = []

    def __call__(self, units, question, top_k):
        self.calls.append((units, question, top_k))
        return [
            {"rank": rank, "score": 1.0, "paragraph_id": paragraph_id}
            for rank, paragraph_id in enumerate(self.ranking[:top_k], start=1)
        ]


class Claude:
    """Answers every request with the same response, or fails; records the requests."""

    def __init__(self, reply=REPLY, error=None):
        self.response = response(reply)
        self.error = error
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return self.response


def service(tmp_path, send=None, budget_usd=1.0):
    return ask.AskService(
        SETTING,
        {PAPER: UNITS},
        Retriever([LEXICON, TRAINING, INTRODUCTION]),
        ResponseStore(tmp_path / "responses"),
        ResponseStore(tmp_path / "responses-ask"),
        send,
        budget_usd,
    )


def experiment_request(question=QUESTION):
    """The request the recorded experiment makes for the question."""
    return claude.build_request(SETTINGS, question, ABSTRACT, [LEXICON, TRAINING], 2)


def test_a_stored_evaluation_response_answers_at_no_cost(tmp_path):
    answers = service(tmp_path)
    request = experiment_request()
    answers.evaluation.put(request, 1, response(), "batch", "msgbatch_01")
    reply = answers.ask(PAPER, QUESTION)
    assert reply.pop("retrieval_seconds") >= 0 and reply.pop("answer_seconds") >= 0
    assert reply == {
        "paper_id": PAPER,
        "answer": "15 words",
        "outcome": "answered",
        "citations": [
            {
                "paragraph_id": LEXICON["paragraph_id"],
                "section": "Seed Lexicon",
                "text": "The seed lexicon has 15 words.",
            }
        ],
        "context": [LEXICON["paragraph_id"], TRAINING["paragraph_id"]],
        "experiment": FULL_RUN,
        "request_key": request_key(request),
        "stored": True,
        "cost_usd": 0.0,
    }
    # The paper's units in file order, the question and k, as when the contexts were built.
    assert answers.retriever.calls == [(UNITS, QUESTION, 2)]


def test_a_response_stored_for_an_earlier_question_is_reused(tmp_path):
    answers = service(tmp_path)
    answers.asked.put(experiment_request(), 1, response(), "direct")
    reply = answers.ask(PAPER, QUESTION)
    assert (reply["answer"], reply["stored"], reply["cost_usd"]) == (
        "15 words",
        True,
        0,
    )


def test_a_new_request_is_sent_once_stored_apart_and_paid_at_standard_prices(
    tmp_path,
):
    sent = Claude()
    answers = service(tmp_path, send=sent)
    first = answers.ask(PAPER, QUESTION)
    request = experiment_request()
    key = request_key(request)
    assert sent.requests == [request]
    assert first["stored"] is False
    assert first["cost_usd"] == pytest.approx((3_000 * 4.00 + 100 * 20.00) / 1e6)
    assert answers.spent_usd == first["cost_usd"]
    assert key in answers.asked and key not in answers.evaluation
    assert answers.asked.get(key)["via"] == "direct"

    second = answers.ask(PAPER, QUESTION)
    assert len(sent.requests) == 1
    assert (second["stored"], second["cost_usd"]) == (True, 0)
    assert answers.spent_usd == first["cost_usd"]
    same = ("answer", "outcome", "citations", "context", "request_key")
    assert {name: second[name] for name in same} == {name: first[name] for name in same}


def test_offline_only_stored_responses_are_answered(tmp_path):
    answers = service(tmp_path)
    with pytest.raises(ask.NotStored):
        answers.ask(PAPER, QUESTION)
    assert not list(tmp_path.rglob("*.json"))
    answers.evaluation.put(experiment_request(), 1, response(), "batch")
    assert answers.ask(PAPER, QUESTION)["answer"] == "15 words"


def test_once_the_budget_is_spent_only_stored_responses_are_answered(tmp_path):
    sent = Claude()
    answers = service(tmp_path, send=sent, budget_usd=0.02)
    answers.ask(PAPER, QUESTION)
    # $0.014 spent is below the budget, so one more is sent; it may go over.
    answers.ask(PAPER, "What is ACP?")
    assert answers.spent_usd == pytest.approx(0.028)
    with pytest.raises(ask.BudgetSpent):
        answers.ask(PAPER, "Who wrote the paper?")
    assert len(sent.requests) == 2
    assert answers.ask(PAPER, QUESTION)["stored"] is True


def test_a_budget_of_zero_sends_nothing(tmp_path):
    sent = Claude()
    with pytest.raises(ask.BudgetSpent):
        service(tmp_path, send=sent, budget_usd=0).ask(PAPER, QUESTION)
    assert sent.requests == []


@pytest.mark.parametrize("budget", [-0.01, float("nan")])
def test_a_negative_or_unknown_budget_is_refused(tmp_path, budget):
    with pytest.raises(ValueError):
        service(tmp_path, budget_usd=budget)


def test_a_failed_request_is_neither_stored_nor_paid(tmp_path):
    sent = Claude(error=ask.ClaudeError("the Claude API failed: overloaded"))
    answers = service(tmp_path, send=sent)
    with pytest.raises(ask.ClaudeError):
        answers.ask(PAPER, QUESTION)
    assert answers.spent_usd == 0
    assert not list(tmp_path.rglob("*.json"))


def test_the_trace_notes_how_far_a_question_went(tmp_path):
    answers = service(tmp_path)
    answers.evaluation.put(experiment_request(), 1, response(), "batch", "msgbatch_01")
    trace = {}
    reply = answers.ask(PAPER, QUESTION, trace=trace)
    assert list(trace) == list(ask.TRACED)
    same = ("context", "request_key", "stored", "cost_usd", "outcome")
    assert {name: trace[name] for name in same} == {name: reply[name] for name in same}
    assert trace["citations"] == [c["paragraph_id"] for c in reply["citations"]]
    seconds = ("retrieval_seconds", "answer_seconds")
    assert [trace[name] for name in seconds] == [reply[name] for name in seconds]

    stopped = {}
    with pytest.raises(ask.NotStored):  # offline, and asked for the first time
        service(tmp_path / "new").ask(PAPER, "Who wrote it?", trace=stopped)
    assert list(stopped) == ["context", "retrieval_seconds", "request_key"]


def test_an_unknown_paper_is_refused_before_retrieval(tmp_path):
    answers = service(tmp_path)
    with pytest.raises(ask.UnknownPaper, match="2105.00000"):
        answers.ask("2105.00000", QUESTION)
    assert answers.retriever.calls == []


@pytest.mark.parametrize("question", ["", " \n", "x" * 1_001])
def test_an_empty_or_too_long_question_is_refused_before_retrieval(tmp_path, question):
    answers = service(tmp_path)
    with pytest.raises(ask.InvalidQuestion):
        answers.ask(PAPER, question)
    assert answers.retriever.calls == []


def test_a_question_of_1000_characters_is_accepted():
    ask.check_question("x" * 1_000)


def test_the_question_is_used_as_given_with_its_spaces(tmp_path):
    # 34 train questions begin or end with a space; changed, they would not find
    # their stored responses.
    question = " What is the seed lexicon? "
    answers = service(tmp_path)
    answers.evaluation.put(experiment_request(question), 1, response(), "batch")
    assert answers.ask(PAPER, question)["stored"] is True
    assert answers.retriever.calls[0][1] == question


def test_a_declined_question_has_no_answer_and_cites_nothing(tmp_path):
    declined = {"insufficient_evidence": True, "evidence": [], "answer": ""}
    reply = service(tmp_path, send=Claude(declined)).ask(PAPER, QUESTION)
    assert (reply["answer"], reply["outcome"], reply["citations"]) == (
        None,
        "declined",
        [],
    )


def test_a_paragraph_without_a_section_name_is_cited_without_one(tmp_path):
    cites_second = {"insufficient_evidence": False, "evidence": ["P2"], "answer": "ACP"}
    reply = service(tmp_path, send=Claude(cites_second)).ask(PAPER, QUESTION)
    assert reply["citations"] == [
        {
            "paragraph_id": TRAINING["paragraph_id"],
            "section": None,
            "text": "We train on ACP.",
        }
    ]


def test_the_setting_of_the_full_train_run_is_read_from_its_records():
    retrieval = json.loads(
        (EXPERIMENTS / "2026-12-05_rerank-qwen3" / "config.json").read_text()
    )
    assert ask.load_setting(EXPERIMENTS / FULL_RUN) == ask.Setting(
        experiment=FULL_RUN,
        retrieval="2026-12-05_rerank-qwen3",
        retriever=retrieval["retriever"],
        k=10,
        answerer=SETTINGS,
    )


@pytest.mark.parametrize(
    "experiment, reason",
    [
        ("2026-12-05_answers-top-paragraph", "only a Claude answerer"),
        ("2026-12-06_answers-opus-v1-k10-annotated-first-sample", "annotated_first"),
        ("2026-12-05_rerank-qwen3", "keys must be"),
    ],
)
def test_only_a_claude_experiment_without_annotations_is_served(experiment, reason):
    with pytest.raises(ValueError, match=reason):
        ask.load_setting(EXPERIMENTS / experiment)


def test_an_experiment_that_is_not_recorded_is_refused(tmp_path):
    planned = tmp_path / FULL_RUN
    planned.mkdir()
    (planned / "config.json").write_text(
        (EXPERIMENTS / FULL_RUN / "config.json").read_text()
    )
    with pytest.raises(ValueError, match="not a recorded experiment"):
        ask.load_setting(planned)


def test_the_service_reads_papers_and_vectors_from_the_database(
    db, loaded_database, served_dense, monkeypatch
):
    """With the made-up corpus of conftest.py, in the test database."""
    from evidencerag import dense
    from evidencerag.retrieval import dense_settings

    built = []
    monkeypatch.setattr(ask, "make_retriever", lambda config: built.append(config))
    monkeypatch.setattr(dense, "_store_for", dense.file_store)
    monkeypatch.setattr(dense, "_BACKENDS", {})
    service = ask.load_service(
        EXPERIMENTS / FULL_RUN,
        database_url=loaded_database.url,
        budget_usd=0,
        offline=True,
    )
    try:
        assert built == [ask.load_setting(EXPERIMENTS / FULL_RUN).retriever]
        assert isinstance(service.papers, db.Papers) and len(service.papers) == 3
        assert [load["split"] for load in service.database.describe()["loads"]] == [
            "dev",
            "train",
        ]
        store = dense._store_for(dense_settings(served_dense))
        assert isinstance(store, db.VectorStore)  # pgvector scores the paragraphs
    finally:
        service.database.close()


def test_on_another_device_the_service_keeps_the_recorded_vectors(
    db, loaded_database, served_dense, served_store, monkeypatch
):
    """As in a container, without the Mac's GPU: --device cpu."""
    from evidencerag import dense
    from evidencerag.retrieval import dense_settings, on_device

    built = []
    monkeypatch.setattr(ask, "make_retriever", lambda config: built.append(config))
    monkeypatch.setattr(dense, "_store_for", dense.file_store)
    monkeypatch.setattr(dense, "_BACKENDS", {})
    recorded = ask.load_setting(EXPERIMENTS / FULL_RUN).retriever
    service = ask.load_service(
        EXPERIMENTS / FULL_RUN,
        database_url=loaded_database.url,
        budget_usd=0,
        offline=True,
        device="cpu",
    )
    try:
        assert built == [on_device(recorded, "cpu")]
        assert service.devices == ["cpu"]
        # The encoder runs on the CPU; the vectors are those recorded, built on mps.
        on_cpu = dense_settings(on_device(served_dense, "cpu"))
        assert on_cpu.store_name() != served_store
        store = dense._store_for(on_cpu)
        assert isinstance(store, db.VectorStore) and store.store == served_store
    finally:
        service.database.close()


def test_an_unknown_device_is_refused_before_the_database_is_reached():
    with pytest.raises(ValueError, match="device must be one of"):
        ask.load_service(
            EXPERIMENTS / FULL_RUN,
            database_url="postgresql://localhost:1/nowhere",
            budget_usd=0,
            offline=True,
            device="tpu",
        )


class FakeAnthropicError(Exception):
    """The base of the SDK's errors."""


class FakeAPIError(FakeAnthropicError):
    pass


class FakeTimeoutError(FakeAnthropicError):
    """Not an error of the API itself."""


def fake_sdk(create, credentials="from ant auth login", options=None):
    """A stand-in for the anthropic package, whose messages.create calls `create`.

    The client's options are put in `options`.
    """

    class Anthropic:
        def __init__(self, **given):
            (options if options is not None else {}).update(given)
            self.api_key = self.auth_token = None
            self.credentials = credentials
            self.messages = SimpleNamespace(create=lambda **request: create(request))

    return SimpleNamespace(
        Anthropic=Anthropic, AnthropicError=FakeAnthropicError, APIError=FakeAPIError
    )


def test_the_sender_returns_the_response_as_stored(monkeypatch):
    message = SimpleNamespace(to_dict=lambda mode: {"mode": mode})
    monkeypatch.setitem(sys.modules, "anthropic", fake_sdk(lambda request: message))
    assert ask.claude_sender()({"model": "claude-opus-5-5"}) == {"mode": "json"}


@pytest.mark.parametrize(
    "error", [FakeAPIError("overloaded"), FakeTimeoutError("60 s")]
)
def test_the_sender_raises_any_error_of_the_sdk_as_a_claude_error(monkeypatch, error):
    def create(request):
        raise error

    monkeypatch.setitem(sys.modules, "anthropic", fake_sdk(create))
    with pytest.raises(ask.ClaudeError, match=f"the Claude API failed: {error}"):
        ask.claude_sender()({"model": "claude-opus-5-5"})


def test_the_sender_waits_60_s_an_attempt_and_retries_twice(monkeypatch):
    options = {}
    monkeypatch.setitem(sys.modules, "anthropic", fake_sdk(None, options=options))
    ask.claude_sender()
    assert options == {"timeout": 60, "max_retries": 2}


def test_without_credentials_the_sender_is_refused_at_once(monkeypatch):
    def create(request):
        raise AssertionError("nothing is sent")

    monkeypatch.setitem(sys.modules, "anthropic", fake_sdk(create, credentials=None))
    with pytest.raises(ValueError, match="no credentials for the Claude API"):
        ask.claude_sender()

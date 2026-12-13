"""Tests for the HTTP API through FastAPI's test client.

The ask service behind it is real, with a stand-in retriever and a stand-in Claude, so
nothing here calls the API or needs the anthropic package or PyTorch.
"""

import json

import pytest
from fastapi.testclient import TestClient

from evidencerag import ask
from evidencerag import claude_answers as claude
from evidencerag.api import create_app
from evidencerag.responses import ResponseStore

PAPER = "1909.00694"
SETTING = ask.Setting(
    experiment="2026-12-11_answers-opus-v1-k10",
    retrieval="2026-12-05_rerank-qwen3",
    retriever={"method": "stand-in"},
    k=1,
    answerer=claude.Settings(
        model="claude-opus-5-5", effort="medium", prompt="v1", max_tokens=16_000
    ),
)
ABSTRACT = {
    "paragraph_id": f"{PAPER}:abs",
    "paper_id": PAPER,
    "section_index": 0,
    "paragraph_index": 0,
    "section_name": "Abstract",
    "text": "We learn affective events.",
}
LEXICON = ABSTRACT | {
    "paragraph_id": f"{PAPER}:s04:p001",
    "section_name": "Seed Lexicon",
    "text": "The seed lexicon has 15 words.",
}
QUESTION = "What is the seed lexicon?"
RESPONSE = {
    "id": "msg_01",
    "type": "message",
    "role": "assistant",
    "model": "claude-opus-5-5",
    "content": [
        {
            "type": "text",
            "text": json.dumps(
                {"insufficient_evidence": False, "evidence": ["P1"], "answer": "15"}
            ),
        }
    ],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 3_000, "output_tokens": 100, "service_tier": "standard"},
}


def first_paragraph(units, question, top_k):
    return [{"paragraph_id": unit["paragraph_id"]} for unit in units[1:][:top_k]]


def client(tmp_path, send=None, budget_usd=1.0, stored=False):
    service = ask.AskService(
        SETTING,
        {PAPER: [ABSTRACT, LEXICON]},
        first_paragraph,
        ResponseStore(tmp_path / "responses"),
        ResponseStore(tmp_path / "responses-ask"),
        send,
        budget_usd,
    )
    if stored:
        request = claude.build_request(
            SETTING.answerer, QUESTION, ABSTRACT, [LEXICON], SETTING.k
        )
        service.evaluation.put(request, 1, RESPONSE, "batch")
    return TestClient(create_app(service))


def ask_about(client, paper_id=PAPER, question=QUESTION):
    return client.post("/ask", json={"paper_id": paper_id, "question": question})


def test_ask_answers_with_the_paragraphs_it_cites(tmp_path):
    reply = ask_about(client(tmp_path, stored=True))
    assert reply.status_code == 200
    body = reply.json()
    assert set(body) == {
        "paper_id",
        "answer",
        "outcome",
        "citations",
        "context",
        "experiment",
        "request_key",
        "stored",
        "cost_usd",
        "retrieval_seconds",
        "answer_seconds",
    }
    assert body["answer"] == "15"
    assert body["outcome"] == "answered"
    assert body["citations"] == [
        {
            "paragraph_id": LEXICON["paragraph_id"],
            "section": "Seed Lexicon",
            "text": "The seed lexicon has 15 words.",
        }
    ]
    assert body["context"] == [LEXICON["paragraph_id"]]
    assert (body["stored"], body["cost_usd"]) == (True, 0)


def test_a_new_question_is_sent_and_its_cost_returned(tmp_path):
    sent = []
    reply = ask_about(client(tmp_path, send=lambda r: sent.append(r) or RESPONSE))
    assert reply.status_code == 200
    assert len(sent) == 1
    assert reply.json()["stored"] is False
    assert reply.json()["cost_usd"] == pytest.approx(0.014)


def test_an_unknown_paper_is_404(tmp_path):
    reply = ask_about(client(tmp_path, stored=True), paper_id="2105.00000")
    assert reply.status_code == 404
    assert "2105.00000" in reply.json()["detail"]


@pytest.mark.parametrize(
    "body",
    [
        {"paper_id": PAPER, "question": ""},
        {"paper_id": PAPER, "question": "  "},
        {"paper_id": PAPER, "question": "x" * 1_001},
        {"paper_id": PAPER},
        {"question": QUESTION},
        {"paper_id": 1909.00694, "question": QUESTION},
    ],
)
def test_an_invalid_question_or_body_is_422(tmp_path, body):
    assert client(tmp_path, stored=True).post("/ask", json=body).status_code == 422


def test_offline_without_a_stored_response_is_503(tmp_path):
    reply = ask_about(client(tmp_path))
    assert reply.status_code == 503
    assert "offline" in reply.json()["detail"]


def test_a_spent_budget_is_503_and_sends_nothing(tmp_path):
    sent = []
    reply = ask_about(client(tmp_path, send=sent.append, budget_usd=0))
    assert reply.status_code == 503
    assert "budget" in reply.json()["detail"]
    assert sent == []


def test_a_failed_claude_request_is_502(tmp_path):
    def fail(request):
        raise ask.ClaudeError("the Claude API failed: overloaded")

    reply = ask_about(client(tmp_path, send=fail))
    assert reply.status_code == 502
    assert "overloaded" in reply.json()["detail"]


def test_the_documentation_lists_every_status_code(tmp_path):
    schema = client(tmp_path).get("/openapi.json").json()
    codes = set(schema["paths"]["/ask"]["post"]["responses"])
    assert codes == {"200", "404", "422", "502", "503"}

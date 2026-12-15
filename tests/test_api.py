"""Tests for the HTTP API through FastAPI's test client.

The ask service behind it is real, with a stand-in retriever and a stand-in Claude, so
nothing here calls the API or needs the anthropic package or PyTorch. The query log and
the database are stand-ins too, so no server is needed; the db extra is, for the
errors the API maps.
"""

import json
import re

import pytest
from fastapi.testclient import TestClient

from evidencerag import ask
from evidencerag import claude_answers as claude
from evidencerag import database as db
from evidencerag.api import INTERNAL, PAGE_POLICY, WEB, create_app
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


class FakeLog:
    """Keeps the rows the app logs, as database.QueryLog would write them, or fails.

    As in the table, a column the app does not give is None; one the table does not
    have is an error. The server's commit is left out.
    """

    COLUMNS = tuple(
        name
        for name in db.QUERY_COLUMNS
        if name not in ("git_commit", "uncommitted_code_changes")
    )

    def __init__(self, error=None):
        self.rows, self.error = [], error

    def write(self, row):
        assert set(row) <= set(self.COLUMNS), set(row) - set(self.COLUMNS)
        if self.error is not None:
            raise self.error
        self.rows.append({name: row.get(name) for name in self.COLUMNS})
        return len(self.rows)


LISTED = {
    "paper_id": PAPER,
    "title": "A made-up title about affective events",
    "split": "train",
    "abstract": ABSTRACT["text"],
    "paragraphs": [
        {
            "paragraph_id": LEXICON["paragraph_id"],
            "section": "Seed Lexicon",
            "text": LEXICON["text"],
        }
    ],
    "questions": [{"question_id": "q1", "question": QUESTION}],
}


class FakeDatabase:
    """Says which splits are loaded and lists the paper, or does not answer."""

    where = "localhost:5432/evidencerag_test"

    def __init__(self, down=False):
        self.down = down

    def answer(self, value):
        if self.down:
            raise db.Unavailable(
                f"the database at {self.where} did not answer within 5 s"
            )
        return value

    def health(self):
        return self.answer(["dev", "train"])

    def papers(self):
        summary = {name: LISTED[name] for name in ("paper_id", "title", "split")}
        return self.answer([summary | {"questions": 1}])

    def paper(self, paper_id):
        return self.answer(LISTED if paper_id == PAPER else None)


class DownPapers(dict):
    """Papers whose database does not answer."""

    def get(self, paper_id, default=None):
        raise db.Unavailable(
            "the database at localhost:5432/x did not answer within 5 s"
        )


def client(
    tmp_path,
    send=None,
    budget_usd=1.0,
    stored=False,
    queries=None,
    retriever=first_paragraph,
    papers=None,
    database=None,
):
    service = ask.AskService(
        SETTING,
        {PAPER: [ABSTRACT, LEXICON]} if papers is None else papers,
        retriever,
        ResponseStore(tmp_path / "responses"),
        ResponseStore(tmp_path / "responses-ask"),
        send,
        budget_usd,
        database=database,
        devices=["cpu"],  # as in a container
    )
    if stored:
        request = claude.build_request(
            SETTING.answerer, QUESTION, ABSTRACT, [LEXICON], SETTING.k
        )
        service.evaluation.put(request, 1, RESPONSE, "batch")
    return TestClient(create_app(service, queries))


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

    def codes(path, method="get"):
        return set(schema["paths"][path][method]["responses"])

    assert codes("/ask", "post") == {"200", "404", "422", "500", "502", "503"}
    assert codes("/health") == {"200", "503"}
    assert codes("/papers") == {"200", "503"}
    assert codes("/papers/{paper_id}") == {"200", "404", "422", "503"}
    assert "/" not in schema["paths"]  # the page is not part of the API


def test_an_answer_is_logged_with_what_its_reply_says(tmp_path):
    log = FakeLog()
    reply = ask_about(client(tmp_path, stored=True, queries=log)).json()
    [row] = log.rows
    assert row == {
        "experiment": SETTING.experiment,
        "paper_id": PAPER,
        "question": QUESTION,
        "status": 200,
        "error": None,
        "outcome": "answered",
        "request_key": reply["request_key"],
        "stored": True,
        "cost_usd": 0.0,
        "context": [LEXICON["paragraph_id"]],
        "citations": [LEXICON["paragraph_id"]],
        "retrieval_seconds": reply["retrieval_seconds"],
        "answer_seconds": reply["answer_seconds"],
        "seconds": row["seconds"],
        "devices": ["cpu"],
    }
    assert row["seconds"] >= reply["retrieval_seconds"] + reply["answer_seconds"]


@pytest.mark.parametrize(
    ("body", "status", "paper_id", "question", "error"),
    [
        (
            {"paper_id": "2105.00000", "question": QUESTION},
            404,
            "2105.00000",
            QUESTION,
            "paper '2105.00000' is not one of the 1 papers of train and dev",
        ),
        (
            {"paper_id": PAPER, "question": "  "},
            422,
            PAPER,
            "  ",
            "the question is empty",
        ),
        ({"paper_id": PAPER}, 422, PAPER, None, "body.question: Field required"),
        (
            {"paper_id": 1909.00694, "question": QUESTION},
            422,
            "1909.00694",
            QUESTION,
            "body.paper_id: Input should be a valid string",
        ),
    ],
)
def test_a_refused_question_is_logged_with_its_reason(
    tmp_path, body, status, paper_id, question, error
):
    log = FakeLog()
    reply = client(tmp_path, stored=True, queries=log).post("/ask", json=body)
    assert reply.status_code == status
    [row] = log.rows
    assert (row["status"], row["paper_id"], row["question"]) == (
        status,
        paper_id,
        question,
    )
    assert row["error"] == error
    assert row["request_key"] is None and row["outcome"] is None


def test_a_body_that_is_not_json_is_logged_too(tmp_path):
    log = FakeLog()
    reply = client(tmp_path, queries=log).post(
        "/ask", content=b"{not json", headers={"content-type": "application/json"}
    )
    assert reply.status_code == 422
    [row] = log.rows
    assert (row["status"], row["paper_id"], row["question"]) == (422, None, None)
    assert "JSON decode error" in row["error"] and row["seconds"] is None


def test_a_503_or_502_is_logged_with_what_the_question_reached(tmp_path):
    def fail(request):
        raise ask.ClaudeError("the Claude API failed: overloaded")

    for send, status in ((None, 503), (fail, 502)):
        log = FakeLog()
        reply = ask_about(client(tmp_path, send=send, queries=log))
        assert reply.status_code == status
        [row] = log.rows
        assert (row["status"], row["error"]) == (status, reply.json()["detail"])
        assert row["context"] == [LEXICON["paragraph_id"]] and row["request_key"]
        assert row["stored"] is None and row["outcome"] is None


def test_a_database_that_does_not_answer_is_503(tmp_path):
    log = FakeLog()
    reply = ask_about(client(tmp_path, queries=log, papers=DownPapers()))
    assert reply.status_code == 503
    detail = "the database at localhost:5432/x did not answer within 5 s"
    assert reply.json() == {"detail": detail}
    assert (log.rows[0]["status"], log.rows[0]["error"]) == (503, detail)


def test_an_unexpected_error_is_500_in_json_and_the_server_goes_on(tmp_path, caplog):
    failures = [RuntimeError("the reranker ran out of memory")]

    def retriever(units, question, top_k):
        if failures:
            raise failures.pop()
        return first_paragraph(units, question, top_k)

    log = FakeLog()
    app = client(tmp_path, stored=True, queries=log, retriever=retriever)
    first = ask_about(app)
    assert first.status_code == 500
    assert first.json() == {"detail": INTERNAL}
    assert "ran out of memory" in caplog.text  # with its traceback, for the server
    assert ask_about(app).status_code == 200  # the lock was released
    assert [row["status"] for row in log.rows] == [500, 200]
    assert log.rows[0]["error"] == "RuntimeError: the reranker ran out of memory"


def test_a_row_that_cannot_be_logged_changes_no_reply(tmp_path, caplog):
    down = db.Unavailable("the database at x did not answer within 5 s")
    reply = ask_about(client(tmp_path, stored=True, queries=FakeLog(down)))
    assert reply.status_code == 200 and reply.json()["answer"] == "15"
    assert "query not logged (status 200, paper '1909.00694')" in caplog.text


def test_health_says_what_the_server_holds(tmp_path):
    reply = client(tmp_path, database=FakeDatabase()).get("/health")
    assert reply.status_code == 200
    assert reply.json() == {
        "status": "ok",
        "experiment": SETTING.experiment,
        "database": "localhost:5432/evidencerag_test",
        "splits": ["dev", "train"],
        "papers": 1,
        "devices": ["cpu"],
        "offline": True,
        "budget_usd": 1.0,
        "spent_usd": 0.0,
    }


def test_health_is_503_when_the_database_does_not_answer(tmp_path):
    reply = client(tmp_path, database=FakeDatabase(down=True)).get("/health")
    assert reply.status_code == 503
    assert reply.json()["detail"].endswith("did not answer within 5 s")


SCRIPTS = ("theme.js", "strings.js", "app.js")


def test_the_page_and_its_files_are_served(tmp_path):
    app = client(tmp_path)
    page = app.get("/")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    assert page.headers["content-security-policy"] == PAGE_POLICY
    assert page.headers["cache-control"] == "no-cache"  # no old page after an update
    for name in SCRIPTS:
        assert f'src="/static/{name}"' in page.text
    files = [(name, "javascript") for name in SCRIPTS] + [("style.css", "text/css")]
    for name, kind in files:
        served = app.get(f"/static/{name}")
        assert served.status_code == 200
        assert kind in served.headers["content-type"]
        assert served.headers["cache-control"] == "no-cache"
        assert served.text == (WEB / name).read_text(encoding="utf-8")
        unchanged = app.get(
            f"/static/{name}", headers={"if-none-match": served.headers["etag"]}
        )
        assert unchanged.status_code == 304  # asking again costs little
        assert unchanged.headers["cache-control"] == "no-cache"


def test_the_page_loads_nothing_from_elsewhere_and_writes_text_only():
    files = {path.name: path.read_text(encoding="utf-8") for path in WEB.iterdir()}
    assert set(files) == {"index.html", "style.css", *SCRIPTS}
    for name, text in files.items():
        assert not re.search(r"https?:|//[a-z]", text), name  # every URL is this site's
    for name in SCRIPTS:
        for html_sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "write("):
            assert html_sink not in files[name], (name, html_sink)
    assert "style=" not in files["index.html"]  # the policy refuses inline styles


def test_the_appearance_and_language_are_set_before_the_page_is_drawn():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    head = html[: html.index("</head>")]
    # In the head, neither deferred nor async, before the style sheet.
    assert head.index('<script src="/static/theme.js"></script>') < head.index(
        'rel="stylesheet"'
    )


def test_every_word_of_the_page_is_in_english_and_french():
    text = (WEB / "strings.js").read_text(encoding="utf-8")
    strings = json.loads(text[text.index("= {") + 2 : text.rindex("}") + 1])
    assert set(strings) == {"en", "fr"}
    keys = set(strings["en"])
    assert set(strings["fr"]) == keys
    for key in keys:  # the same {names} to fill in
        en, fr = (set(re.findall(r"\{(\w+)\}", strings[lang][key])) for lang in strings)
        assert en == fr, key
    html = (WEB / "index.html").read_text(encoding="utf-8")
    app = (WEB / "app.js").read_text(encoding="utf-8")
    in_html = set(re.findall(r'data-i18n(?:-placeholder|-label)?="(\w+)"', html))
    asked = set(re.findall(r'\bt\(\s*"(\w+)"', app))
    assert in_html | asked <= keys  # no word is missing
    named_elsewhere = {f"error{code}" for code in (404, 422, 500, 502, 503)}
    named_elsewhere |= {"train", "dev"}  # the split of a paper, as the API gives it
    literals = set(re.findall(r'"(\w+)"', app))
    assert keys <= in_html | literals | named_elsewhere  # and none is left unused


def test_papers_lists_every_paper(tmp_path):
    reply = client(tmp_path, database=FakeDatabase()).get("/papers")
    assert reply.status_code == 200
    assert reply.json() == [
        {
            "paper_id": PAPER,
            "title": "A made-up title about affective events",
            "split": "train",
            "questions": 1,
        }
    ]


def test_a_paper_comes_with_its_abstract_paragraphs_and_questions(tmp_path):
    reply = client(tmp_path, database=FakeDatabase()).get(f"/papers/{PAPER}")
    assert reply.status_code == 200
    assert reply.json() == LISTED


def test_a_paper_that_is_not_loaded_is_404(tmp_path):
    reply = client(tmp_path, database=FakeDatabase()).get("/papers/2105.00000")
    assert reply.status_code == 404
    assert reply.json() == {
        "detail": "paper '2105.00000' is not one of the 1 papers of train and dev"
    }


def test_the_papers_are_503_without_a_database_that_answers(tmp_path):
    down = "the database at localhost:5432/evidencerag_test did not answer within 5 s"
    for database, detail in (
        (FakeDatabase(down=True), down),
        (None, "no database holds the papers"),
    ):
        app = client(tmp_path, database=database)
        for path in ("/papers", f"/papers/{PAPER}"):
            reply = app.get(path)
            assert reply.status_code == 503
            assert reply.json() == {"detail": detail}


def test_reading_the_papers_writes_no_log_row(tmp_path):
    log = FakeLog()
    app = client(tmp_path, queries=log, database=FakeDatabase())
    for path in ("/", "/papers", f"/papers/{PAPER}", "/health", "/static/app.js"):
        assert app.get(path).status_code == 200
    assert log.rows == []

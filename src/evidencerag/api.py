"""The HTTP API: POST /ask answers a question about one paper, GET /health says if it can.

`create_app` wraps an ask service (evidencerag.ask), which holds the setting, the
papers, the stored responses and the budget, and a query log (database.QueryLog),
which gets a row for every POST /ask, whatever its status. scripts/serve.py builds both
and serves the app on 127.0.0.1 only, without authentication; in a container, Docker
publishes it on this computer's 127.0.0.1 only (compose.yaml).

The web page is at /, with its files under /static/ (evidencerag/web/). It reads the
papers from GET /papers and GET /papers/{paper_id}, which the query log leaves out,
and asks through POST /ask. It loads nothing from another host.

Status codes of POST /ask; every error has a JSON body {"detail": ...}:
- 200: an answer, a refusal, or a reply that could not be used, as "outcome" says;
- 404: the paper is not one of train or dev;
- 422: the question is empty or longer than 1,000 characters, or the body is not
  {"paper_id": ..., "question": ...};
- 500: an unexpected error, whose traceback goes to the server's output;
- 502: the Claude API failed, or could not be reached;
- 503: no response is stored for the request, and the service is offline or its
  budget is spent; or the database did not answer.

A question's row is written after its reply is sent, so the log never delays a reply.
A row that cannot be written changes no reply; the server prints a warning instead.
"""

import json
import logging
import time
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.types import Scope

from evidencerag import ask
from evidencerag import database as db

log = logging.getLogger(__name__)

WEB = Path(__file__).with_name("web")
# The page may load only its own files: no script, style, font or image from
# elsewhere, and no inline script or style either.
PAGE_POLICY = "default-src 'self'; base-uri 'none'; frame-ancestors 'none'"
# The page's files keep their names when they change, so the browser asks for them
# again each time (a short 304 while unchanged) rather than show an old copy.
FRESH = "no-cache"

STATUS = {
    ask.UnknownPaper: 404,
    ask.InvalidQuestion: 422,
    ask.ClaudeError: 502,
    ask.NotStored: 503,
    ask.BudgetSpent: 503,
    db.Unavailable: 503,
}
INTERNAL = "internal error; its traceback is in the server's output"


class Question(BaseModel):
    paper_id: str = Field(description="A paper of train or dev, such as 1909.00694")
    question: str = Field(
        description=f"At most {ask.MAX_QUESTION_CHARS:,} characters, used as given"
    )


class Citation(BaseModel):
    paragraph_id: str
    section: str | None = Field(description="Null when the paper names no section")
    text: str


class Reply(BaseModel):
    paper_id: str
    answer: str | None = Field(
        description="Null when Claude declines or its reply cannot be used"
    )
    outcome: str = Field(
        description="answered, answered_uncited, declined, or the kind of reply that "
        "could not be used"
    )
    citations: list[Citation] = Field(description="The paragraphs the answer rests on")
    context: list[str] = Field(
        description="IDs of the paragraphs given to Claude, best ranked first"
    )
    experiment: str = Field(description="The recorded experiment whose setting answers")
    request_key: str = Field(description="SHA-256 of the request and its repeat number")
    stored: bool = Field(description="Whether the response was stored before")
    cost_usd: float = Field(description="What this answer cost; 0 when it was stored")
    retrieval_seconds: float
    answer_seconds: float


class Health(BaseModel):
    status: str = Field(description="ok")
    experiment: str = Field(description="The recorded experiment whose setting answers")
    database: str | None = Field(
        description="Host, port and database, without user or password"
    )
    splits: list[str] = Field(description="The splits loaded, read from it just now")
    papers: int
    devices: list[str] = Field(
        description="Where the retriever's models run, such as cpu in a container"
    )
    offline: bool = Field(description="Whether new requests are never sent")
    budget_usd: float
    spent_usd: float = Field(description="Spent on new requests since the start")


class PaperSummary(BaseModel):
    paper_id: str
    title: str
    split: str = Field(description="train or dev")
    questions: int = Field(
        description="How many of its QASPER questions are offered; none on dev"
    )


class Paragraph(BaseModel):
    paragraph_id: str
    section: str | None = Field(description="Null when the paper names no section")
    text: str


class Example(BaseModel):
    question_id: str
    question: str


class Paper(BaseModel):
    paper_id: str
    title: str
    split: str = Field(description="train or dev")
    abstract: str | None
    paragraphs: list[Paragraph] = Field(
        description="The paragraphs after the abstract, in the paper's order"
    )
    questions: list[Example] = Field(
        description="Its QASPER questions, whose answers are stored; none on dev"
    )


def status_of(error: Exception) -> int:
    return next(code for kind, code in STATUS.items() if isinstance(error, kind))


def as_sent(value) -> str | None:
    """A field of a body as it was sent: text as it is, another JSON value as JSON."""
    if value is None or isinstance(value, str):
        return value
    return json.dumps(value)


def problems(error: RequestValidationError) -> str:
    """What is wrong with a body, without its values: 'body.question: Field required'."""
    return "; ".join(
        f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
        for item in error.errors()
    )


def create_app(service: ask.AskService, queries: db.QueryLog | None = None) -> FastAPI:
    """The app around a service; with `queries`, every POST /ask is logged there."""
    app = FastAPI(
        title="EvidenceRAG",
        summary="Answers about a QASPER paper, citing its paragraphs, or a refusal",
    )

    def record(row: dict) -> None:
        """Log a POST /ask. A failure is printed, and changes no reply."""
        if queries is None:
            return
        try:
            queries.write(
                {"experiment": service.setting.experiment, "devices": service.devices}
                | row
            )
        except Exception as error:  # noqa: BLE001 - whatever failed, reply all the same
            log.warning(
                "query not logged (status %s, paper %r): %s",
                row["status"],
                row.get("paper_id"),
                error,
            )

    @app.exception_handler(RequestValidationError)
    async def invalid_body(request: Request, error: RequestValidationError):
        response = await request_validation_exception_handler(request, error)
        if request.url.path == "/ask":
            body = error.body if isinstance(error.body, dict) else {}
            row = {
                "paper_id": as_sent(body.get("paper_id")),
                "question": as_sent(body.get("question")),
                "status": 422,
                "error": problems(error),
            }
            response.background = BackgroundTasks()
            response.background.add_task(record, row)
        return response

    @app.exception_handler(Exception)
    async def unexpected(request: Request, error: Exception):
        return JSONResponse({"detail": INTERNAL}, status_code=500)

    @app.post(
        "/ask",
        responses={
            404: {"description": "The paper is not one of train or dev"},
            422: {"description": "The question is empty or too long"},
            500: {"description": "An unexpected error"},
            502: {"description": "The Claude API failed"},
            503: {
                "description": "Not stored, and offline or the budget is spent; "
                "or the database did not answer"
            },
        },
    )
    def answer(body: Question, background: BackgroundTasks) -> Reply:
        # A plain function, which FastAPI runs in a worker thread: the server keeps
        # responding while a question waits for retrieval or Claude. The service
        # still answers one question at a time. The row is logged in the background,
        # once the reply is sent.
        started = time.perf_counter()
        trace = {}
        try:
            reply = service.ask(body.paper_id, body.question, trace=trace)
        except (ask.AskError, db.Unavailable) as error:
            status, detail, logged = status_of(error), str(error), str(error)
        except Exception as error:
            log.exception("POST /ask failed for paper %r", body.paper_id)
            status, detail, logged = 500, INTERNAL, f"{type(error).__name__}: {error}"
        else:
            status, detail, logged = 200, None, None
        row = {
            "paper_id": body.paper_id,
            "question": body.question,
            "status": status,
            "error": logged,
            "seconds": time.perf_counter() - started,
        }
        background.add_task(
            record, row | {name: trace.get(name) for name in ask.TRACED}
        )
        if status == 200:
            return reply
        return JSONResponse(
            {"detail": detail}, status_code=status, background=background
        )

    @app.get("/health", responses={503: {"description": "The database did not answer"}})
    def health() -> Health:
        database = service.database
        try:
            splits = database.health() if database is not None else []
        except db.Unavailable as error:
            raise HTTPException(503, str(error)) from error
        return Health(
            status="ok",
            experiment=service.setting.experiment,
            database=database.where if database is not None else None,
            splits=splits,
            papers=len(service.papers),
            devices=service.devices,
            offline=service.send is None,
            budget_usd=service.budget_usd,
            spent_usd=service.spent_usd,
        )

    def read_papers(read):
        """What `read` gets from the database, or a 503 if it does not answer."""
        if service.database is None:
            raise HTTPException(503, "no database holds the papers")
        try:
            return read(service.database)
        except db.Unavailable as error:
            raise HTTPException(503, str(error)) from error

    @app.get("/papers", responses={503: {"description": "The database did not answer"}})
    def papers() -> list[PaperSummary]:
        return read_papers(lambda database: database.papers())

    @app.get(
        "/papers/{paper_id}",
        responses={
            404: {"description": "The paper is not one of train or dev"},
            503: {"description": "The database did not answer"},
        },
    )
    def paper(paper_id: str) -> Paper:
        found = read_papers(lambda database: database.paper(paper_id))
        if found is None:
            raise HTTPException(
                404,
                f"paper {paper_id!r} is not one of the {len(service.papers):,} papers "
                "of train and dev",
            )
        return found

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(
            WEB / "index.html",
            headers={"Content-Security-Policy": PAGE_POLICY, "Cache-Control": FRESH},
        )

    app.mount("/static", WebFiles(directory=WEB), name="static")

    return app


class WebFiles(StaticFiles):
    """The page's files, which the browser checks are current before each use."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = FRESH
        return response

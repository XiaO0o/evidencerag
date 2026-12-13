"""The HTTP API: POST /ask answers a question about one paper.

`create_app` wraps an ask service (evidencerag.ask), which holds the setting, the
papers, the stored responses and the budget. scripts/serve.py builds the service from a
recorded answer experiment and serves the app on 127.0.0.1 only, without
authentication.

Status codes:
- 200: an answer, a refusal, or a reply that could not be used, as "outcome" says;
- 404: the paper is not one of train or dev;
- 422: the question is empty or longer than 1,000 characters, or the body is not
  {"paper_id": ..., "question": ...};
- 502: the Claude API failed;
- 503: no response is stored for the request, and the service is offline or its
  budget is spent.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from evidencerag import ask

STATUS = {
    ask.UnknownPaper: 404,
    ask.InvalidQuestion: 422,
    ask.ClaudeError: 502,
    ask.NotStored: 503,
    ask.BudgetSpent: 503,
}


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


def create_app(service: ask.AskService) -> FastAPI:
    app = FastAPI(
        title="EvidenceRAG",
        summary="Answers about a QASPER paper, citing its paragraphs, or a refusal",
    )

    @app.post(
        "/ask",
        responses={
            404: {"description": "The paper is not one of train or dev"},
            422: {"description": "The question is empty or too long"},
            502: {"description": "The Claude API failed"},
            503: {"description": "Not stored, and offline or the budget is spent"},
        },
    )
    def answer(body: Question) -> Reply:
        # A plain function, which FastAPI runs in a worker thread: the server keeps
        # responding while a question waits for retrieval or Claude. The service
        # still answers one question at a time.
        try:
            return service.ask(body.paper_id, body.question)
        except ask.AskError as error:
            raise HTTPException(STATUS[type(error)], str(error)) from error

    return app

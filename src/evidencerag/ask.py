"""Answer a question about one paper with the setting of a recorded answer experiment.

This is the service behind POST /ask (evidencerag.api), without the web framework. It
is built from a recorded answer experiment whose answerer is Claude:
- the experiment's config names its contexts (a recorded retrieval experiment and k)
  and its answerer (model, effort, prompt, max_tokens);
- the retrieval experiment's config names every retrieval parameter.
No setting is written a second time, so a question is answered as in the experiment.
The retriever ranks the paper's units for the question, and the first k are given to
Claude with the paper's abstract (evidencerag.claude_answers). The answer and the
paragraphs it cites are then read from the response.

The papers are those of train and dev, read from PostgreSQL (evidencerag.database), and
pgvector scores their paragraph vectors; the test split is not loaded. The experiments
read the same paragraphs and vectors from files.

A request whose response is stored costs nothing. The evaluation responses
(data/responses/) are looked up first, then those of questions asked here before
(data/responses-ask/). A train question asked word for word about its paper makes
exactly the request of the experiment, so it gets the recorded answer. A new request is
sent to the Claude API at standard prices, and its response is stored under
data/responses-ask/, apart from the evaluation responses. It is sent only while what
the service has spent is below its budget, and never when it runs offline. Questions
are answered one at a time.

As a question goes through, the service notes what it reached in a trace (TRACED),
which the API logs, also for a question that fails half way.
"""

import json
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from evidencerag import answer_runs as runs
from evidencerag import claude_answers as claude
from evidencerag import dense
from evidencerag.qasper_process import abstract_id
from evidencerag.responses import RESPONSES_DIR, ResponseStore, request_key
from evidencerag.retrieval import (
    dense_stores,
    make_retriever,
    on_device,
    stores_on_device,
)
from evidencerag.retrieval import devices as devices_of

ASK_RESPONSES_DIR = Path("data/responses-ask")
MAX_QUESTION_CHARS = 1000
# How long one attempt of a new request may wait for Claude, and how often the SDK
# tries again. Its own default is 10 minutes; the live answers took about 2 s.
TIMEOUT_SECONDS = 60
MAX_RETRIES = 2
# What `AskService.ask` notes in a trace, in the order it reaches it: the paragraphs
# given to Claude and the retrieval time; the request's key; whether its response was
# stored and what it cost; the outcome, the paragraphs cited and the answer time.
TRACED = (
    "context",
    "retrieval_seconds",
    "request_key",
    "stored",
    "cost_usd",
    "outcome",
    "citations",
    "answer_seconds",
)

# Sends a request to the Claude API and returns the response as it is stored.
Send = Callable[[dict], dict]


class AskError(Exception):
    """A question the service does not answer; the API gives each kind a status code."""


class UnknownPaper(AskError):
    """The paper is not one of train or dev."""


class InvalidQuestion(AskError):
    """The question is empty, or longer than MAX_QUESTION_CHARS."""


class NotStored(AskError):
    """No response is stored for the request, and the service is offline."""


class BudgetSpent(AskError):
    """No response is stored for the request, and the budget is spent."""


class ClaudeError(AskError):
    """The Claude API failed to answer the request."""


@dataclass(frozen=True)
class Setting:
    """What a recorded answer experiment does with a question."""

    experiment: str
    retrieval: str
    retriever: dict
    k: int
    answerer: claude.Settings


def load_setting(experiment: Path) -> Setting:
    """The setting of a recorded answer experiment whose answerer is Claude.

    The retrieval experiment that its contexts name is read from the same folder of
    experiments.
    """
    config_path = experiment / "config.json"
    if not (experiment / "results.json").exists():
        raise ValueError(f"{experiment} is not a recorded experiment (no results.json)")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    problems = runs.config_problems(config)
    if problems:
        raise ValueError(f"{config_path}: " + "; ".join(problems))
    parameters = dict(config["answerer"])
    if parameters.pop("method", None) != "claude":
        raise ValueError(f"{config_path}: only a Claude answerer can be served")
    contexts = config["contexts"]
    if contexts.get("annotated_first"):
        raise ValueError(
            f"{config_path}: annotated_first moves the annotated evidence to the top, "
            "and a new question has no annotations"
        )
    retrieval_path = experiment.parent / contexts["retrieval"] / "config.json"
    retrieval = json.loads(retrieval_path.read_text(encoding="utf-8"))
    if "retriever" not in retrieval:
        raise ValueError(f"{retrieval_path} is not a retrieval experiment")
    return Setting(
        experiment=experiment.resolve().name,
        retrieval=contexts["retrieval"],
        retriever=retrieval["retriever"],
        k=contexts["k"],
        answerer=claude.Settings.from_config(parameters),
    )


def check_question(question: str) -> None:
    """Refuse an empty question, or one longer than MAX_QUESTION_CHARS.

    The text is otherwise used as given, spaces included: a train question asked word
    for word makes the request of the experiment only if nothing is changed.
    """
    if not question.strip():
        raise InvalidQuestion("the question is empty")
    if len(question) > MAX_QUESTION_CHARS:
        raise InvalidQuestion(
            f"the question has {len(question):,} characters; "
            f"at most {MAX_QUESTION_CHARS:,} are accepted"
        )


def check_budget(budget_usd: float) -> None:
    """Refuse a budget below $0, or NaN, which would never count as spent."""
    if not budget_usd >= 0:
        raise ValueError(f"the budget must be $0 or more, got {budget_usd!r}")


def claude_sender() -> Send:
    """Send requests with the Anthropic SDK; credentials from `ant auth login`.

    ANTHROPIC_API_KEY works too. Without credentials it raises ValueError at once: the
    SDK would only fail at the first new question, and with a TypeError. Each attempt
    waits at most TIMEOUT_SECONDS for Claude, and the SDK tries MAX_RETRIES times
    more. Every error of the SDK that remains (anthropic.AnthropicError: the API's, a
    timeout, no connection) is raised as ClaudeError.
    """
    import anthropic

    client = anthropic.Anthropic(timeout=TIMEOUT_SECONDS, max_retries=MAX_RETRIES)
    if (
        client.api_key is None
        and client.auth_token is None
        and client.credentials is None
    ):
        raise ValueError(
            "no credentials for the Claude API: run `ant auth login` or set "
            "ANTHROPIC_API_KEY, or answer stored questions only (serve.py --offline)"
        )

    def send(request: dict) -> dict:
        try:
            message = client.messages.create(**request)
        except anthropic.AnthropicError as error:
            raise ClaudeError(f"the Claude API failed: {error}") from error
        return message.to_dict(mode="json")

    return send


class AskService:
    """Answers questions about the papers with one setting, within a budget.

    `papers` gives a paper's units in corpus order (database.Papers for the API).
    `send` is None when the service is offline. `spent_usd` is what the service has
    spent on new requests since it was built. `database`, when given, is where the
    papers come from (database.Database). `devices` are those the retriever's models
    run on, by default those of the setting.
    """

    def __init__(
        self,
        setting: Setting,
        papers: Mapping[str, list[dict]],
        retriever: Callable[..., list[dict]],
        evaluation: ResponseStore,
        asked: ResponseStore,
        send: Send | None,
        budget_usd: float,
        *,
        database=None,
        devices: list[str] | None = None,
    ):
        check_budget(budget_usd)
        self.setting = setting
        self.papers = papers
        self.database = database
        self.devices = devices if devices is not None else devices_of(setting.retriever)
        self.retriever = retriever
        self.evaluation = evaluation
        self.asked = asked
        self.send = send
        self.budget_usd = budget_usd
        self.spent_usd = 0.0
        self._one_at_a_time = threading.Lock()

    def ask(self, paper_id: str, question: str, trace: dict | None = None) -> dict:
        """The answer to a question about a paper, what it cites, and how it was made.

        The answer is None when Claude declines or its reply cannot be used; the
        outcome says which (claude_answers.OUTCOMES). `trace`, when given, gets the
        fields of TRACED as the question reaches them; one that fails half way leaves
        those it reached.
        """
        trace = {} if trace is None else trace
        check_question(question)
        units = self.papers.get(paper_id)
        if units is None:
            raise UnknownPaper(
                f"paper {paper_id!r} is not one of the {len(self.papers):,} papers "
                "of train and dev"
            )
        by_id = {unit["paragraph_id"]: unit for unit in units}
        with self._one_at_a_time:
            started = time.perf_counter()
            ranked = self.retriever(units, question, top_k=self.setting.k)
            retrieved = time.perf_counter()
            context = [by_id[result["paragraph_id"]] for result in ranked]
            trace["context"] = [unit["paragraph_id"] for unit in context]
            trace["retrieval_seconds"] = retrieved - started
            request = claude.build_request(
                self.setting.answerer,
                question,
                by_id.get(abstract_id(paper_id)),
                context,
                self.setting.k,
            )
            key = trace["request_key"] = request_key(
                request, self.setting.answerer.repeat
            )
            response, stored, cost = self._response(request, key)
            trace["stored"], trace["cost_usd"] = stored, cost
            answer, outcome = claude.read_answer(response, context)
            answered = time.perf_counter()
            trace["outcome"], trace["citations"] = outcome, list(answer.evidence)
            trace["answer_seconds"] = answered - retrieved
        return {
            "paper_id": paper_id,
            "answer": None if answer.refused else answer.text,
            "outcome": outcome,
            "citations": [
                {
                    "paragraph_id": paragraph_id,
                    "section": by_id[paragraph_id]["section_name"] or None,
                    "text": by_id[paragraph_id]["text"],
                }
                for paragraph_id in answer.evidence
            ],
            "context": [unit["paragraph_id"] for unit in context],
            "experiment": self.setting.experiment,
            "request_key": key,
            "stored": stored,
            "cost_usd": cost,
            "retrieval_seconds": retrieved - started,
            "answer_seconds": answered - retrieved,
        }

    def _response(self, request: dict, key: str) -> tuple[dict, bool, float]:
        """The response to a request, whether it was stored, and what it cost now."""
        for store in (self.evaluation, self.asked):
            entry = store.get(key)
            if entry is not None:
                return entry["response"], True, 0.0
        if self.send is None:
            raise NotStored(
                "no response is stored for this request, and the service is offline"
            )
        if self.spent_usd >= self.budget_usd:
            raise BudgetSpent(
                f"the budget of ${self.budget_usd:.2f} is spent "
                f"(${self.spent_usd:.4f}); only stored responses are answered"
            )
        response = self.send(request)
        self.asked.put(request, self.setting.answerer.repeat, response, via="direct")
        cost = claude.cost_usd(self.setting.answerer.model, claude.usage_of(response))
        self.spent_usd += cost
        return response, False, cost


def load_service(
    experiment: Path,
    *,
    database_url: str,
    budget_usd: float,
    offline: bool,
    device: str | None = None,
    responses: Path = RESPONSES_DIR,
    ask_responses: Path = ASK_RESPONSES_DIR,
) -> AskService:
    """The service for a recorded experiment, with the retriever's models loaded.

    The papers and paragraph vectors come from the database at `database_url`, loaded
    by scripts/load_db.py (the db extra). Online, it needs the Anthropic SDK (the
    claude extra); the retriever of the recorded setting needs PyTorch (the dense
    extra). Everything is checked before the models are loaded.

    With `device`, the retriever's models run there instead of on the recorded device,
    such as on the CPU of a container without the Mac's GPU. The paragraph vectors stay
    the recorded ones: only the question is encoded, and the reranker run, there.
    """
    from evidencerag import database as db

    check_budget(budget_usd)
    setting = load_setting(experiment)
    retriever = setting.retriever
    if device is not None:
        retriever = on_device(setting.retriever, device)
    data = db.Database(database_url)
    papers = db.Papers(data)
    stores = {
        name: db.VectorStore(data, name) for name in dense_stores(setting.retriever)
    }
    recorded = (
        {name: name for name in stores}
        if device is None
        else stores_on_device(setting.retriever, device)
    )
    send = None if offline else claude_sender()
    dense.use_stores(lambda settings: stores[recorded[settings.store_name()]])
    return AskService(
        setting,
        papers,
        make_retriever(retriever),
        ResponseStore(responses),
        ResponseStore(ask_responses),
        send,
        budget_usd,
        database=data,
        devices=devices_of(retriever),
    )

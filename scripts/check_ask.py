"""Check POST /ask against a recorded answer experiment, offline on its questions or live.

Usage:
    python scripts/check_ask.py experiments/<id>                # 20 train questions, offline
    python scripts/check_ask.py experiments/<id> --live         # what the live check sends
    python scripts/check_ask.py experiments/<id> --live --yes   # send it
    python scripts/check_ask.py experiments/<id> --device cpu   # the models on the CPU

Both checks ask through the app (evidencerag.api), in this process, with the
experiment's own retriever, over the papers and vectors in PostgreSQL (loaded by
scripts/load_db.py; --database-url, else DATABASE_URL, else the local server). Each
writes a record to the experiment folder with IDs, outcomes, costs and times, what
the database holds, and where the models ran. The records hold no paper text and no
answers, which can quote it. With --device, the retriever's models run there instead
of on the recorded device, as in a container, and the records are named for it, such
as ask_check_cpu.json, beside those of the recorded device.

Offline (ask_check.json): 20 questions of the experiment, drawn with a fixed seed, are
asked word for word about their papers, and the Claude API is never called. For each,
the ten paragraphs must be the question's stored contexts (data/contexts/), the
request the one recorded with its answer, and the answer, citations and outcome those
recorded in data/experiments/<id>/predictions.jsonl, at no cost. Each question must
also have exactly one row in the database's query log, saying what its reply said;
the record gives the IDs of these rows. Exits with an error if any differs.

Live (ask_live_check.json): two questions written here about papers of train, neither
a QASPER question of its paper. Each is asked twice, within a budget of $0.10. The
first time it is sent to the Claude API at standard prices, and its response is stored
under data/responses-ask/, not under data/responses/. The second time it must be
answered from the store, the same, at no cost. Without --yes nothing is sent. The
answers are printed, not recorded. Exits with an error if a check fails. Its questions
are logged too, as every question to the app.

Credentials come from `ant auth login` (or ANTHROPIC_API_KEY). Needs the api, db, dense
and claude extras. Run from the repository root.
"""

import argparse
import json
import random
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from evidencerag import ask
from evidencerag import claude_answers as claude
from evidencerag import contexts as ctx
from evidencerag import evaluation as ev
from evidencerag.provenance import git_state, platform_state
from evidencerag.qasper_source import VERSION
from evidencerag.retrieval import RETRIEVERS

QUESTIONS = 20
SEED = 0
EQUAL = ("context", "request", "answer", "citations", "outcome")
LIVE_BUDGET_USD = 0.10
# The first is answered in its paper; the second is not.
LIVE_QUESTIONS = (
    ("1909.00694", "Which two encoders do the authors compare?"),
    ("2003.07723", "Which GPU was used to train the models?"),
)
EXTRAS = 'python -m pip install -e ".[api,db,dense,claude]"'


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def build(
    experiment: Path,
    database_url: str | None,
    budget_usd: float,
    offline: bool,
    device: str | None,
):
    """The service, its query log, and a client of the app around them, in this process."""
    try:
        from fastapi.testclient import TestClient

        from evidencerag import database as db
        from evidencerag.api import create_app

        service = ask.load_service(
            experiment,
            database_url=db.database_url(database_url),
            budget_usd=budget_usd,
            offline=offline,
            device=device,
        )
    except ImportError as error:
        sys.exit(f"{error}; install the extras: {EXTRAS}")
    except (FileNotFoundError, ValueError, db.DatabaseError) as error:
        sys.exit(str(error))
    queries = db.QueryLog(service.database, git_state())
    return service, queries, TestClient(create_app(service, queries))


def seconds(rows: list[dict], name: str) -> float | None:
    values = [row[name] for row in rows if name in row]
    return ev.mean(values) if values else None


def logged_as_replied(logged: dict, sent: dict, status: int, body: dict) -> bool:
    """Whether a row of the query log says what the reply to the body sent said."""
    expected = {
        "paper_id": sent["paper_id"],
        "question": sent["question"],
        "status": status,
    }
    if status == 200:
        expected |= {
            "error": None,
            "outcome": body["outcome"],
            "request_key": body["request_key"],
            "stored": body["stored"],
            "cost_usd": body["cost_usd"],
            "context": body["context"],
            "citations": [c["paragraph_id"] for c in body["citations"]],
        }
    else:
        expected["error"] = body["detail"]
    return all(logged[name] == value for name, value in expected.items())


def record_path(experiment: Path, name: str, device: str | None) -> Path:
    """Where a check writes its record: named for the device when one is given."""
    return experiment / (f"{name}.json" if device is None else f"{name}_{device}.json")


def check_offline(
    experiment: Path, processed: Path, database_url: str | None, device: str | None
) -> bool:
    experiment_id = experiment.resolve().name
    predictions = Path("data/experiments") / experiment_id / "predictions.jsonl"
    if not predictions.exists():
        sys.exit(f"{predictions} not found; it is written when the run is recorded")
    with predictions.open(encoding="utf-8") as f:
        chosen = random.Random(SEED).sample([json.loads(line) for line in f], QUESTIONS)
    service, queries, client = build(
        experiment, database_url, budget_usd=0, offline=True, device=device
    )
    setting = service.setting
    contexts, _ = ctx.load(setting.retrieval, "train")
    questions = {
        q["question_id"]: q
        for q in ev.load_annotations(processed / "annotations-train.jsonl")
    }

    before = queries.last_id()
    rows, asked = [], []
    for record in chosen:
        question = questions[record["question_id"]]
        sent = {"paper_id": question["paper_id"], "question": question["question"]}
        reply = client.post("/ask", json=sent)
        row = {
            "question_id": record["question_id"],
            "paper_id": record["paper_id"],
            "status": reply.status_code,
        }
        rows.append(row)
        body = reply.json()
        asked.append((sent, reply.status_code, body))
        if reply.status_code != 200:
            row["error"] = body["detail"]
            continue
        recorded = {
            "context": contexts[record["question_id"]][: setting.k],
            "request": record["generation"]["key"],
            "answer": None if record["refused"] else record["answer"],
            "citations": record["evidence"],
            "outcome": record["generation"]["outcome"],
        }
        given = {
            "context": body["context"],
            "request": body["request_key"],
            "answer": body["answer"],
            "citations": [c["paragraph_id"] for c in body["citations"]],
            "outcome": body["outcome"],
        }
        row |= {f"{name}_equal": given[name] == recorded[name] for name in EQUAL}
        row |= {
            name: body[name]
            for name in (
                "outcome",
                "stored",
                "cost_usd",
                "retrieval_seconds",
                "answer_seconds",
            )
        }

    # Each question's row in the query log, in the order they were asked.
    logged = queries.rows_after(before)
    if len(logged) == len(rows):
        for row, entry, (sent, status, body) in zip(rows, logged, asked, strict=True):
            row["query_id"] = entry["query_id"]
            row["logged_equal"] = logged_as_replied(entry, sent, status, body)

    passed = len(logged) == len(rows) and all(
        row["status"] == 200
        and all(row[f"{name}_equal"] for name in EQUAL)
        and row["stored"]
        and row["cost_usd"] == 0
        and row["logged_equal"]
        for row in rows
    )
    check = {
        "experiment": experiment_id,
        "checked_at": now(),
        **git_state(),
        "database": service.database.describe(),
        "devices": service.devices,
        "platform": platform_state(),
        "offline": True,
        "questions": len(rows),
        "seed": SEED,
        "answered_200": sum(row["status"] == 200 for row in rows),
        "equal": {
            name: sum(row.get(f"{name}_equal", False) for row in rows) for name in EQUAL
        },
        "stored": sum(row.get("stored", False) for row in rows),
        "cost_usd": sum(row.get("cost_usd", 0.0) for row in rows),
        "outcomes": dict(
            sorted(
                Counter(row.get("outcome") for row in rows if "outcome" in row).items()
            )
        ),
        "mean_seconds": {
            "retrieval": seconds(rows, "retrieval_seconds"),
            "answer": seconds(rows, "answer_seconds"),
        },
        "log": {
            "rows": len(logged),
            "first_query_id": logged[0]["query_id"] if logged else None,
            "last_query_id": logged[-1]["query_id"] if logged else None,
            "equal_to_the_replies": sum(row.get("logged_equal", False) for row in rows),
        },
        "per_question": rows,
        "passed": passed,
    }
    path = record_path(experiment, "ask_check", device)
    path.write_text(json.dumps(check, indent=2) + "\n", encoding="utf-8")
    print(
        f"{experiment_id}: {check['answered_200']} of {len(rows)} train questions "
        f"answered offline; equal to the record: "
        + ", ".join(f"{name} {count}" for name, count in check["equal"].items())
    )
    print(f"  stored {check['stored']}, cost ${check['cost_usd']:.2f}")
    if check["answered_200"]:
        print(
            f"  per question: {check['mean_seconds']['retrieval']:.2f} s retrieval, "
            f"{check['mean_seconds']['answer']:.3f} s answer"
        )
    log = check["log"]
    if log["rows"] == len(rows):
        print(
            f"  logged as queries {log['first_query_id']} to {log['last_query_id']}; "
            f"equal to the replies: {log['equal_to_the_replies']} of {len(rows)}"
        )
    else:
        print(f"  logged {log['rows']} rows for {len(rows)} questions")
    for row in rows:
        if row["status"] != 200:
            print(f"  {row['question_id']}: status {row['status']}: {row['error']}")
    print(f"{'passed' if passed else 'FAILED'}; wrote {path}")
    return passed


def check_live(
    experiment: Path,
    processed: Path,
    database_url: str | None,
    send: bool,
    device: str | None,
) -> bool:
    experiment_id = experiment.resolve().name
    annotations = ev.load_annotations(processed / "annotations-train.jsonl")
    train_papers = {q["paper_id"] for q in annotations}
    for paper_id, question in LIVE_QUESTIONS:
        if paper_id not in train_papers:
            sys.exit(f"{paper_id} is not a paper of train")
        if any(
            q["paper_id"] == paper_id and q["question"] == question for q in annotations
        ):
            sys.exit(f"{question!r} is a QASPER question of {paper_id}")
    print(
        f"{experiment_id}: {len(LIVE_QUESTIONS)} questions, each asked twice; the "
        f"first time sent at standard prices (about $0.015 each), within a budget of "
        f"${LIVE_BUDGET_USD:.2f}"
    )
    for paper_id, question in LIVE_QUESTIONS:
        print(f"  {paper_id}: {question}")
    if not send:
        print("Nothing sent. Add --yes to send them.")
        return True

    service, _, client = build(
        experiment,
        database_url,
        budget_usd=LIVE_BUDGET_USD,
        offline=False,
        device=device,
    )
    rows = []
    for paper_id, question in LIVE_QUESTIONS:
        asked = [
            client.post("/ask", json={"paper_id": paper_id, "question": question})
            for _ in range(2)
        ]
        row = {
            "paper_id": paper_id,
            "question": question,
            "status": [reply.status_code for reply in asked],
        }
        rows.append(row)
        if any(reply.status_code != 200 for reply in asked):
            row["errors"] = [reply.json().get("detail") for reply in asked]
            print(f"  {paper_id}: status {row['status']}: {row['errors']}")
            continue
        first, second = (reply.json() for reply in asked)
        key = first["request_key"]
        entry = service.asked.get(key) or service.evaluation.get(key)
        usage = claude.usage_of(entry["response"])
        row |= {
            "first": {
                "stored": first["stored"],
                "cost_usd": first["cost_usd"],
                "outcome": first["outcome"],
                "citations": [c["paragraph_id"] for c in first["citations"]],
                "context": first["context"],
                "request_key": key,
                "retrieval_seconds": first["retrieval_seconds"],
                "answer_seconds": first["answer_seconds"],
            },
            "tokens": {
                "input": usage["input_tokens"],
                "output": usage["output_tokens"],
                "thinking": usage["thinking_tokens"],
            },
            "stored_apart": key in service.asked and key not in service.evaluation,
            "second": {
                "stored": second["stored"],
                "cost_usd": second["cost_usd"],
                "retrieval_seconds": second["retrieval_seconds"],
                "answer_seconds": second["answer_seconds"],
            },
            "second_same": all(
                first[name] == second[name]
                for name in ("answer", "outcome", "citations", "context", "request_key")
            ),
        }
        print(
            f"  {paper_id}: {first['outcome']}, "
            f"{'stored' if first['stored'] else 'sent'} for ${first['cost_usd']:.4f}; "
            f"again: {'stored' if second['stored'] else 'sent'} for "
            f"${second['cost_usd']:.4f}"
        )
        print(f"    answer (not recorded): {first['answer']}")
        print(f"    cites {row['first']['citations']}")

    passed = all(
        row["status"] == [200, 200]
        and row["stored_apart"]
        and row["second"]["stored"]
        and row["second"]["cost_usd"] == 0
        and row["second_same"]
        for row in rows
    )
    check = {
        "experiment": experiment_id,
        "checked_at": now(),
        **git_state(),
        "database": service.database.describe(),
        "devices": service.devices,
        "platform": platform_state(),
        "budget_usd": LIVE_BUDGET_USD,
        "prices_checked": claude.PRICES_CHECKED,
        "sent": sum(not row["first"]["stored"] for row in rows if "first" in row),
        "cost_usd": sum(row["first"]["cost_usd"] for row in rows if "first" in row),
        "spent_usd": service.spent_usd,
        "questions": rows,
        "passed": passed,
    }
    path = record_path(experiment, "ask_live_check", device)
    path.write_text(json.dumps(check, indent=2) + "\n", encoding="utf-8")
    print(
        f"sent {check['sent']} for ${check['cost_usd']:.4f}; "
        f"{'passed' if passed else 'FAILED'}; wrote {path}"
    )
    return passed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", type=Path, help="a recorded answer experiment")
    parser.add_argument(
        "--live", action="store_true", help="the live check, with the Claude API"
    )
    parser.add_argument("--yes", action="store_true", help="send the live questions")
    parser.add_argument(
        "--processed", type=Path, default=Path("data/processed") / f"qasper-v{VERSION}"
    )
    parser.add_argument("--database-url", help="default: DATABASE_URL, else local")
    parser.add_argument(
        "--device",
        choices=RETRIEVERS["dense"].options["device"],
        help="where the retriever's models run (default: as recorded)",
    )
    args = parser.parse_args()
    if args.yes and not args.live:
        sys.exit("--yes sends the live questions; add --live")
    if args.live:
        passed = check_live(
            args.experiment, args.processed, args.database_url, args.yes, args.device
        )
    else:
        passed = check_offline(
            args.experiment, args.processed, args.database_url, args.device
        )
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()

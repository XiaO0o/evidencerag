"""Send the requests of an answer experiment whose answerer is Claude, and store the responses.

Usage:
    python scripts/generate_answers.py experiments/<id>                      # estimate only
    python scripts/generate_answers.py experiments/<id> --yes                # send as a batch
    python scripts/generate_answers.py experiments/<id> --pilot 20 --direct --yes

This is the only script that sends the requests of answer experiments to the Claude
API; the API's ask service (evidencerag.ask) sends only those of new questions, within
a budget. It builds each question's request exactly as scripts/evaluate_answers.py
will look it up (evidencerag.answer_runs, evidencerag.claude_answers). It skips
requests whose response is already stored under data/responses/
(evidencerag.responses). When two questions make the same request, such as one
question asked twice about the same paper, it sends the request once and both read its
response.

Before sending anything, it estimates the cost of the rest:
- input tokens from the API's free token counting on up to 20 of the requests, scaled
  to all of them by their length;
- output tokens from the stored responses of the same model and prompt or, before there
  are any, an assumed 800 per request.
Without --yes it stops there.

It refuses to send anything if what the experiment has already spent (its stored
responses, at the prices in evidencerag.claude_answers) and the estimate together
exceed the config's budget_usd. With --yes it then sends the requests and stores every
response. By default the requests go through
the Message Batches API at half price, usually within an hour. With --direct they go
one at a time, which is quicker for a few requests.

If the script is stopped while it waits for a batch, the next run collects that batch
instead of sending the requests again. Requests that fail are not stored, so running
the script again sends them again.

A dev experiment, which only confirms a recorded train experiment, is refused before
any estimate unless it repeats that experiment unchanged
(evidencerag.answer_runs.confirmation_problems). So is a test experiment unless it is
the one final run of a dev confirmation, unchanged
(evidencerag.answer_runs.final_run_problems).

--pilot N limits the run to N questions drawn with a fixed seed. It is used to check the
format and measure tokens before a full run. Credentials come from `ant auth login`
(or ANTHROPIC_API_KEY). Run from the repository root.
"""

import argparse
import json
import random
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from evidencerag import answer_runs as runs
from evidencerag import claude_answers as claude
from evidencerag.qasper_source import VERSION
from evidencerag.responses import RESPONSES_DIR, ResponseStore, request_key

BATCHES_DIR = Path("data/batches")
COUNTED_REQUESTS = 20
ASSUMED_OUTPUT_TOKENS = 800
SEED = 0


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def api_client():
    try:
        import anthropic
    except ImportError:
        sys.exit(
            'The Anthropic SDK is not installed: python -m pip install -e ".[claude]"'
        )
    return anthropic.Anthropic()


def request_length(request: dict) -> int:
    """Characters a request sends, to scale counted tokens to the other requests."""
    return (
        len(request["system"])
        + sum(len(message["content"]) for message in request["messages"])
        + len(json.dumps(request["output_config"]))
    )


def measured_output_tokens(
    store: ResponseStore, settings: claude.Settings
) -> tuple[float | None, int]:
    """Mean output tokens of the stored responses of this model and prompt, and their number."""
    values = [
        entry["response"]["usage"]["output_tokens"]
        for entry in store.entries()
        if entry["request"]["model"] == settings.model
        and entry["request"]["system"] == claude.PROMPTS[settings.prompt]
    ]
    return (sum(values) / len(values) if values else None), len(values)


def spent_usd(store: ResponseStore, model: str, keys: list[str]) -> tuple[float, int]:
    """Dollars of the stored responses to these requests, and their number."""
    entries = [entry for entry in map(store.get, keys) if entry is not None]
    cost = sum(claude.cost_usd(model, claude.usage_of(e["response"])) for e in entries)
    return cost, len(entries)


def estimate(
    api,
    store: ResponseStore,
    settings: claude.Settings,
    pending: list[dict],
    batch: bool,
) -> dict:
    """Estimated tokens and dollars of the pending requests."""
    counted = random.Random(SEED).sample(pending, min(COUNTED_REQUESTS, len(pending)))
    tokens = sum(
        api.messages.count_tokens(
            **{name: value for name, value in request.items() if name != "max_tokens"}
        ).input_tokens
        for request in counted
    )
    input_tokens = (
        tokens / sum(map(request_length, counted)) * sum(map(request_length, pending))
    )
    mean_output, measured = measured_output_tokens(store, settings)
    output_tokens = (
        ASSUMED_OUTPUT_TOKENS if mean_output is None else mean_output
    ) * len(pending)
    usage = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "service_tier": "batch" if batch else "standard",
    }
    return {
        "counted": len(counted),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "output_basis": f"assumed {ASSUMED_OUTPUT_TOKENS} per request"
        if mean_output is None
        else f"mean of the {measured:,} stored responses of this model and prompt",
        "cost_usd": claude.cost_usd(settings.model, usage),
    }


def send_direct(
    api, store: ResponseStore, requests: dict[str, dict], keys: list[str], repeat: int
) -> None:
    """Send requests one at a time; stop at the first that still fails after retries."""
    import anthropic

    for done, key in enumerate(keys, 1):
        try:
            message = api.messages.create(**requests[key])
        except anthropic.APIError as error:
            sys.exit(f"stopped after {done - 1:,} of {len(keys):,} requests: {error}")
        stored = store.put(
            requests[key], repeat, message.to_dict(mode="json"), via="direct"
        )
        assert stored == key
        if done % 10 == 0 or done == len(keys):
            print(f"  {done:,}/{len(keys):,} stored", flush=True)


def submit_batch(
    api, experiment_id: str, requests: dict[str, dict], keys: list[str], repeat: int
) -> Path:
    """Send the requests as one batch and keep what is needed to collect it later."""
    batch = api.messages.batches.create(
        requests=[{"custom_id": key, "params": requests[key]} for key in keys]
    )
    path = BATCHES_DIR / experiment_id / f"{batch.id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "batch_id": batch.id,
        "experiment": experiment_id,
        "submitted_at": now(),
        "repeat": repeat,
        "status": "submitted",
        "requests": {key: requests[key] for key in keys},
    }
    path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"sent batch {batch.id} with {len(keys):,} requests", flush=True)
    return path


def collect_batch(api, store: ResponseStore, path: Path, poll_seconds: int) -> None:
    """Wait for a batch to end, then store its successful responses."""
    record = json.loads(path.read_text(encoding="utf-8"))
    batch_id = record["batch_id"]
    while True:
        batch = api.messages.batches.retrieve(batch_id)
        if batch.processing_status == "ended":
            break
        counts = batch.request_counts
        print(
            f"  {now()} {batch_id}: {counts.processing:,} processing, "
            f"{counts.succeeded:,} succeeded, {counts.errored:,} errored",
            flush=True,
        )
        time.sleep(poll_seconds)
    results = Counter()
    errors = []
    for item in api.messages.batches.results(batch_id):
        result = item.result
        results[result.type] += 1
        if result.type == "succeeded":
            request = record["requests"][item.custom_id]
            if request_key(request, record["repeat"]) not in store:
                store.put(
                    request,
                    record["repeat"],
                    result.message.to_dict(mode="json"),
                    via="batch",
                    batch_id=batch_id,
                )
        elif result.type == "errored" and len(errors) < 5:
            errors.append(str(result.error))
    record |= {
        "status": "stored",
        "ended_at": now(),
        "results": dict(sorted(results.items())),
        "errors": errors,
    }
    path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"batch {batch_id} ended: "
        + ", ".join(f"{count:,} {kind}" for kind, count in sorted(results.items())),
        flush=True,
    )
    for error in errors:
        print(f"  error: {error}")


def report(
    store: ResponseStore, settings: claude.Settings, contexts: dict[str, list[dict]]
) -> None:
    """Outcomes, tokens and cost of the stored responses to this run's requests."""
    details = []
    for key, context in contexts.items():
        entry = store.get(key)
        if entry is None:
            continue
        _, outcome = claude.read_answer(entry["response"], context)
        details.append(
            {
                "outcome": outcome,
                "model": settings.model,
                "via": entry["via"],
                "usage": claude.usage_of(entry["response"]),
            }
        )
    print(f"stored: {len(details):,} of {len(contexts):,} responses")
    if not details:
        return
    summary = claude.summarise_generation(details)
    print(
        "  outcomes: "
        + ", ".join(
            f"{name} {count:,}" for name, count in summary["outcomes"].items() if count
        )
    )
    per_question = summary["tokens"]["per_question"]
    thinking = per_question["thinking_tokens"]
    print(
        f"  tokens per response: {per_question['input_tokens']:,.0f} in, "
        f"{per_question['output_tokens']:,.0f} out"
        + ("" if thinking is None else f" ({thinking:,.0f} of them thinking)")
    )
    print(
        f"  cost of these responses: ${summary['cost_usd']:.2f} "
        f"(prices checked {claude.PRICES_CHECKED})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", type=Path, help="folder containing config.json")
    parser.add_argument("--yes", action="store_true", help="send the requests")
    parser.add_argument(
        "--direct", action="store_true", help="send one at a time instead of a batch"
    )
    parser.add_argument(
        "--pilot", type=int, help="only this many questions, drawn with a fixed seed"
    )
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument(
        "--processed", type=Path, default=Path("data/processed") / f"qasper-v{VERSION}"
    )
    parser.add_argument("--responses", type=Path, default=RESPONSES_DIR)
    args = parser.parse_args()

    experiment_id = args.experiment.resolve().name
    config_path = args.experiment / "config.json"
    if not config_path.exists():
        sys.exit(f"{config_path} not found")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    problems = runs.config_problems(config)
    if not problems and config["split"] == "dev":
        # Nothing is estimated or sent for a dev run that does not repeat its train
        # experiment unchanged.
        problems = runs.confirmation_problems(
            config, config_path.resolve().parent.parent
        )
    elif not problems and config["split"] == "test":
        # Nor for a test run that is not the one final run of a dev confirmation.
        problems = runs.final_run_problems(
            config,
            config_path.resolve().parent.parent,
            config_path.resolve().parent.name,
        )
    if problems:
        sys.exit(f"{config_path}: " + "\n  ".join(problems))
    parameters = dict(config["answerer"])
    if parameters.pop("method", None) != "claude":
        sys.exit(f"{config_path}: only a claude answerer sends requests")
    if "budget_usd" not in config:
        sys.exit(
            f"{config_path}: set budget_usd, the most this experiment may spend, "
            "before sending requests"
        )
    try:
        settings = claude.Settings.from_config(parameters)
        inputs = runs.load_inputs(config, args.processed)
    except (FileNotFoundError, ValueError) as error:
        sys.exit(str(error))

    question_ids = [q["question_id"] for q in inputs.questions]
    chosen = set(question_ids)
    if args.pilot is not None:
        if not 0 < args.pilot <= len(question_ids):
            sys.exit(f"--pilot must be from 1 to {len(question_ids):,}")
        chosen = set(random.Random(SEED).sample(question_ids, args.pilot))
    # Every request of the experiment, to count what it has spent; then this run's.
    requests, contexts, run = {}, {}, []
    for question in inputs.questions:
        context = inputs.context(question)
        request = claude.build_request(
            settings,
            question["question"],
            inputs.abstract(question),
            context,
            inputs.max_paragraphs,
        )
        key = request_key(request, settings.repeat)
        requests[key], contexts[key] = request, context
        if question["question_id"] in chosen:
            run.append(key)

    store = ResponseStore(args.responses)
    api = None
    waiting = [
        path
        for path in sorted((BATCHES_DIR / experiment_id).glob("*.json"))
        if json.loads(path.read_text(encoding="utf-8"))["status"] != "stored"
    ]
    for path in waiting:
        api = api or api_client()
        print(f"collecting batch {path.stem}, sent earlier", flush=True)
        collect_batch(api, store, path, args.poll_seconds)

    distinct = len(set(run))
    missing = store.missing(run)
    scope = f"pilot of {len(run):,}" if args.pilot else f"{len(run):,}"
    print(
        f"{experiment_id}: {scope} questions, {distinct:,} distinct requests; "
        f"{distinct - len(missing):,} already stored, {len(missing):,} to send"
    )
    spent, stored = spent_usd(store, settings.model, list(requests))
    print(
        f"  spent so far ${spent:.2f} on the {stored:,} stored responses of this "
        f"experiment; budget ${config['budget_usd']:.2f}"
    )
    if missing:
        api = api or api_client()
        cost = estimate(
            api, store, settings, [requests[k] for k in missing], not args.direct
        )
        prices = "standard" if args.direct else "batch"
        print(
            f"  input tokens  about {cost['input_tokens']:,.0f} "
            f"(counted on {cost['counted']} requests, scaled by length)"
        )
        print(
            f"  output tokens about {cost['output_tokens']:,.0f} ({cost['output_basis']})"
        )
        print(
            f"  estimated cost ${cost['cost_usd']:.2f} at {prices} prices checked "
            f"{claude.PRICES_CHECKED}"
        )
        if spent + cost["cost_usd"] > config["budget_usd"]:
            sys.exit(
                "What is spent and the estimate exceed the budget, so nothing was sent."
            )
        if not args.yes:
            print("Nothing sent. Add --yes to send these requests.")
            return
        if args.direct:
            send_direct(api, store, requests, missing, settings.repeat)
        else:
            path = submit_batch(api, experiment_id, requests, missing, settings.repeat)
            collect_batch(api, store, path, args.poll_seconds)
    report(store, settings, {key: contexts[key] for key in run})


if __name__ == "__main__":
    main()

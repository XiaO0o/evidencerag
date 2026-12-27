"""Ask the agent on an Agent Server one or more questions about a paper.

Usage, while the server runs (see docs/usage.md):
    python scripts/ask_server.py 1908.04531 --user alice "How large was the dataset?"
    python scripts/ask_server.py 1908.04531 --user alice --thread <ID> "And its sources?"

The server has one graph, and keeps three kinds of things for it:

- An assistant is the graph with settings of its own. Here every paper has one, and its
  setting is the paper. This script makes it when it is needed for the first time.
- A thread is a conversation. It is still there when this script ends, and when the server
  is started again. With --thread, the script goes on with an earlier one. It belongs to
  the user who began it.
- A run is one question in a thread.

Every question can cost up to six paid requests to the Claude API, on the key of the
server. So this script asks you before it sends anything. With --yes it does not ask.

The server wants to know who is asking. --user names a user whose token is in .env, where
scripts/add_agent_user.py puts it. With --url the script asks a server somewhere else. Run
from the repository root.
"""

import argparse
import json
import os
import sys
from uuid import NAMESPACE_URL, UUID, uuid5

import httpx
from dotenv import load_dotenv
from langgraph_sdk import get_sync_client
from langgraph_sdk.client import SyncLangGraphClient

from evidencerag.agent.middleware import MAX_REQUESTS
from evidencerag.agent.open_papers import open_papers

# Where `langgraph dev` listens, and the name of the graph in its langgraph.json.
URL = "http://127.0.0.1:2024"
GRAPH = "paper_agent"


class RunFailed(Exception):
    """The server could not answer; the text is what it says about it."""


def client_for(url: str, user: str) -> SyncLangGraphClient:
    """A client that sends the user's token along with every request."""
    address = httpx.URL(url)
    if address.scheme != "https" and address.host not in ("127.0.0.1", "localhost"):
        sys.exit("a token goes to another computer only over https")
    tokens = json.loads(os.getenv("AGENT_TOKENS") or "{}")
    if user not in tokens:
        sys.exit(f"{user} has no token: python scripts/add_agent_user.py {user}")
    return get_sync_client(
        url=url,
        headers={"Authorization": f"Bearer {tokens[user]}"},
        # Without this, the client sends the LangSmith key too if it finds one.
        api_key=None,
    )


def assistant_for(client, paper_id: str) -> str:
    """The ID of the paper's assistant, which is made if there is none yet."""
    assistant = client.assistants.create(
        GRAPH,
        # The settings: what the agent finds in runtime.context.
        context={"paper_id": paper_id},
        name=paper_id,
        # The same ID every time, so that a paper does not get a second assistant.
        assistant_id=str(uuid5(NAMESPACE_URL, f"https://arxiv.org/abs/{paper_id}")),
        if_exists="do_nothing",
    )
    return assistant["assistant_id"]


def show(messages: list[dict]) -> None:
    """Print the searches among these messages, and what they found."""
    for message in messages:
        for call in message.get("tool_calls") or []:
            print(f"  {call['name']}: {', '.join(map(str, call['args'].values()))}")
        if message["type"] == "tool":
            print(f"  found: {', '.join(message['artifact'] or []) or 'nothing'}")


def ask(client, thread_id: str, assistant_id: str, question: str) -> dict:
    """Run a question in a thread, print its searches as they come, return the answer."""
    answer = None
    parts = client.runs.stream(
        thread_id,
        assistant_id,
        input={"messages": [{"role": "user", "content": question}]},
        # A part for each step of the graph: what the step changed in the state.
        stream_mode="updates",
    )
    for part in parts:
        if part.event == "error":
            raise RunFailed(f"{part.data['error']}: {part.data['message']}")
        if part.event == "updates":
            for update in part.data.values():
                # A hook that changed nothing sends None.
                show((update or {}).get("messages", []))
                answer = (update or {}).get("answer", answer)
    if answer is None:
        raise RunFailed("the run ended without an answer")
    return answer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paper_id")
    parser.add_argument("questions", nargs="+", metavar="question")
    parser.add_argument("--user", required=True, help="who is asking")
    parser.add_argument("--thread", type=UUID, help="go on with this conversation")
    parser.add_argument("--url", default=URL, help="the server (default: %(default)s)")
    parser.add_argument("--yes", action="store_true", help="send without asking")
    args = parser.parse_args()
    if args.paper_id not in open_papers():
        sys.exit(f"the server does not have paper {args.paper_id}")
    # What the shell already sets is kept.
    load_dotenv(".env")
    client = client_for(args.url, args.user)

    print(
        f"At most {len(args.questions) * MAX_REQUESTS} paid requests, and none once the "
        "budget of the conversation is spent."
    )
    if not args.yes and input("Send? [y/N] ").strip().lower() != "y":
        sys.exit("Not sent.")
    try:
        with client:
            assistant_id = assistant_for(client, args.paper_id)
            thread_id = str(args.thread or client.threads.create()["thread_id"])
            for question in args.questions:
                print(f"\n{question}")
                answer = ask(client, thread_id, assistant_id, question)
                print(f"{answer['outcome']}: {answer['text'] or '(no answer)'}")
                if answer["evidence"]:
                    print(f"cites: {', '.join(answer['evidence'])}")
            spent = client.threads.get_state(thread_id)["values"]["spent_usd"]
    except httpx.ConnectError:
        sys.exit(f"no server at {args.url}")
    except (RunFailed, httpx.HTTPError) as error:
        sys.exit(f"the server failed: {error}")
    print(f"\n${spent:.6f} for this conversation. To go on: --thread {thread_id}")


if __name__ == "__main__":
    main()

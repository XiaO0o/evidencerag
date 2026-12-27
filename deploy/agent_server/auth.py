"""Who may use the agent's server, and what they may do there.

Every user has a token, a long random text that goes along with each request. The server
finds out from it who is asking (authentication). Then it asks one of the rules below
whether this user may do what the request wants (authorization). langgraph.json tells the
server where this file is.

The tokens are in AGENT_TOKENS in .env, by the name of the user. scripts/add_agent_user.py
makes them.
"""

import hmac
import json
import os
from uuid import NAMESPACE_URL, uuid5

from langgraph_sdk import Auth

from evidencerag.agent.open_papers import open_papers

auth = Auth()
TOKENS = json.loads(os.getenv("AGENT_TOKENS") or "{}")
if not TOKENS or min(map(len, TOKENS.values())) < 32:
    raise ValueError("AGENT_TOKENS has no user; scripts/add_agent_user.py makes one")

# What scripts/ask_server.py fills in when it runs a question. The server itself adds the
# last two.
FILLED_IN = {"input", "config", "stream_mode", "checkpoint_during", "durability"}
# Where a run begins, if not at the end of its conversation.
PLACE = {"thread_id", "checkpoint_id", "checkpoint_ns", "checkpoint_map"}


@auth.authenticate
async def user_of(authorization: str | None) -> dict:
    """Before anything else: whose token came with this request?"""
    given = (authorization or "").encode()
    for name, token in TOKENS.items():
        # How long == takes shows how much of a token is right. This always takes as long.
        if hmac.compare_digest(given, f"Bearer {token}".encode()):
            return {"identity": name}
    raise Auth.exceptions.HTTPException(
        status_code=401, detail="no user has this token"
    )


# For each request, the server asks the rule that fits it best. True allows it, and False
# refuses it. A filter allows it for what has this mark in its metadata. For the rest the
# server says "not found", so that nobody learns what others have.


def own(ctx: Auth.types.AuthContext) -> dict:
    """The filter for what belongs to the user who is asking."""
    return {"owner": ctx.user.identity}


@auth.on
async def anything_else(ctx: Auth.types.AuthContext, value: dict) -> bool:
    """What has no rule of its own below, such as changing what is stored."""
    return False


@auth.on.threads.create
async def begin(ctx: Auth.types.AuthContext, value: dict) -> dict:
    """A new conversation is marked with its owner, whatever the client wrote there."""
    value.setdefault("metadata", {})["owner"] = ctx.user.identity
    return own(ctx)


@auth.on(resources="threads", actions=["read", "search"])
async def look(ctx: Auth.types.AuthContext, value: dict) -> dict:
    """Everyone sees only their own conversations."""
    return own(ctx)


@auth.on.threads.create_run
async def ask(ctx: Auth.types.AuthContext, value: dict) -> dict:
    """One question at the end of a conversation of one's own."""
    if not is_one_question(value):
        raise Auth.exceptions.HTTPException(
            status_code=403, detail="send one question, and nothing else"
        )
    return own(ctx)


def is_one_question(run: dict) -> bool:
    """Whether a run looks like those of scripts/ask_server.py.

    What else a client can ask for would mostly get around the budget or the checks:

    - A command changes what is stored, for example the cost.
    - From an earlier checkpoint, the conversation goes on with an earlier cost.
    - interrupt_after or a low recursion_limit stops a run before its cost is added.
    - A message with the ID of an earlier one takes its place, even that of a search
      result.
    """
    asked = run["kwargs"]
    filled_in = {name for name, value in asked.items() if value}
    settings = asked["config"]
    if (
        filled_in - FILLED_IN
        or settings.keys() - {"configurable"}
        or settings["configurable"].keys() & PLACE
        # With "create", the run would begin a conversation that has no owner.
        or run["if_not_exists"] != "reject"
    ):
        return False
    match asked["input"]:
        case {"messages": [{"content": str(question)}]}:
            message = {"role": "user", "content": question}
            return asked["input"] == {"messages": [message]}
    return False


@auth.on.assistants.create
async def settle(ctx: Auth.types.AuthContext, value: dict) -> bool:
    """The assistant of a paper, exactly as scripts/ask_server.py makes it.

    All users share the assistants. Someone could otherwise make one that answers
    questions about a paper from the text of another.
    """
    paper_id = (value["context"] or {}).get("paper_id")
    filled_in = {name: given for name, given in value.items() if given}
    return paper_id in open_papers() and filled_in == {
        "graph_id": "paper_agent",
        "assistant_id": str(uuid5(NAMESPACE_URL, f"https://arxiv.org/abs/{paper_id}")),
        "name": paper_id,
        "context": {"paper_id": paper_id},
    }


@auth.on.assistants.read
async def use(ctx: Auth.types.AuthContext, value: dict) -> bool:
    """The server also asks this when a question goes to an assistant."""
    return True

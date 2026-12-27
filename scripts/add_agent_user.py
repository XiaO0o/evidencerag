"""Give a new user of the agent's server a token.

Usage, from the root of the repository:
    python scripts/add_agent_user.py alice

The token goes into AGENT_TOKENS in .env and is not printed. The server and
scripts/ask_server.py read it there. A server that is already running does not know the
user until it is started again, or deployed again in the cloud.
"""

import argparse
import json
import secrets
import sys

from dotenv import dotenv_values, set_key

ENV = ".env"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name")
    name = parser.parse_args().name
    tokens = json.loads(dotenv_values(ENV).get("AGENT_TOKENS") or "{}")
    if name in tokens:
        sys.exit(f"{name} already has a token")
    # 32 random bytes, which nobody can guess.
    tokens[name] = secrets.token_urlsafe(32)
    set_key(ENV, "AGENT_TOKENS", json.dumps(tokens))
    print(f"{name} has a token now, in AGENT_TOKENS in {ENV}")


if __name__ == "__main__":
    main()

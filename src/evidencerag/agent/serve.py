"""What the agent has to do itself on a server.

A script asks through run.ask_agent, which does part of the work around the graph: it
checks the question, adds the abstract, keeps the papers' conversations apart, and checks
the citations. On LangChain's Agent Server nothing stands around the graph. What a client
sends goes in, and what the graph returns goes out. So the graph does these things itself
there, in two hooks that run once for each question. The rest is the same agent.

The server's own files are in deploy/agent_server.
"""

from collections.abc import Mapping
from typing import Annotated, NotRequired

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.agents.middleware.types import OmitFromInput, PrivateStateAttr
from langchain.messages import HumanMessage, RemoveMessage

from evidencerag.agent.build import read_answer
from evidencerag.agent.run import check, first_message, follow_up
from evidencerag.ask import AskError


class ServedState(AgentState):
    """The agent's state, and what the hooks below note in it for a conversation.

    None of it is taken from what a client sends with a question.
    """

    # The paper of the conversation. A client can read it.
    paper_id: NotRequired[Annotated[str, OmitFromInput]]
    # The checked answer to the last question, for the client: its text, the IDs of the
    # paragraphs it cites, and the outcome (build.read_answer).
    answer: NotRequired[Annotated[dict, OmitFromInput]]
    # How many messages the conversation had when its last question was answered.
    answered: NotRequired[Annotated[int, PrivateStateAttr]]


class Served(AgentMiddleware):
    """Does on a server what run.ask_agent does for a script.

    What a client did wrong is a ValueError here, because the server passes its text on.
    Of an error it does not know, it tells the client only the name.
    """

    state_schema = ServedState

    def __init__(self, papers: Mapping[str, list[dict]]):
        super().__init__()
        self.papers = papers

    def before_agent(self, state: ServedState, runtime) -> dict:
        """Before a question: check it, and put it the way the model gets it."""
        paper_id = runtime.context.paper_id
        messages = state.get("messages")
        if not messages or messages[-1].type != "human":
            raise ValueError("the last message has to be the user's question")
        *before, message = messages
        try:
            check(self.papers, paper_id, message.text)
        except AskError as error:
            raise ValueError(str(error)) from error
        # An answer can cite what an earlier question found, so a conversation has one
        # paper. The server would let another paper's assistant go on with it.
        about = state.get("paper_id", paper_id)
        if about != paper_id:
            raise ValueError(
                f"this conversation is about paper {about}, not {paper_id}"
            )
        answered = state.get("answered", 0)
        if answered:
            content = follow_up(message.text)
        else:
            content = first_message(self.papers[paper_id], message.text)
        # Only questions with an answer stay. What a failed run left behind goes: Claude
        # refuses a conversation in which a search has no result. So does anything else
        # that a client sent along, such as a search result of its own making.
        left_over = [RemoveMessage(id=old.id) for old in before[answered:]]
        return {
            "paper_id": paper_id,
            # With the same ID, the new message takes the place of the client's.
            "messages": [*left_over, HumanMessage(content, id=message.id)],
        }

    def after_agent(self, state: ServedState, runtime) -> dict:
        """After the last reply: check it, and hand out only the checked answer."""
        answer, outcome = read_answer(state)
        return {
            "answer": {
                "text": answer.text,
                "evidence": list(answer.evidence),
                "outcome": outcome,
            },
            # The model's reply as it was, before the check.
            "structured_response": None,
            "answered": len(state["messages"]),
        }

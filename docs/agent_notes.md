# Agent notes

The agent built with LangChain (`src/evidencerag/agent/`): what its requests hold, how they were made cheaper, and what was left out. At the end, a second version on Deep Agents. How to run them is in [usage.md](usage.md#agent).

The agents have not been evaluated. The numbers here are from single runs on two papers of the train split, measured by hand and not recorded as experiments. They cannot be compared with those in the README.

## What a request holds (2026-12-26)

The model remembers nothing between two requests. Each request sends the whole conversation again: the instructions, the abstract, the questions and answers so far, and every paragraph the searches found. So requests grow. In one conversation of five questions about a paper, the first request had 1,604 tokens and the last had 11,191.

Two changes make this cheaper.

### A paragraph is sent once

In that conversation the searches returned 30 paragraphs, and 14 of them had been found before. Every copy stayed in the conversation and was sent again with each later request.

Now a request holds the text of a paragraph only where it was first found. Later results give its ID and say "Already given above." Only the request is shortened: the conversation keeps every result as the search returned it.

The search tool could not do this itself. The model may ask for two searches in one reply. They run side by side, and neither sees what the other finds. Three of the 14 copies came from such a pair.

### The start of a request comes from the cache

Claude can keep a request for five minutes. If the next request begins with the same text, that part is read from the cache for a tenth of the price. Putting text into the cache costs a quarter more than reading it the normal way.

This suits a conversation, because each request begins with the one before it. It works only as long as nothing that was already sent changes. A test checks that.

### What it saved

The same five questions were asked before the changes and again after them, each time as one conversation with Claude Haiku 5.5:

| | Before | After |
| --- | --- | --- |
| Requests | 10 | 9 |
| Tokens read | 76,333 | 52,332 |
| Of these, from the cache | 0 | 44,164 |
| Cost | $0.0084 | $0.0022 |
| Questions answered | 5 | 5 |
| Mean Evidence-F1 | 0.62 | 0.80 |

The model does not search the same way every time, so not all of this comes from the changes. The tokens of the second run show what each change is worth. Only the last line was paid. The others are computed for the same conversation, with the length of the repeated paragraphs estimated.

| | Cost of the input | Saved |
| --- | --- | --- |
| Neither change | $0.0069 | |
| Each paragraph once | $0.0052 | 24% |
| The cache | $0.0021 | 70% |
| Both | $0.0015 | 79% |

Limits of the comparison:

- Five questions about one paper cannot show whether the answers got better or worse. The higher Evidence-F1 may be chance.
- The paper, 1903.03467, has 20 paragraphs, less than half of the median in train. Searches in a short paper find the same paragraphs more often. It was not picked by hand: it is the first in a random order that has an open license and at least five questions.
- The questions were asked right after each other. If more than five minutes pass before the next question, the whole conversation has to go into the cache again.

## What was left out

LangChain has middleware for long conversations. Two of them were tried with a made-up model, and neither is used:

- **`SummarizationMiddleware`** replaces old messages with a summary. The paragraphs are then gone, and an answer that cites one of them is refused, because the code no longer finds it among the results. The summary is also one more paid request, which the agent's budget did not count.
- **`ContextEditingMiddleware`** clears old search results from the request. But follow-up questions are often answered from them: in both runs above, the second and the fourth question needed no new search. Clearing also changes text that was already sent, so the cache no longer fits.

There is little need for either. Once each paragraph is sent only once, all searches together can send no more than the whole paper. For the median paper in train that is about 9,000 tokens, estimated from its length.

## A version on Deep Agents (2026-12-26)

[Deep Agents](https://docs.langchain.com/oss/python/deepagents/overview) is LangChain's `create_agent` with more already added: tools for files, a subagent to hand work to, skills, and middleware that shortens long conversations. `src/evidencerag/agent/deep.py` uses it for a second agent. It answers questions too, and it can write a brief of the paper, about one page long. It searches with the same tool and is held to the same budget.

### It is not needed here

The agent for questions stays on `create_agent`. Deep Agents would only make its requests longer. This is the first request for the same question about 1903.03467:

| | Tools | Characters |
| --- | --- | --- |
| The agent for questions | 1 | 3,647 |
| `create_deep_agent`, with the search tool and nothing else set | 9 | 11,899 |
| The second agent, which leaves most of that out | 2 | 7,154 |

A brief of one paper does not need Deep Agents either. One request with the whole paper would cost about the same: roughly $0.0016 for the paper in the run below, estimated from its length. Deep Agents is made for longer tasks, with many documents, many skills or files to write. It is used here to try it out.

### What it leaves out

- **The subagent.** The limits set for an agent do not hold for its subagent. In a test with a made-up model, an agent limited to three requests and $0.002 handed its work to the subagent. The subagent sent 59 requests, and stopped only because the test ended it.
- **Tools that write, list or search files.** The agent can only read files, and only those in `agents/paper_brief/`. That depends on one setting, `virtual_mode`. Without it, the model can read any file on the computer by its full path, for example a `.env` with a key in it. The documentation says that it is off by default. In version 0.7.57 it is on. The code sets it, so the default does not matter.

### A skill is read only when it is needed

What holds for every request is in `instructions.md`, and every request has all of it. How to write a brief is in a skill, `skills/paper-brief/SKILL.md`. A request has only the name and the description of the skill. The model reads the rest if it decides that it needs it.

With one short skill this saves nothing. Its text is 989 characters long, but the skill adds 2,116 characters to every request, most of them to explain how skills work. It would pay off from about three skills of this length, or with one long skill.

### One run

A question and then "Write a brief of this paper.", in one conversation about 1908.04531 with Claude Haiku 5.5:

| Request | Tokens read | Of these, from the cache | The model's reply |
| --- | --- | --- | --- |
| 1 | 3,110 | 0 | Two searches |
| 2 | 4,983 | 3,106 | The answer to the question |
| 3 | 5,101 | 4,981 | Reads the skill |
| 4 | 5,599 | 5,097 | Five searches |
| 5 | 9,367 | 5,597 | One more search |
| 6 | 10,002 | 9,365 | The brief |

The conversation cost $0.0025, of which the brief was $0.0017. The model read the skill for the brief, and did not read it for the question.

The brief has nine points, and each cites only paragraphs that the searches found. The code checks that, but not whether the paragraphs say what the brief says. Claude compared the nine points with their paragraphs. Eight agree with them. One is partly wrong: it calls the logistic regression both the best and the worst model for Danish, while in the paper the worst one is another model.

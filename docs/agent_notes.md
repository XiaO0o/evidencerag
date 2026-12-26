# Agent notes

The agent built with LangChain (`src/evidencerag/agent/`): what its requests hold, how they were made cheaper, and what was left out. How to run it is in [usage.md](usage.md#agent).

The agent has not been evaluated. The numbers here are from single runs on a paper of the train split, measured by hand and not recorded as experiments. They cannot be compared with those in the README.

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

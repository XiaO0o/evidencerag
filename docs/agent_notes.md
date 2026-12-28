# Agent notes

The agent built with LangChain (`src/evidencerag/agent/`): what its requests hold, how they were made cheaper, and what was left out. After that, a second version on Deep Agents, the agent on a server, what its traces show, how its answers score, and how LangSmith watches its new traces. How to run them is in [usage.md](usage.md#agent).

The agent was compared with the fixed flow on 100 questions, both with Claude Haiku 5.5. Its answers are not clearly better or worse, and it cites the paragraphs that the annotators marked a little more often ([result](#result-on-the-100-questions)). This comparison is recorded as an experiment. The other numbers here are from single runs, measured by hand and not recorded. All of them are from papers of the train split, and cannot be compared with the final figures in the README.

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

## On a server (2026-12-26)

The agent for questions also runs on LangChain's [Agent Server](https://docs.langchain.com/langsmith/agent-server). The server's files are in `deploy/agent_server/`. The server has one graph, the agent, and three kinds of things around it:

| | What it is | Here |
| --- | --- | --- |
| Assistant | The graph with settings of its own | One for each paper |
| Thread | A conversation, which the server keeps | It is still there after a restart |
| Run | The graph, run once in a thread | One question |

### What the graph does itself

When a script asks the agent, the code around the graph does part of the work. On a server there is no such code. What a client sends goes into the graph, and what the graph returns goes to the client. So two hooks in `src/evidencerag/agent/serve.py` do this work in the graph, one before each question and one after it:

- **They check the question first.** It has to be one the script would take, about a paper the server has. A question that is refused costs nothing.
- **They add the paper's abstract** to the first question of a conversation, as the script does.
- **They keep a conversation to one paper.** A thread does not belong to an assistant. Without this check, the assistant of another paper could go on with the conversation, and Claude would get paragraphs of both papers.
- **They keep only questions that were answered.** A question that failed halfway can leave a search without a result, and Claude refuses a conversation with one. What a client sends beside its question is dropped too, unless it takes the place of an earlier message ([below](#who-may-do-what)).
- **They check the citations** of the answer. The client gets only the checked answer, not the model's reply.

### An error that showed only on the server

The first question to the server with the real model failed with an `IndexError`. Claude had asked for several searches in one reply. They run side by side in threads, and they shared one stemmer, which reduces words to their stems. A stemmer keeps the word it is working on in itself, so the searches could mix up each other's words.

`ask_agent.py` had the same mistake, but it had not shown there. To see how often it happens, several searches in 1908.04531 were started at once, 100 times for each row, and each time as if the program had just started:

| Searches at once | Failed | Did not fail, but kept a wrong stem |
| --- | --- | --- |
| 2 | 7 | 79 |
| 3 | 11 | 80 |

The wrong stems are worse than the failures, because nothing shows them. There was never more than one among 1,173 different words, and no ranking changed.

Now each word gets a stemmer of its own. In 200 more tries nothing went wrong. The figures in the README and in [findings.md](findings.md) were not affected: the experiments search one question after the other, and the BM25 experiment, run again, gave its recorded results. The 25 searches in the stored conversations of `ask_agent.py` were also run again, one by one, and found the same paragraphs.

### A conversation on the server

Two questions about 1908.04531 to Claude Haiku 5.5, in one conversation. The server was stopped and started again between them:

| Question | Searches | Paragraphs cited | Cost |
| --- | --- | --- | --- |
| How large was the dataset of Danish comments? | 2, in one reply | 3 | $0.0007 |
| And which sites are they from? | 0 | 3 | $0.0002 |

The second question does not say who "they" are. The agent took that from the first question, and answered from the paragraphs it had found for it. Claude compared both answers with the paragraphs they cite, and they agree. A question to the assistant of another paper, in the same conversation, was refused and cost nothing.

### In the cloud

On 2026-12-27 the server was also put in [LangSmith's cloud](https://docs.langchain.com/langsmith/deploy-to-cloud), for that day only. It was deployed twice with the same files, as if the second time were a newer version. The same two questions were asked in one conversation, the first before the second deployment and the other after it:

| Version | Question | Searches | Paragraphs cited | Cost |
| --- | --- | --- | --- | --- |
| First | How large was the dataset of Danish comments? | 2, in one reply | 1 | $0.0006 |
| Second | And which sites are they from? | 0 | 2 | $0.0001 |

The second version went on with the conversation that the first one had begun, because conversations are kept in a database beside the server. Claude compared these answers with their paragraphs too, and they agree.

What was different there, all of it measured by hand:

- **Nothing is there already.** The cloud gets six files from this computer and installs the package from one commit on GitHub. A test checks that no key and no old conversation is among the files.
- **It asks for a key.** On this computer, the server let everyone in at that time. In the cloud, a request without a LangSmith key was refused, and so was one with a wrong key.
- **It starts slowly.** The first deployment took 1 minute 45 seconds and the second 1 minute 15 seconds. The start of the server alone took 28 and 22 seconds, and its log warns that loading the agent is slow. There is little to gain in this project's own code: on this computer, reading the 45 papers and building the agent take 0.03 seconds, and importing LangChain's packages takes 0.6.
- **Nothing was traced.** With tracing off, LangSmith had no trace of the two questions. The server's log had times and IDs, but no question, no answer and no key.

### Who may do what

At first, everyone who got in could read all conversations and set their cost back to zero. Now `deploy/agent_server/auth.py` decides about every request, in two steps:

- **Who is asking?** Every user has a token, which goes along with each request. A request without one is refused (401).
- **May they do this?** The server marks a new conversation with its owner and shows it to nobody else. For another user, it is as if it did not exist (404). What has no rule of its own is refused (403), for example to change or delete what is stored.

That was not enough. A client can send other things along with a question, and some of them got around the budget or the checks. These were tried on the server, with a stand-in for Claude:

| Sent along with a question | What happened |
| --- | --- |
| A command that changes the stored cost | The cost began again from zero |
| An earlier point of the conversation, to go on from there | The cost went back to what it was then |
| A stop right after the model's reply, or a limit of four steps | The reply was stored, but not its cost |
| A search result with the ID of an earlier one | It took the place of the real one, and went to Claude |

So a run now has to look like those of `ask_server.py`: one question, and nothing else. The rule lists what is allowed, not what is forbidden. What it does not know is refused too.

The tests start the server and try such requests as two users, alice and bob. To see whether the tests would notice a mistake, the rules were weakened in 19 ways, one at a time. Each time a test failed.

The third version in the cloud has these rules. Checked there by hand, on 2026-12-27:

| Who | What they did | What came back |
| --- | --- | --- |
| Nobody, or only a LangSmith key | Asked for the list of conversations | 401 |
| alice | Asked how large the dataset of Danish comments was | An answer, for $0.0006 |
| bob | Asked for his list of conversations | An empty list |
| bob | Tried to read alice's conversation, and to ask in it | 404 |
| alice | Asked in it which sites the comments are from | An answer, for $0.0002 |
| alice | Tried to set the cost to zero, and what is in the table above | 403 |

Claude compared both answers with the paragraphs they cite. The first cites two: one has all its numbers, and the other is about a part of the dataset and does not support the answer. The second answer agrees with its three.

### What is still open

- The budget is for one conversation, and a user can begin as many as they want. All users together are held back only by a spend limit on the Claude key, which is set in the Claude Console.
- When a client hangs up in the middle of a question and asks the server to stop there, the request that Claude was working on is missing from the cost. The rules do not see that a client has asked for this.
- The tokens do not run out. The server reads them only when it starts, so taking one away needs a new start, or a new deployment in the cloud.
- `ask_server.py` finds the tokens of all users in one `.env`. That is enough to try the server with two users on one computer. Real users would each have only their own token, or sign in with a service made for that.

## Traces (2026-12-27)

With `--trace`, a question is recorded in LangSmith ([how to](usage.md#a-trace-in-langsmith)). LangChain can do this by itself, with one setting. But then a record begins with the paper's abstract and not with the question, and a question that waits for a yes leaves two records. So the code around the agent begins the trace. The question goes in. The checked answer, the paragraphs it cites, the outcome and the cost come out. The requests to Claude and the searches are inside.

### 53 questions

To have more than a few traces, the agent was asked the 53 QASPER questions about 14 papers, each in a conversation of its own. It answered 47 and declined 6. Half of the questions took less than 2.9 seconds, and the slowest took 9.4. Together they cost $0.036:

| Requests to Claude | Questions | Median cost |
| --- | --- | --- |
| 2 | 29 | $0.00049 |
| 3 | 16 | $0.00075 |
| 4 | 4 | $0.00082 |
| 5 | 2 | $0.00114 |
| 6 | 2 | $0.00118 |

More requests mean more searches, and what the searches find is the largest part of the bill. About half of the money went into sending those paragraphs to Claude for the first time. Claude's replies were 29 percent.

All 53 traces have the status "success". This says only that nothing failed. In 10 cases the agent and QASPER's annotators do not agree on whether the paper has an answer: the agent answered 7 questions for which they had found none, and declined 3 for which they had found one. How close the answers come to the annotators' is [below](#scores-2026-12-27).

### The same cost, counted twice

LangSmith works out the cost of each request itself, from the tokens and its own list of prices. For all 53 conversations it came to the same cost as the code here.

Its list of conversations is about a minute behind. A trace could be read within seconds, but its conversation was listed only 56 to 62 seconds after its end. The first version of the script waited 35 seconds, so it reported the last conversations as missing.

### What Insights made of them

[Insights](https://docs.langchain.com/langsmith/insights) lets a model read traces, write a summary of each and sort them into groups. It was asked what kind of thing each question asks for, and whether the agent declined it. The groups and their names are the model's. The costs are from this project's own record:

| Group | Questions | Declined, by our record | Median cost |
| --- | --- | --- | --- |
| Model Design | 21 | 1 | $0.0006 |
| Quantitative Results | 12 | 0 | $0.0005 |
| Qualitative Paper Insights | 11 | 0 | $0.0008 |
| Comparative Claims Declined | 5 | 4 | $0.0008 |
| Evaluation Process | 3 | 1 | $0.0005 |
| Unexplained Design Choices | 1 | 0 | $0.0008 |

**One mistake in our record.** Insights and our record agree on 52 of the 53 questions whether the agent declined. The one left is "Why is being feature-engineering free an advantage?" The agent's answer begins by saying that the paper does not state why. But it handed this in as an answer, so our record counts it as answered. Another answer begins by saying that no best score is reported. QASPER's annotators found no answer to either question. So at least 2 of the 47 answers are not really answers.

**Three mistakes in its summary.** Insights also wrote a short text about what it found. Its groups do not bear out what the text says:

| The text says | In its groups |
| --- | --- |
| All 5 questions about an improvement over a baseline were declined | The group has 5 questions, but only 2 of them ask for a comparison |
| 44 of the 53 questions got a dataset size, a model's name or a score | The three subgroups for these have 24 questions |
| About 30 percent of the questions about architecture were declined | 1 of the 12 in that subgroup |

So the groups are useful for finding questions to read, and the text about them needs checking. Insights ran once, took a minute, and did not go on to new conversations. All 53 traces are still kept for 14 days only.

## Scores (2026-12-27)

The 53 answers were compared with those of QASPER's annotators, by the same code that scores the answers of the fixed flow ([how to](usage.md#scores-in-langsmith)). Answer-F1 compares the words of two answers, and Evidence-F1 the paragraphs they rest on:

| The annotators' answer | Questions | Answer-F1 | Evidence-F1 | Words |
| --- | --- | --- | --- | --- |
| All questions | 53 | 31.3% | 46.5% | 29.0 |
| Copied from the paper | 32 | 36.0% | 52.6% | 30.9 |
| In their own words | 7 | 23.3% | 47.6% | 23.4 |
| Yes or no | 3 | 0.0% | 33.3% | 28.3 |
| The paper does not say | 10 | 30.0% | 30.0% | 25.3 |

"Words" is the mean length of the agent's answers, and a declined question counts as 0. One question had two annotators with answers of different kinds. It is only in the first row.

The numbers are there to find out what to improve. They cannot be compared with the final figures in the README. The 14 papers were first picked for the demo, and the fixed flow had answered at least one question about each of them well. The comparison will be on the 100 questions about the other papers. Five of those were asked once before, to measure the cache.

### The answers are too long

An answer of the agent has 35 words (median). One of the annotators has 7, and one of the fixed flow with Claude Opus has 12, on the same questions. The agent and the fixed flow have the same two rules: answer with a short phrase, and only with "Yes" or "No" where that is enough. The agent does not keep to them.

This costs points, because every word that the annotators did not use lowers Answer-F1. In the 40 answers to questions that the paper does answer, 29 percent of the words are also the annotators'. The other way round it is 58 percent. So the agent often finds the right thing, and then says too much.

Cutting the answers in code would not help much. With only the first sentence of each, Answer-F1 is 32.7 percent. With the best run of words from each, it would be 49.7 percent. Which words those are is only known from the annotators' answers, so the model has to choose better words itself.

### It answers where it should decline

The agent declined 3 of the 10 questions whose answer is not in the paper, and 3 of the 43 others. Four of the seven answers it gave to those 10 begin by saying that the paper does not report or state it. Code that compares words does not notice this. It takes a person or a model that reads the answer.

On the three yes-or-no questions it was wrong each time: it gave the opposite answer twice, and declined once.

### A space can cost a paragraph

The agent cites paragraphs by their IDs, and QASPER gives its evidence as text. Of the 207 paragraphs that the annotators marked, 8 have one space more or less at the beginning or the end than the paper has. QASPER's own script compares the texts exactly, so it counts these as missed even if an answer cites them. The dataset keeps the text of these 8 in place of the ID, and then they are missed here too. With that, the scores are the same as from the texts, for these 53 answers and for 153 stored ones of the fixed flow.

### What an experiment takes along

LangSmith's library adds the last Git commit to an experiment, with the name and the email address of its author, and has no setting against that. The code takes both out before it uploads.

A trace is kept for 14 days or for longer, and longer costs more. An experiment's traces are always kept longer. Setting 14 days did not work, in two trials with one made-up question. LangSmith's docs say that they are kept for 180 days. For the two trials its API said 400.

An experiment can also be run without uploading it. LangSmith's library then sends nothing itself. But if LangChain runs inside it, as the agent does, LangChain still sends every step to LangSmith, with the text of the paper. This was seen with langsmith 0.18.3 and langchain-core 1.9.7, against a stand-in for LangSmith on this computer. So in such an experiment the agent's tracing is turned off.

## Shorter answers (2026-12-27)

The agent is told to answer with a short phrase, and does not do it. This is worked on with the 53 practice questions only. The plan was written before the first round:

1. There are at most three rounds. Each makes one change and asks the 53 questions again, for about $0.04.
   - Round 1: the description of the field `answer` in the format of the reply. It says "A brief answer", which is less than the rule in the instructions says. The fixed flow's format has no descriptions. The new one repeats the rule.
   - Round 2: the description of `insufficient_evidence`. An answer that only says that the paper does not state something is to become a refusal.
   - Round 3, if the answers are still long: the rules are given once more after the search results. By then the instructions are far away. In the fixed flow, the question comes last.
2. A change stays if the mean of Answer-F1 and Evidence-F1 rises. If not, it is taken back before the next round.
3. The rules for answering stay those of the fixed flow. They are only repeated in other places, so that the two flows can still be compared.

Expected of round 1: the mean length falls from 29 words to between 10 and 20. Answer-F1 rises by 3 to 12 points. Evidence-F1 changes by less than 5 points, because nothing about citing is changed.

With 53 questions, a change of several points can be chance. The 100 other questions will show whether the agent does better than the fixed flow.

### Round 1, and no more

The new description of `answer` asks for only "Yes" or "No" if the question can be answered with that, for a short phrase rather than a sentence otherwise, and for an empty string if the evidence is insufficient. The 53 questions were asked again, for $0.038:

| | Before | After | Difference | 95% interval |
| --- | --- | --- | --- | --- |
| Answer-F1 | 31.3% | 48.3% | +17.0 | +9.1 to +24.8 |
| Evidence-F1 | 46.5% | 56.1% | +9.5 | +0.1 to +18.4 |
| Words | 29.0 | 15.5 | -13.5 | -17.2 to -9.7 |
| Declined, of the 10 questions that the paper does not answer | 3 | 5 | | |
| Declined, of the 43 others | 3 | 2 | | |

The differences are taken before rounding. The intervals come from drawing the 14 papers again and again, as for the fixed flow.

The change stays, by the rule above. The answers are as short as expected. Both scores rose by more than expected: Answer-F1 by 17 points and not by 3 to 12, Evidence-F1 by 9.5 and not by less than 5. The answers to 27 questions got a better Answer-F1, and those to 9 a worse one.

The rise of Evidence-F1 is less certain. Its interval almost reaches zero. Nothing about citing was changed, and still the agent often cited other paragraphs than before: of the 45 questions that it answered both times, it cited exactly the same ones for 15, and at least one of them for all 45. How far two runs of the same version are apart is below.

Rounds 2 and 3 were left out, because what they were for is gone:

- Round 2 was for answers that only say that the paper does not state something. Four of the answers to the 10 questions that the paper does not answer began like this. Now none does. The agent still answers 5 of the 10, but with something it found in the paper. To make it decline there would take a new rule, and not an old one in another place.
- Round 3 was for answers that are still long. They now have 14 words (median). Those of the fixed flow with Claude Opus have 12.

### The same version, twice

The 53 questions were asked once more, with nothing changed, for another $0.038. This run was also uploaded, for $0.13, so that each step of the agent can be read in LangSmith.

| | Old version | New version | New version, second time |
| --- | --- | --- | --- |
| Answer-F1 | 31.3% | 48.3% | 41.0% |
| Evidence-F1 | 46.5% | 56.1% | 52.4% |
| Words | 29.0 | 15.5 | 17.2 |
| Declined, of the 10 questions that the paper does not answer | 3 | 5 | 5 |
| Declined, of the 43 others | 3 | 2 | 3 |

The two runs of the new version are 7.3 points apart in Answer-F1, and 3.7 in Evidence-F1. The Answer-F1 of 29 questions changed. Two of the three yes-or-no questions were right the first time and not the second: one got the opposite answer, and one was declined. These two alone are 3.8 of the 7.3 points.

So part of the 17 points of round 1 was luck. The second run is better than the old version by 9.7 points in Answer-F1 (95% interval +4.3 to +15.4), and by 5.9 in Evidence-F1 (-1.3 to +13.4). The change stays, because both runs pass the rule. How much it brings is less certain than one run made it look, and the old version was asked only once, too.

The fixed flow varies less. Claude Opus answered the 291 questions of a sample twice, and the two runs were 0.2 points apart in both scores ([results](results.md#paired-comparisons-of-answers)). Whether this comes from the model or from the flow is not known.

For the 100 questions, a 95% interval of about 7 points to each side is to be expected if every question is asked once. If the agent were asked three times, it would be about 6. Most of the spread comes from the questions, and not from the runs. So each question is asked once, as planned.

## The agent against the fixed flow (planned 2026-12-27)

The 100 questions about the 31 other open papers were kept for this. The agent is asked each of them once, with the prompt as it is after round 1. The fixed flow gets the same questions with the same model, Claude Haiku 5.5:

| | Search | How often |
| --- | --- | --- |
| Agent | BM25, five paragraphs each time | As often as the model wants, in its own words |
| Fixed flow | The reranker, ten paragraphs | Once, with the question |
| Fixed flow with the agent's search | BM25, ten paragraphs | Once, with the question |

The agent differs from the fixed flow in two ways: its search is weaker, and it can search again. The third row has the agent's search, and is like the fixed flow in everything else. So it shows which of the two makes a difference. The stored answers of Claude Opus to the same questions are put next to these, for free.

The flows are compared question by question. Each question gives the difference of two scores, and the mean of these differences gets a 95% interval by drawing whole papers. If the interval lies above zero, the agent is better, and if it lies below, it is worse. If zero is in it, the result is not clear.

This was counted before any of the 100 questions was asked:

- For 81 of them, an annotator marked at least one paragraph. The reranker's ten paragraphs hold a marked one for 68 of the 81, and those of BM25 for 60.
- In the second run on the 53 practice questions, the agent's searches found a marked paragraph for 37 of 42. The reranker's ten paragraphs hold one for 37 too, and those of BM25 for 36. The agent searched 3.1 times a question, sometimes twice in one request, made 2.9 requests, and found 10 different paragraphs (counted by hand in the traces).

On the practice questions, the three hardly differ in what they find. On the 100, the reranker finds more than BM25, and the comparison will show whether the agent makes up for that by searching again. It is expected to be about as good as the fixed flow with the same model: Answer-F1 between 37% and 49%, Evidence-F1 between 38% and 51%, and no clear difference in either setting. The full predictions are in the `config.json` of the three experiments: [the agent](../experiments/2026-12-27_agent-haiku-open-papers/config.json), [the fixed flow](../experiments/2026-12-27_answers-haiku-v1-k10-open-papers/config.json), and [the fixed flow with the agent's search](../experiments/2026-12-27_answers-haiku-v1-k10-bm25-open-papers/config.json).

Two things are not perfect. Five of the 100 questions were asked once before, to measure the cache. And the search and the prompt of the fixed flow were chosen on train, which holds these questions too, while the agent was improved with others. That may favour the fixed flow a little.

Whatever comes out, the app and the README keep the fixed flow.

### Result on the 100 questions

The predictions were committed first, in `5b8632b`. Then every question was asked once, on 2026-12-27. The agent's 100 answers cost $0.064. The fixed flow needed 176 new answers, for $0.032 in two batches. Nothing went to LangSmith. The record is in [`results.json`](../experiments/2026-12-27_agent-haiku-open-papers/results.json) of the agent's experiment. QASPER's official evaluator gives the same scores (for the agent, checked by hand).

| | Answer-F1 | Evidence-F1 | Marked paragraph found | Declined | Cost of a question |
| --- | --- | --- | --- | --- | --- |
| Agent, Haiku | 45.5% | 49.9% | 73 of 81 | 13 | $0.00064 |
| Fixed flow, Haiku | 43.9% | 41.6% | 68 of 81 | 19 | $0.00036 |
| Fixed flow with the agent's search, Haiku | 43.8% | 44.5% | 60 of 81 | 25 | $0.00038 |
| Fixed flow, Opus | 53.0% | 51.1% | 68 of 81 | 12 | $0.01505 |

The costs are without the discount for batches. The mean differences in points, with their 95% intervals:

| The agent against | Answer-F1 | Evidence-F1 |
| --- | --- | --- |
| Fixed flow, Haiku | +1.6 (-3.8 to +7.0), not clear | +8.3 (+0.8 to +16.1), better |
| Fixed flow with the agent's search, Haiku | +1.7 (-6.6 to +9.4), not clear | +5.4 (-3.2 to +13.5), not clear |
| Fixed flow, Opus | -7.5 (-12.1 to -3.0), worse | -1.2 (-7.8 to +5.7), not clear |

So with the same model, the agent cites better than the fixed flow, and its answers are not clearly better or worse. Against Opus, its answers are worse.

The 8.3 points are only just clear. There are six intervals here, and one of them can lie beside zero by chance. Without the five questions that had been asked before, this one goes from -1.0 to +15.7.

The numbers in this list were counted by hand from the recorded answers, after the result was known:

- **Searching again makes up for the weaker search.** BM25 with the question alone found a marked paragraph for 60 of the 81 questions. The agent has the same BM25, and found one for 73. It found one for 16 questions where BM25 alone had none, and missed 3 that BM25 alone had. That is 16 points more, with an interval from +6 to +27. It did not see more text for that: 9.6 paragraphs a question on average, against ten. Against the reranker it is 11 questions more and 6 fewer, which is not clear.
- **It cites better from what it has.** For 62 questions, both the agent and the fixed flow with the reranker had a marked paragraph. There the agent has 60.2% Evidence-F1 and the fixed flow 48.2%. Most of the 8.3 points come from these questions. The agent cites 2.0 paragraphs for an answer, the fixed flow 1.5.
- **Its answers are longer.** Half of them have 17 words or more. In the fixed flow with the reranker it is 10. Answer-F1 compares words, so longer answers can lose points. Where both gave an answer, the agent has 47.3% and the fixed flow 49.4%.
- **It answered four questions without searching.** Its instructions say to search first, even if the abstract seems to answer the question. Three of the four answers cite nothing, and one is empty. In the three runs on the practice questions, every answer cited something. The code could force the first search.

Most of the predictions were right: both scores of the agent, its differences in Answer-F1 to both fixed flows with Haiku, that its answers are worse than those of Opus, the 13 declined questions, the 2.75 requests a question, and the cost. These were wrong:

- The agent's Evidence-F1 was expected between 10 points lower and 2 higher than that of the fixed flow. It is 8.3 higher, and the interval does not include zero, which was expected of all four.
- The agent was expected to find a marked paragraph for 60 to 70 questions. It found one for 73.
- The fixed flow was expected to lose 1 to 9 points of Evidence-F1 with BM25 in place of the reranker. It has 2.9 more, which is not clear (-5.7 to +11.8).
- In the fixed flow, Haiku was expected to be at most 9 points below Opus in Evidence-F1. It is 9.5 below.

The plan names two differences between the agent and the fixed flow. There is a third one. The rules for answering are the same, word for word, but the agent's format of the reply also describes each field, and asks for a short phrase there once more.

What follows from this:

- The app and the README keep the fixed flow, as decided before.
- The agent needs no embedding model and no reranker. Where these are too heavy, it is an alternative with the same model, for 1.75 times the price.
- Whether an agent with Opus is better than the fixed flow of the README is not known. It would take new questions. These 100 are used now, so a change to the agent cannot be tested on them again.

## A model as judge (planned 2026-12-27)

Answer-F1 counts shared words. In the comparison above, the agent's longer answers may have lost points for their length, even where they are right. So a model is asked whether an answer says the same as an annotator's.

- **Code goes first.** To decline was right if an annotator found no answer either. To answer was wrong if no annotator found one. And an answer with the very words of an annotator is right. In the second run on the practice questions, this settles 16 of the 53 answers, for free.
- **Claude Haiku 5.5 judges the others.** It is given the question, the annotators' answers and the answer to check, and not the paper. It writes one sentence with its reason first, and then whether the answer is correct. There are only these two values, because they can be compared with those of a person.
- **What it costs.** About $0.0002 for a judgment. This is a guess: only the tokens that go in were counted.

A judge makes mistakes too, so it is checked before it is used:

1. The author labels 20 of the other 37 answers in LangSmith ([how to](usage.md#a-model-as-judge)), by the rule that the judge is given, and before the judge is asked. The 37 are sorted by Answer-F1 and cut in half. Ten are drawn from each half with seed 0, so that right and wrong answers are both among them.
2. The judge is good enough if it agrees with at least 17 of the 20 labels. If not, the answers on which they differ are read, and its instructions are changed, twice at most. A changed judge is checked with ten new labels.
3. Then it judges the 100 answers of each of the four flows in the comparison.

Expected: the judge agrees with 16 to 19 of the 20 labels. Where it does not, it is more often too kind than too strict.

Two things are not perfect. The judge is the same model as the agent, and may like answers in its own way of writing. And the labels are from one person, who does not read the papers for them.

### Is the judge good enough?

Yes, by the rule above. It agrees with 19 of the 20 labels. The plan was committed first, in `39f0fba`. The author labelled the answers on 2026-12-27, and only then the judge was asked. The record is in [`first.json`](../experiments/2026-12-27_judge/first.json), next to the [labels](../experiments/2026-12-27_judge/labels.json).

| | Judge: correct | Judge: not correct |
| --- | --- | --- |
| Author: correct | 15 | 0 |
| Author: not correct | 1 | 4 |

Both expectations were right, and the judge's instructions stay as they are.

- **Its one mistake.** The question is how words are merged into one vertex of a graph. The paper has a rule for a group with more than one word stem. The answer gives this rule for words that share a stem. The rest is the same, and the judge's reason does not mention the difference. So it can miss a wrong detail in a long answer.
- **Formulas that are missing.** QASPER's text has marks such as `INLINEFORM0` in place of formulas, and so have the annotators' answers. One of the 20 had three marks and little else, and was labelled as not correct. The paper has precision, recall and F1 there, as the answer says. So the label was changed, before the judge was asked. The judge gets only the marks. It said "correct" too, because they were "most likely" these three. That was a guess. Three of the 100 questions of the comparison have such a gap.
- **Twenty labels are few.** With 19 of 20, the real share can be anything from 76% to 99% (95% interval). A judge that always says "correct" would agree with 15 of the 20. And only five labels are "not correct", of which the judge found four.
- **What it cost.** The 37 judgments cost $0.0050, or $0.00013 each.

The judge calls 36 of the 53 practice answers correct, which is 68%. Their Answer-F1 is 41.0%. Of the 37 answers that it judged, 26 have an Answer-F1 below 50%, and 17 of these are correct. So a low Answer-F1 often means other words, and not a wrong answer. These numbers were counted by hand from the kept judgments.

### The 100 questions, judged (planned 2026-12-27)

The judge now reads the answers of the four flows to the 100 questions [above](#result-on-the-100-questions). The agent is again compared with each of the others, but by how many answers are correct.

- **How it is counted.** An answer is correct or not. So only the questions count on which two flows differ: those that the agent got right and the other one wrong, less those where it is the other way round. LangSmith calls them improvements and regressions. The interval is made as before, by drawing whole papers.
- **What it costs.** Code settles 38 of the agent's answers, and 46, 44 and 39 of the others. This leaves 213 different answers for the judge, for about $0.03.
- **What it can show.** Yes or no says less than a score between 0 and 100%. With 100 questions, each interval will reach about 10 points to both sides, and only a larger difference would be clear.

This was expected before the judge was asked. It was known by then what code decides, and that the judge had called 28 of the 37 practice answers correct.

| | Correct | The agent against it, in points |
| --- | --- | --- |
| Agent, Haiku | 64% to 75% | |
| Fixed flow, Haiku | 60% to 71% | -3 to +9 |
| Fixed flow with the agent's search, Haiku | 57% to 69% | 0 to +12 |
| Fixed flow, Opus | 71% to 83% | -14 to -1 |

All three intervals are expected to include zero. Against Opus, this would be less than Answer-F1 has shown.

One more thing is not perfect here. The author's 20 labels are all for answers of the agent. How well the judge does with the answers of the other flows was not checked.

### What the judge says of the four flows

The predictions were committed first, in `1e6da7c`. The judge was asked after that, on 2026-12-27. The 213 judgments cost $0.029. Nothing went to LangSmith. The record is in [`judged.json`](../experiments/2026-12-27_agent-haiku-open-papers/judged.json), in the folder of the comparison.

| | Correct | Answer-F1 | The agent against it, in points correct |
| --- | --- | --- | --- |
| Agent, Haiku | 66% | 45.5% | |
| Fixed flow, Haiku | 56% | 43.9% | +10.0 (+1.0 to +17.3), better |
| Fixed flow with the agent's search, Haiku | 57% | 43.8% | +9.0 (-1.1 to +19.3), not clear |
| Fixed flow, Opus | 73% | 53.0% | -7.0 (-14.7 to 0.0), not clear |

By Answer-F1, the agent was 1.6 points ahead of the fixed flow with the same model. By the judge, it is 10 points ahead. So Answer-F1 hid a part of what the agent gets right. But this is not a firm result:

- **It is only just clear.** On 15 questions only the agent is right, and on 5 only the fixed flow. If any one of the 15 had gone the other way, zero would be in the interval. Against Opus it is just not clear: the interval ends at zero.
- **The rule favours long answers.** An answer may say more than the annotator's. Half of the agent's answers have 17 words or more, and half of the fixed flow's have 10 or more.
- **Answers count more than refusals.** On 5 of the 15 questions, the fixed flow had declined to answer. The agent declines less often.

After the result was known, Claude Opus read all judgments (an AI assistant, not reviewed by the author). It found 11 clear mistakes in the judgments of the 233 answers that needed one:

- Nine are too strict. Most of these answers only say more than the annotator's, which the rule allows. Two are too kind: the answers name two models of a list of eight.
- The judge does not always decide the same. "Open-ended task" was correct in one flow, and "open-ended task" was not correct in another.
- The mistakes are in all four flows: three for the agent, two for the fixed flow with Haiku, two for the one with the agent's search, and four for Opus. With all of them put right, the agent has 69 correct answers and the fixed flow 58. Its lead is then 11 points (+2.5 to +18.4), so the mistakes do not explain it.
- For five more answers of the fixed flow, the rule leaves it open. If all five were correct too, the lead would be 6 points and not clear.

Of the 233 answers, 46 have an Answer-F1 below 10%, and only 3 of these are correct. Between 10% and 30% it is 44 of 68, and from 50% on 62 of 69. So an Answer-F1 near zero does mean a wrong answer, but above that, a low one says little.

Most of the predictions were right: the shares of the agent, of the flow with its search and of Opus, and the differences to these two. These were wrong:

- The fixed flow with Haiku was expected to be right on 60% to 71% of the questions. It is 56%. The agent was expected to be at most 9 points ahead of it, and is 10 points ahead.
- All three intervals were expected to include zero. One does not.

The numbers behind this table, other than those in the record, were counted by hand from the kept judgments.

What follows from this:

- The app and the README keep the fixed flow, as decided before.
- With the same model, the agent is probably right more often than the fixed flow. To be sure, it takes new questions, and labels for the answers of all flows.
- A next version of the judge should be told how much of a list may be missing, and be shown an answer that is correct although it says more. It would be a new judge, and need new labels.

## New traces, watched by LangSmith (2026-12-28)

The scores above need the annotators' answers. For a new question there are none, and nobody opens every trace. Now LangSmith runs a short function on each new trace, and sends a message when the results get worse ([how to](usage.md#a-message-when-answers-are-bad)).

### What can be seen without the right answer

Whether the person got an answer that can be used. The code around the agent knows this already, and writes it into the trace as one word. The function turns the word into a number, because an alert in LangSmith needs one. This takes no model and costs nothing.

| What came of the question | Score |
| --- | --- |
| An answer that cites at least one paragraph | 1 |
| Declined: the agent says that the paper does not have the answer | 1 |
| An answer that cites nothing, so it cannot be checked | 0 |
| No answer: it was empty, or cited a paragraph that the agent had not found, or a limit was reached | 0 |
| An error | 0 |
| The person was asked, and did not want to send the question | none |

A 1 does not mean that the answer is right. The [53 traces](#53-questions) from the day before were scored too, and all of them got a 1. But on 10 of these questions, the agent and the annotators do not agree on whether the paper has an answer. So the score cannot replace the evaluation above. It shows when the agent stops working as it should, for example after a change to its prompt.

### When a message is sent

When the mean score of the last hour is below 0.9. In the comparison, 96 of the 100 answers could be used, so a mean of 0.96 is normal. If ten questions or more are asked in an hour, one bad answer sends no message. If there are fewer, it does.

### A trial

The four bad answers of the comparison were those that the agent gave without a search. The same four questions were asked again, each once, with a trace. This time the agent searched for three of them, and cited paragraphs for each. The fourth it answered from the abstract again, and cited nothing. So the mean score was 0.75.

The scores were there 1 minute 40 seconds after the last answer, and the message was sent after 3 minutes. The four questions cost $0.0017. In a trial before that, with made-up traces, the mean stayed too low for at least seven minutes. Only one message came, although twelve minutes were watched. All of this was measured by hand.

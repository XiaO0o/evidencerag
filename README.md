# EvidenceRAG

[![CI](https://github.com/XiaO0o/evidencerag/actions/workflows/ci.yml/badge.svg)](https://github.com/XiaO0o/evidencerag/actions/workflows/ci.yml)
[![Python 3.14](https://img.shields.io/badge/python-3.14-4a6785)](#quick-start)
[![License: MIT](https://img.shields.io/badge/license-MIT-4a6785)](LICENSE)

Ask a question about a scientific paper and get an answer with the paragraphs it comes from.

EvidenceRAG searches the paper, lets Claude answer from what it found, and shows the paragraphs behind the answer,
so you can check it. When the paper has no answer, it can say so. How well this works is measured on
[QASPER](https://arxiv.org/abs/2105.03011), a set of 5,049 questions that people answered by reading the papers.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/pipeline-dark.svg">
    <img src="docs/figures/pipeline-light.svg" width="846" alt="The question “By how much do they outperform standard BERT?” goes through the pipeline. The paragraph with the answer, s12:p000, is fifth in the ranking of BM25, sixth in the one by embeddings and fifth after the fusion of both. The reranker puts it first. Claude reads the first ten paragraphs and answers “up to four percentage points in accuracy”, citing s12:p000. If none of the ten had the answer, it would say that there is not enough evidence.">
  </picture>
  <br>
  <em>One question on its way through the system. The paragraph with the answer starts in fifth and sixth place, and the reranker puts it first.</em>
</p>

[Demo](#demo) | [Quick start](#quick-start) | [How it works](#how-it-works) | [Results](#results) | [Agent](#agent) |
[Limitations](#limitations)

## Demo

https://github.com/user-attachments/assets/eb67b9da-a115-4133-a142-52e4d39cd2c8

The first question gets an answer and the paragraph it comes from. The second asks for something the paper doesn't
say, so the system declines. Both examples were hand-picked; the results on the whole test set are [below](#results).
More about the video is in [docs/demo.md](docs/demo.md).

## Features

- Answers with citations. The web page shows the text of every paragraph it cites.
- Can say that the evidence is not enough instead of guessing.
- Searches on your own computer with BM25, embeddings, rank fusion and a reranker. Only the answer comes from the
  Claude API.
- Has a web page and a FastAPI server, with the papers, their vectors and a log of all questions in PostgreSQL with
  pgvector.
- Includes a LangChain agent that searches again when the first search was not enough.
- Keeps the settings and results of every experiment in the repository. You can repeat the search experiments without
  a key and compare them with the records.

## Quick start

You need Python 3.14.

```bash
git clone https://github.com/XiaO0o/evidencerag.git
cd evidencerag
python3.14 -m venv .venv
source .venv/bin/activate
pip install -e ".[agent]"
```

**1. Get the papers.** This downloads QASPER, checks it and splits its papers into paragraphs.

```bash
python scripts/download_qasper.py
python scripts/process_qasper.py
```

**2. Search a paper.** This needs no key. It prints the five paragraphs that fit the question best.

```bash
python scripts/search.py 1908.04531 "How large was the dataset of Danish comments?"
```

**3. Ask the agent.** Copy `.env.example` to `.env` and put your key for the Claude API there. The script asks you
before it sends a question. Two questions in one command are one conversation, so the second can refer to the first:

```bash
python scripts/ask_agent.py 1908.04531 "How large was the dataset of Danish comments?" \
    "And which sites are they from?"
```

It shows what the agent searched for, the answer, the paragraphs it cites and the cost. Here the lists of paragraphs
are shortened:

```text
How large was the dataset of Danish comments?
request: 1,854 tokens in, 0 of them from the cache, 129 out
  search_paper: Danish dataset size number of comments annotated offensive language
  search_paper: Reddit and Facebook comments dataset Danish statistics
  found: 1908.04531:s03:p016, 1908.04531:s04:p000, 1908.04531:s05:p002, ...
  found: 1908.04531:s04:p000, 1908.04531:s03:p014, 1908.04531:s03:p015, ...
request: 3,702 tokens in, 1,850 of them from the cache, 100 out

answered: 3600 user-generated comments (800 from Facebook/Ekstra Bladet, 1400 from
r/DANMAG and 1400 from r/Denmark on Reddit)
cites: 1908.04531:s03:p016
cost: $0.000596

And which sites are they from?
request: 3,822 tokens in, 3,700 of them from the cache, 118 out

answered: Reddit (subreddits r/DANMAG and r/Denmark) and Facebook (the public page of
the Danish media company Ekstra Bladet)
cites: 1908.04531:s03:p016, 1908.04531:s03:p014, 1908.04531:s03:p015
cost: $0.000111
```

### Web page

The page in the video also needs the vectors of all paragraphs. Building them takes about half an hour on a Mac with
Apple silicon. After that, Docker starts the database and the server with the key from `.env`. The first start builds
an image of about 6 GB.

```bash
pip install -e ".[dense]"
python scripts/build_embeddings.py experiments/2026-11-17_dense-qwen3
python scripts/build_embeddings.py experiments/2026-12-05_dev-dense-qwen3
docker compose -f compose.yaml -f compose.online.yaml up
```

Then open http://127.0.0.1:8000, or send questions to `POST /ask`. A new question costs about 1.5 cents, and the
server stops sending once it has spent 1 dollar. The [guide](docs/usage.md) has all options, and shows how to run the
server without Docker.

## How it works

1. Every paper is split into paragraphs with fixed IDs. `1909.08402:s12:p000` stands for the paper, the section and the
   paragraph, so a citation always leads to the same text.
2. Two searches rank the paragraphs. BM25 looks for the words of the question, and Qwen3-Embedding-0.6B for a similar
   meaning.
3. Reciprocal rank fusion merges the two rankings.
4. Qwen3-Reranker-0.6B reads the question together with each of the first 20 paragraphs and sorts them again.
5. Claude Opus 5.5 gets the first ten and the abstract. It answers and names its paragraphs, or says that the evidence
   is not enough. An answer that cites a paragraph it was not given is thrown away.

## Results

The methods were chosen on the training questions of QASPER and checked on its development questions. Then the
finished system answered the 1,451 test questions, once:

| Test set | Answer-F1 | Evidence-F1 | Declined |
| :-- | --: | --: | --: |
| **EvidenceRAG** | **60.6%** | **65.3%** | 11.8% |
| Answer with the first paragraph found | 12.3% | 36.8% | 0% |
| Decline every question | 16.7% | 29.2% | 100% |

Answer-F1 compares the words of an answer with those of the people who read the paper. Evidence-F1 compares the cited
paragraphs with the ones they marked. QASPER's own evaluation script gives the same scores.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/scores-dark.svg">
    <img src="docs/figures/scores-light.svg" width="846" alt="Three plots with 95% intervals. Left: share of development questions with evidence among the first five paragraphs. Random order 21.8%, BM25 55.9%, with stemming and headings 62.2%, embeddings 67.9%, fusion 73.1%, with the reranker 77.7%. Middle: Answer-F1 and Evidence-F1 on the test set, as in the table. Right: declined test questions. 3.9% when the evidence was among the ten paragraphs, 26.0% when it was not, 69.6% when the paper has no answer.">
  </picture>
  <br>
  <em>What each search step adds on the development set, the scores on the test set, and when the system declines there. The lines are 95% intervals.</em>
</p>

- For 82.4% of the test questions with evidence in the text, some of it is among the first five paragraphs.
- The system declined 3.9% of the questions for which it had the evidence, and 69.6% of those that have no answer in
  the paper. So it still answers about 3 in 10 of the questions without an answer.
- In a check by hand of 40 answers, 32 were right, 7 partly right and 1 wrong. 63 of their 64 citations support the
  answer at least in part.
- Answer-F1 counts shared words, so a right answer in other words gets a low score. 11 of the 32 right answers have an
  Answer-F1 below 50%.

<details>
<summary>Every search step, on the training and the development set</summary>

The share of questions with evidence among the first five paragraphs (Hit@5), and the share of all evidence that is
there (Recall@5):

| Method | Hit@5, train | Hit@5, dev | Recall@5, train | Recall@5, dev |
| :-- | --: | --: | --: | --: |
| Random order | 18.4% | 21.8% | 12.5% | 15.3% |
| BM25 | 48.9% | 55.9% | 39.7% | 46.6% |
| BM25 with stemming and headings, without the abstract | 58.5% | 62.2% | 48.4% | 53.6% |
| Embeddings | 62.2% | 67.9% | 52.5% | 58.5% |
| Fusion of the last two | 67.3% | 73.1% | 57.5% | 63.9% |
| **Fusion and reranker** | **74.8%** | **77.7%** | **64.9%** | **68.7%** |

2,098 training and 888 development questions have evidence in the text. Most development questions were answered by
two or three people and most training questions by one, so the two sets cannot be compared with each other.

</details>

The [findings](docs/findings.md) have all numbers with their intervals, a comparison of Opus, Sonnet and Haiku, and a
second prompt that was tried and not used. For each comparison, the expected result was committed before the run. To
check a recorded experiment, run it again. This one takes a few seconds and needs no key:

```bash
python scripts/evaluate_retrieval.py experiments/2026-11-17_bm25-combined --verify
```

## Agent

The pipeline above searches once. The agent, built with [LangChain](https://www.langchain.com/), decides itself what
to search for and how often. It uses Claude Haiku 5.5 and BM25, so it needs no GPU and no database.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/agent-dark.svg">
    <img src="docs/figures/agent-light.svg" width="846" alt="Left: the agent. A question goes to Claude Haiku, which sends queries to the BM25 search and gets five paragraphs each time, for up to five rounds. Its citations are checked before the answer is given. Right: the scores of the agent minus those of the pipeline, with 95% intervals. Against the pipeline with Haiku, Answer-F1 +1.6 and Evidence-F1 +8.3. Against the pipeline with Haiku and BM25 only, +1.7 and +5.4. Against the pipeline with Opus, −7.5 and −1.2.">
  </picture>
  <br>
  <em>The agent, and its scores minus those of the pipeline on the same 100 questions. A line that crosses zero shows no clear difference.</em>
</p>

| 100 questions | Answer-F1 | Evidence-F1 | Judged right | Cost of a question |
| :-- | --: | --: | --: | --: |
| Agent, Haiku | 45.5% | 49.9% | 66% | $0.0006 |
| Pipeline, Haiku | 43.9% | 41.6% | 56% | $0.0004 |
| Pipeline, Opus | 53.0% | 51.1% | 73% | $0.0150 |

These are training questions, so the scores cannot be compared with those of the test set. "Judged right" is the
verdict of a model that compares each answer with the ones in QASPER. It agreed with 19 of 20 labels made by hand.

- With the same model, the agent does better than the pipeline, although its search is simpler. It has 8.3 points more
  Evidence-F1 (95% interval 0.8 to 16.1), and 10 more of its 100 answers are judged right (1 to 17). Its Answer-F1 is
  not clearly higher.
- The pipeline with Opus still has the best Answer-F1, at about 24 times the cost of the agent.
- [LangSmith](https://www.langchain.com/langsmith) can record every step, score new answers and send a message when
  too many of them are unusable.
- The agent also runs as a server, on your computer or in the cloud, where users see only their own conversations.
- A second agent, on Deep Agents, writes a one-page brief of a paper in which every point cites its paragraphs.

The [guide](docs/usage.md#agent) shows how to run all of this, and the [notes](docs/agent_notes.md) say what was
learned.

## Project structure

| Folder | Content |
| :-- | :-- |
| [src/evidencerag](src/evidencerag) | The library: search, answers, scoring, database, API, `web/` with the page and `agent/` with the agents |
| [scripts](scripts) | The commands |
| [experiments](experiments) | Settings and results of every experiment |
| [tests](tests) | Tests, which need no key and run on every pull request |
| [agents](agents/paper_brief) | Instructions for the agent that writes a brief |
| [deploy](deploy/agent_server) | The agent as a server |
| [docs](docs) | [Guide](docs/usage.md), [findings](docs/findings.md), and notes on the [data](docs/data_notes.md), the [search](docs/retrieval_notes.md), the [answers](docs/answer_notes.md) and the [agent](docs/agent_notes.md). `docs/figures/draw.py` draws the figures of this page and needs matplotlib |

## Limitations

- It answers questions about one paper at a time, and only about the 1,169 QASPER papers that are not in the test set.
  You cannot upload a PDF.
- The check by hand is small: 40 answers, read by one person.
- The page is made for one user on their own computer. It has no login and answers one question at a time. A search
  takes about 1 s on the GPU of a Mac and 7 s in Docker.
- Everything was run on one Mac with Apple silicon. On other computers only the tests have run. In Docker, the page has
  been tried with stored answers, but not yet with new questions.
- The French version of the page was written by an AI and has not been checked by a French speaker.
- The agent was compared on 100 questions, each asked once, so small differences may be chance.

## License

The code is under the [MIT license](LICENSE). QASPER (Dasigi et al., 2021) is under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It is downloaded from its source and not part of this
repository.

The papers shown on this page and in the video are also under CC BY 4.0:

- [Enriching BERT with Knowledge Graph Embeddings for Document Classification](https://arxiv.org/abs/1909.08402), by
  Malte Ostendorff, Peter Bourgonje, Maria Berger, Julian Moreno-Schneider, Georg Rehm and Bela Gipp
- [Offensive Language and Hate Speech Detection for Danish](https://arxiv.org/abs/1908.04531), by Gudbjartur Ingi
  Sigurbergsson and Leon Derczynski
- [Is there Gender bias and stereotype in Portuguese Word Embeddings?](https://arxiv.org/abs/1810.04528), by Brenda
  Salenave Santana, Vinicius Woloszyn and Leandro Krug Wives

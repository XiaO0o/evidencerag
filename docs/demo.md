# The demo video

The [video at the top of the README](../README.md#demo), 64 seconds without sound and with English captions, shows the [web page](usage.md#web-page), served offline, answer two stored questions: one with a citation, and one it declines. The two examples were chosen to show what the system does; how well it does it is measured by the [final figures](findings.md#final-figures-on-the-held-out-test-split). Planned in [issue #57](https://github.com/XiaO0o/evidencerag/issues/57).

## Choosing the papers and the questions (planned 2026-12-20, before the recording)

### Rules

1. **Three kinds of question**, each answered as the annotators would have it ([`src/evidencerag/demo.py`](../src/evidencerag/demo.py)):
   - cited: answerable, with its evidence among the ten paragraphs, answered with Answer-F1 and Evidence-F1 of 1 where its best reference is extractive or abstractive;
   - declined: called unanswerable by every annotator, and declined;
   - yes/no: its best reference is yes or no, answered with Answer-F1 and Evidence-F1 of 1.
2. **A license that allows the video to show the paper's text**: CC BY or CC0, as arXiv gives it. Paper text is kept out of the repository, apart from an 11-word example in [data_notes.md](data_notes.md); the video shows it for these papers only, with their credits.
3. **Stored answers only**: the page is served offline, and nothing is sent to the Claude API.

### What was found (2026-12-20)

- Among the 2,593 questions of the 888 papers of the full train run, [`scripts/pick_demo_questions.py`](../scripts/pick_demo_questions.py) finds a cited question in 140 papers, a declined one in 125 and a yes/no one in 70. 3 papers have all three kinds, and 18 have a cited and a declined question.
- All 18 are under arXiv's non-exclusive distribution license, which gives no right to show their text.
- The licenses of the other 229 papers with a cited or a declined question, read through arXiv's OAI-PMH interface: 187 under arXiv's license, 23 under CC BY 4.0, 11 under CC BY-NC-SA 4.0, 5 under CC BY-SA 4.0 and 3 under CC0 1.0. Under CC BY or CC0, 13 papers have a cited question and 13 a declined one, and none has both.
- So, by the author's decision, the two kinds are shown on two papers. The yes/no kind is left out: the one CC BY paper with a yes/no question answered right, 1909.05246, cites four paragraphs for it.
- A reading file of 4 papers with a cited question and 5 with a declined one (`--read`, not committed: it holds paper text). The author chose:

| Shot | Paper | License on arXiv | Question | Record |
| --- | --- | --- | --- | --- |
| An answer with its citation | `1908.04531`, Offensive Language and Hate Speech Detection for Danish | CC BY 4.0, both versions (2019 and 2023) | `b69f0438c1af4b9ed89e531c056d9812d4994016` | Answer-F1 1.0 and Evidence-F1 1.0; cites `1908.04531:s03:p016` |
| A refusal | `1810.04528`, Is there Gender bias and stereotype in Portuguese Word Embeddings? | CC BY 4.0, one version (2018) | `519db0922376ce1e87fcdedaa626d665d9f3e8ce` | Declined; every annotator called it unanswerable |

### Checked on the offline server (2026-12-20)

`scripts/serve.py experiments/2026-12-11_answers-opus-v1-k10 --offline --port 8001`, with the models on the Mac's GPU. Port 8000 was taken by the API of `docker compose`.

- Both questions, asked through `POST /ask`, got their stored responses at no cost: the same answer or refusal, the same cited paragraph and the same ten paragraphs as the record.
- On the page, retrieval took 1.01 s and 0.87 s (measured by hand, not recorded).
- On the page, "Danish" finds one paper, and so does "gender bias portuguese".

## The video (recorded and edited 2026-12-21)

| From | What is shown | Caption |
| --- | --- | --- |
| 0:00 | Title card | EvidenceRAG. Ask a question about a scientific paper. The answer cites the paragraphs it rests on, or says the paper does not answer. |
| 0:04 | "Danish" typed in the search, which finds the paper | Find one of 1,169 papers |
| 0:10 | The paper's title and abstract; the question "How large was the dataset of Danish comments?" clicked | Ask one of its QASPER questions |
| 0:16 | The answer, and the paragraph it cites | The answer cites the paragraph it rests on |
| 0:22 | The end of the paragraph, and the status line | A stored answer: no API call in this video |
| 0:26 | "gender bias por" typed in the search, which finds the second paper | Another paper (typing sped up) |
| 0:31 | "Does this paper target European or Brazilian Portuguese?" clicked | A question every annotator called unanswerable |
| 0:35 | "Not enough evidence in this paper", and the status line | No evidence in the paper, so it declines |
| 0:40 | The page in French, then in its light appearance | English or French, dark or light |
| 0:47 | The README on GitHub, down to the final figures | Examples chosen for this video. Measured once on 1,451 held-out test questions |
| 0:55 | End card | The repository's address, and the credits below |

The numbers of the captions are those of the page (1,169 papers of train and dev) and of the final run on test (1,451 questions). The page's status lines show stored answers at $0.0000, with 1.06 s and 0.91 s of retrieval.

### How it was made

1. The page was served as above and recorded by the author with macOS's screen recording, in one take of 82 seconds without sound. The README was recorded apart, on GitHub, in 13 seconds.
2. A script that uses macOS's own frameworks, and is not committed, cut the two recordings, enlarged the middle of the window, and added the captions and the two cards. Three edits change what the page itself shows:
   - in the cited paragraph, the sentence that states the answer is highlighted; the page does not do this;
   - the typing of the second search is 2.6 times faster, as its caption says;
   - the shots of the answer and of the refusal, where the page stands still, are slowed to give time to read.
3. The video, H.264 at 1920 × 1080 and 7.7 MB, was uploaded to GitHub in a comment on [issue #57](https://github.com/XiaO0o/evidencerag/issues/57#issuecomment-7926766778). It is not committed.

### Changes from the plan

- 64 seconds instead of about 90: the pauses were cut.
- Edited by a script instead of iMovie: the window recorded was wide and its text small, so each shot needed its own framing.
- 1080p instead of 720p: the text is sharper, and the file still fits GitHub's limit of 10 MB for a video on a free plan.

## Credits

- Gudbjartur Ingi Sigurbergsson and Leon Derczynski. Offensive Language and Hate Speech Detection for Danish. LREC 2020. [arXiv:1908.04531](https://arxiv.org/abs/1908.04531), CC BY 4.0.
- Brenda Salenave Santana, Vinicius Woloszyn and Leandro Krug Wives. Is there Gender bias and stereotype in Portuguese Word Embeddings? PROPOR 2018. [arXiv:1810.04528](https://arxiv.org/abs/1810.04528), CC BY 4.0.
- The questions and annotations: [QASPER](https://arxiv.org/abs/2105.03011) (Dasigi et al., 2021), CC BY 4.0 according to its [dataset card](https://huggingface.co/datasets/allenai/qasper).

## Limitations

- Two examples, chosen: they show what the system does, not how often it does it.
- The abstract and the paragraphs are shown as QASPER gives them, with its markup, such as `\textit{...}` and `BIBREF0`.
- The licenses were read on arXiv on 2026-12-20, by a script that is not committed; arXiv gives a license for each version.

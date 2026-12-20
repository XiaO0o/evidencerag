# The demo video

A video of about 90 seconds, without voice and with English captions, shows the [web page](usage.md#web-page), served offline, answer two stored questions: one with a citation, and one it declines. The two examples were chosen to show what the system does; how well it does it is measured by the [final figures](findings.md#final-figures-on-the-held-out-test-split). Planned in [issue #57](https://github.com/XiaO0o/evidencerag/issues/57).

## Choosing the papers and the questions (planned 2026-12-20, before the recording)

### Rules

1. **Three kinds of question**, each answered as the annotators would have it ([`src/evidencerag/demo.py`](../src/evidencerag/demo.py)):
   - cited: answerable, with its evidence among the ten paragraphs, answered with Answer-F1 and Evidence-F1 of 1 where its best reference is extractive or abstractive;
   - declined: called unanswerable by every annotator, and declined;
   - yes/no: its best reference is yes or no, answered with Answer-F1 and Evidence-F1 of 1.
2. **A license that allows the video to show the paper's text**: CC BY or CC0, as arXiv gives it. Paper text has been kept out of the repository and of everything published so far; the video is the one place it appears, for these papers only, with their credits.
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

## Storyboard and captions

| # | About | What is shown | Caption |
| --- | --- | --- | --- |
| 1 | 0:00–0:06 | Title card | EvidenceRAG: answers about a scientific paper that cite its paragraphs, or say it does not answer |
| 2 | 0:06–0:18 | "Danish" typed in the search, the paper opened, its abstract | Find one of 1,169 papers |
| 3 | 0:18–0:42 | The question "How large was the dataset of Danish comments?" clicked; the answer, the paragraph it cites and the status line | A question from QASPER: the answer cites the paragraph it rests on |
| 4 | 0:42–1:02 | Back at the top, "gender bias portuguese" searched, the paper opened, "Does this paper target European or Brazilian Portuguese?" clicked | Every annotator called this question unanswerable: it declines |
| 5 | 1:02–1:10 | FR, then the light appearance | English or French, light or dark |
| 6 | 1:10–1:25 | The README on GitHub, at the final figures | Examples chosen for this video. Measured once on 1,451 held-out test questions |
| 7 | 1:25–1:32 | End card | The credits below, and the repository's address |

The numbers of the captions are those of the page (1,169 papers of train and dev) and of the final run on test (1,451 questions).

## How it is recorded

1. Start the server as above, in a terminal of its own, and wait for `Uvicorn running on http://127.0.0.1:8001`.
2. Open http://127.0.0.1:8001 in a browser window of about 1280 × 800, with no other tab, bookmark bar or extension in view, and turn on Do Not Disturb.
3. Record the window with macOS's screen recording (Command-Shift-5, "Record Selected Portion"), without sound, following shots 2 to 5, with a pause of about two seconds after each answer appears. Shot 6 is recorded the same way on the repository's page.
4. In iMovie: trim the clips, add the title and end cards, and the captions as titles over the clips.
5. Export as H.264 at 720p, under GitHub's 10 MB limit for videos on a free plan; if larger, compress with `avconvert --preset Preset1280x720`.
6. Upload the video to GitHub by dragging it into a comment, which gives it an address, and show it at the top of the README. The video is not committed.

## Credits

- Gudbjartur Ingi Sigurbergsson and Leon Derczynski. Offensive Language and Hate Speech Detection for Danish. LREC 2020. [arXiv:1908.04531](https://arxiv.org/abs/1908.04531), CC BY 4.0.
- Brenda Salenave Santana, Vinicius Woloszyn and Leandro Krug Wives. Is there Gender bias and stereotype in Portuguese Word Embeddings? PROPOR 2018. [arXiv:1810.04528](https://arxiv.org/abs/1810.04528), CC BY 4.0.
- The questions and annotations: [QASPER](https://arxiv.org/abs/2105.03011) (Dasigi et al., 2021), CC BY 4.0 according to its [dataset card](https://huggingface.co/datasets/allenai/qasper).

## Limitations

- Two examples, chosen: they show what the system does, not how often it does it.
- The abstract and the paragraphs are shown as QASPER gives them, with its markup, such as `\textit{...}` and `BIBREF0`.
- The licenses were read on arXiv on 2026-12-20, by a script that is not committed; arXiv gives a license for each version.

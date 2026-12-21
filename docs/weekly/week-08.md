# Week 8

## Done

- The review by hand of the final run merged as PR #54, which ended week 7.
- The README in its final form (issue #55):
  - a short page, 115 lines instead of 413: what the system does, the final figures on test, how it works, with a diagram, how it was evaluated, what was found, how to run it, and its limitations;
  - the details moved word for word into `docs/findings.md`, for the results on test, train and dev and what was built week by week, and `docs/usage.md`, for every command. A script compared the 11 moved sections with the old README: their 360 lines and 48 relative links are the same, apart from three heading levels and the name of one heading;
  - every number of the new README checked against the old one: 65 numbers, none new;
  - the links and comments that pointed to the README's sections on usage now point to `docs/usage.md`;
  - an MIT license for the code.
- For making the repository public, a scan of every version of every file in the history, every commit message, the issue and pull request texts on GitHub, and GitHub's record of pushes, by a script kept outside the repository.
- Tests: 509, unchanged.
- The README merged as PR #56. The author made the repository public on 2026-12-20, with a description and topics.
- A demo video from stored answers (issue #57), at the top of the README:
  - a script, with tests, lists the papers that have a question answered with a right citation, one rightly declined, and a yes/no one answered right;
  - as the video shows paper text, only papers under CC BY or CC0 on arXiv were kept, and the author chose two, both CC BY 4.0, from a reading file;
  - both questions asked again on the offline server: the same answers, citations and paragraphs as the record, at no cost;
  - recorded by the author, then cut, enlarged and captioned by a script that is not committed: 64 seconds.
- Tests: 509 to 525, with 16 new.

## Findings

- The scan found no secret, no file that should not be committed, no email address, no file over 1 MB, no force push, and no pushed commit outside `main`.
- One local path shows the user name of the author's computer, in the pytest output pasted into PR #2. The author edited that text on 2026-12-20, and deleted its old revision.
- No text shares 15 or more consecutive words with the papers. Of the 17 that share 10 to 14:
  - 10 are versions of `docs/results.md` and `docs/answer_notes.md` whose rows of results, mostly zeros, match numbers in a paper by chance;
  - one is PR #18, whose search output lists section headings of a paper; its paragraph text had been left out;
  - 6 are the versions of `docs/data_notes.md` with an 11-word example from paper 1801.02243, quoted with its ID to show how QASPER writes formulas. The author keeps it.
- The 18 merge commits that GitHub made, from PR #20 on, name the author by the display name of their GitHub profile, with a noreply address. The author leaves them as they are.
- Papers that can be shown are rare. Of 888 train papers, 3 have all three kinds of question and 18 a cited and a declined one, all 18 under arXiv's own license, which does not allow it. Of 229 more with one of the two, 23 are under CC BY 4.0 and 3 under CC0. The video therefore uses two papers, and has no yes/no question.

## Blockers

- None.

## Next

- A pull request for the demo video.
- Material for applications.
- About $2.18 of the API credit is left, computed from the costs of the runs: no further paid run is planned.
- If time allows: read the misses of dev, and review the French strings, the 60 earlier answer-error labels and the 40 disagreement labels.

# Week 7

## Done

- Docker merged as PR #46, which ended week 6.
- The plan for week 7, agreed with the author: confirm the answer setting once on dev, run it once on test, then review citations by hand on a fixed sample and analyse the errors. No public deployment: a demo video in week 8 instead.
- Answer experiments on dev, only as confirmations of a recorded run on all of train:
  - refused before any estimate if a setting differs;
  - refusals reported with an interval in every group, the disputed questions included.
- Dev contexts, built in 17.1 minutes and checked against the recorded dev reranking.
- Both floors on dev, then the answer setting once on all 1,005 dev questions, for $7.62 within a budget of $12. Every prediction was committed before its run.
- A mistake found while scoring: the comparison by group did not rebuild the outcome on dev. Fixed with one shared function and two tests.
- Tests: 447 to 465, with 18 new.
- The dev confirmation merged as PR #48.
- At the author's request, one attempt at a better prompt before the test run (issue #49):
  - 30 misses of the full train run read first, labelled by Claude and not yet reviewed by the author;
  - prompt v2, v1 with three changes taken from the reading, while v1 stays as it is;
  - a pilot of 20 questions ($0.31), then all of train ($20.19), then, as v2 was chosen, one run on dev ($7.89). Every prediction and both rules were committed before the runs.
- Tests: 465 to 467, with 2 new.
- Prompt v2 merged as PR #50.
- The final run on test (issue #51):
  - the runners accept a test experiment only as the one final run of a dev confirmation, unchanged;
  - the four test configs, the reranked retrieval, both floors and the setting, committed with their predictions before test was processed;
  - test processed, its 20,233 units embedded in 8.8 minutes, retrieval run and verified, and contexts built and checked;
  - both floors, then the setting once on all 1,451 test questions, for $10.76 within a budget of $12.
- The results summary shows the final run on test in a table of its own; it had first been listed as a dev confirmation.
- Tests: 467 to 485, with 18 new.
- The final run on test merged as PR #52.
- The review by hand of the final run (issue #53):
  - a script draws answered questions for the author to judge, with a reading file that shows no score and no mark of the annotated paragraphs, and counts the author's labels against the metrics;
  - the author judged each citation and each answer of 40 answered test questions;
  - Claude labelled 30 misses of the test run, and the author reviewed every label and changed 10; a changed label keeps Claude's category.
- Tests: 485 to 509, with 24 new.

## Findings

- On dev, the setting's lead over the first paragraph is confirmed on both metrics: 43.2 points of Answer-F1 [+40.6, +45.8] and 31.1 of Evidence-F1 [+28.2, +34.1], against 41.8 and 29.2 on train.
- Dev scores, 54.0% Answer-F1 and 59.8% Evidence-F1, are higher than train's 50.7% and 52.5%, as predicted. Most dev questions have two annotators and the best one counts, and dev's question groups are easier for this setting. The two splits are not comparable.
- Refusals follow the evidence on dev as on train: each train rate lies inside the dev interval of its group.
- All twenty predictions were right, the floors' included.
- The dev batch of 1,005 requests finished in about 3 minutes (measured by hand).
- Where the full train run misses points, measured by hand on its stored predictions, not recorded:
  - 29.7 of the 49.3 points of Answer-F1 it misses are on answered questions whose evidence was among the ten paragraphs;
  - there, extractive answers are about as long as the references (16.7 words against 14.9), but only 54% of their words are in the reference, and 63% of the reference's words in them: other words, more than too many words.
- In the reading of 30 misses, 10 answers held the reference but added detail, and 6 remarked on what the paragraphs do not give.
- Prompt v2 against v1:
  - on train, Answer-F1 +2.8 points [+2.0, +3.7] and Evidence-F1 +0.0 [−0.7, +0.7], so the rule chose v2;
  - on dev, Answer-F1 +5.6 [+4.2, +7.0], confirmed, but Evidence-F1 −1.2 [−2.3, −0.0], reversed. By the rule fixed before the runs, test uses v1.
- Shorter answers made the gain: 10.2 words on average on train, against 15.0. The stricter rule for declining changed little: 322 declines against 308.
- Predictions: 11 of 16 right on train, and 15 of 19 on dev. Most of the wrong ones are about declines, which changed less than expected, and about the size of the dev results.
- The batches of 2,572 and 1,005 requests finished in about 5 and 7 minutes (measured by hand).
- The final figures, on test: Hit@5 82.4% [80.2, 84.5] and Evidence Recall@5 74.1% [71.7, 76.4]; Answer-F1 60.6% [58.8, 62.4] and Evidence-F1 65.3% [63.2, 67.4], with 11.8% of the questions declined.
- On test, Claude is above the first paragraph by 48.3 points of Answer-F1 [+46.3, +50.4] and 28.5 of Evidence-F1 [+26.0, +31.2]. Its lead holds on all three splits.
- Every score is highest on test, the floors' included, as predicted: test questions have the most annotators, and the best one counts.
- Predictions for test: 22 of 24 right. Both misses lie less than a point above their ranges: Hit@1 47.4%, and the first paragraph's Evidence-F1 36.8%.
- The test batch of 1,450 requests finished in about 4 minutes (measured by hand).
- By the author's judgment of 40 answered test questions, 63 of the 64 citations support the answer at least in part, 31 of them fully, and 32 of the 40 answers are right, 7 partly right and 1 wrong.
- The metrics understate both: 8 of the 31 fully supporting citations were marked by no annotator, and 11 of the 32 right answers score Answer-F1 below 0.5.
- Of 30 test misses, after the author's review, 14 lack the evidence among the ten paragraphs, 7 hold the reference with added detail, 6 have questionable references, 2 are right in other words and 1 is a wrong yes/no. The author changed 10 of Claude's 30 labels, 9 of them away from the reply.

## Blockers

- None.

## Next

- A pull request for the review by hand.
- Week 8: the README in its final form, a demo video from stored answers, and material for applications.
- About $2.18 of the API credit is left, computed from the costs of the runs: no further paid run is planned.
- If time allows: read the misses of dev, and review the French strings, the 60 earlier answer-error labels (30 of them from this week) and the 40 disagreement labels.
- Perhaps make the API answer as soon as the database is back, instead of at the pool's next try.

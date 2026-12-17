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

## Findings

- On dev, the setting's lead over the first paragraph is confirmed on both metrics: 43.2 points of Answer-F1 [+40.6, +45.8] and 31.1 of Evidence-F1 [+28.2, +34.1], against 41.8 and 29.2 on train.
- Dev scores, 54.0% Answer-F1 and 59.8% Evidence-F1, are higher than train's 50.7% and 52.5%, as predicted. Most dev questions have two annotators and the best one counts, and dev's question groups are easier for this setting. The two splits are not comparable.
- Refusals follow the evidence on dev as on train: each train rate lies inside the dev interval of its group.
- All twenty predictions were right, the floors' included.
- The dev batch of 1,005 requests finished in about 3 minutes (measured by hand).
- Where the full train run misses points, measured by hand on its stored predictions, not recorded:
  - 29.7 of the 49.3 points of Answer-F1 it misses are on answered questions whose evidence was among the ten paragraphs;
  - there, extractive answers are about as long as the references (16.7 words against 14.9), but only 54% of their words are in the reference, and 63% of the reference's words in them: other words, more than too many words.

## Blockers

- None.

## Next

- A pull request for the dev confirmation.
- At the author's request, an attempt at a better prompt before the test run:
  - designed and chosen on train only, and compared in pairs with prompt v1 on all of train;
  - if chosen, confirmed once on dev, with its record saying that dev is no longer a fresh look;
  - within the API credit left, keeping enough for the test run.
- The run on test, then the review of citations and the error analysis, with the misses of dev.
- Review the French strings, and the 30 answer-error labels and 40 disagreement labels carried over from week 4.
- Perhaps make the API answer as soon as the database is back, instead of at the pool's next try.

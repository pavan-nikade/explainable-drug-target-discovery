# Ranking problems (item 3): status and options

## Current state
- Within one drug, scores rank candidates usefully. Among the top predictions for 40 sampled drugs, minimum leaf size 5 gives 4,307 distinct scores, against 192 at leaf size 1.
- Across drugs, scores still saturate. About 27% of sampled drugs have a top score of 0.99 or more. A high score mostly reflects how well-connected a drug is.
- Hub compounds dominate their own candidate lists. The app now warns when a pair's popularity percentile is 99 or higher.

## Options
1. **Keep the current model and communicate it.** Within-drug ranking is the only comparison the app presents. Report the saturation and popularity results as limitations. No new compute. Recommended for the report.
2. **Calibrate and compare across drugs.** Fit a Platt curve on validation pairs. This makes probabilities comparable in size, but does not separate candidates that the forest scores identically. About 15 minutes of work.
3. **Remove popularity from the score.** Rank by the residual of the model score after regressing on degree. Changes what the ranking means, so it needs its own evaluation on the test set before use.

## Decision needed
Which option to adopt. Recommendation: option 1 for the report, with option 3 evaluated as an ablation if time allows.

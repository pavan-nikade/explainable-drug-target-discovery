# Results

All results use the same temporal split: train and validate on the earlier CTD release (January–February 2026 reports), test on the 416 therapeutic drug–disease pairs first recorded in the later release (October 2026). Test negatives are sampled at 1:1, 1:10 and 1:100. The split is fixed; the spread below reflects model randomness only.

## Main comparison (five seeds: 13, 21, 34, 55, 89)

Mean ± sample SD.

| Model | AUROC 1:1 | AUPRC 1:100 | Warm AUROC 1:1 |
|---|---|---|---|
| Node2Vec + Random Forest (pairs excluded from walks) | 0.888 ± 0.003 | 0.212 ± 0.014 | 0.889 ± 0.005 |
| RGCN, main (pairs excluded from graph) | 0.798 ± 0.010 | 0.076 ± 0.006 | 0.803 ± 0.009 |
| RGCN, halves (training pairs split between message and supervision) | 0.830 ± 0.010 | 0.080 ± 0.013 | 0.856 ± 0.008 |
| RGCN, all (all training pairs in graph) | 0.867 ± 0.005 | 0.088 ± 0.009 | 0.882 ± 0.005 |
| Degree baseline (fixed) | 0.785 | 0.068 | 0.886 |

Node2Vec + Random Forest is the primary model. RGCN is reported as a comparison.

## Interpreting the RGCN ablation

- The all-pairs gain over the main setting (about 0.07 AUROC) is larger than the seed spread (about 0.01), so it is not noise.
- The halves setting keeps about half of that gain. A shortcut, in which training pairs act as their own message edges, plausibly accounts for the difference. Halves is not a clean control: it trains on half the message edges and evaluates on all of them, so the result is partial evidence.
- RGCN on a single GPU is not bit-for-bit reproducible. Repeated runs with the same seed differed by up to about 0.035 AUROC (seed 13, halves: 0.806 to 0.841). Differences between RGCN settings smaller than that are not interpreted.

## Reproducibility

- Node2Vec + Random Forest: deterministic on one CPU. Re-running seed 13 reproduced its metrics exactly.
- RGCN: not deterministic on GPU. Deterministic-mode settings and a CSR sparse-operation variant were tried and did not remove the variation, so they were reverted.

## Pathway-size sensitivity

Setting C removes the 118 pathways above 200 genes (the 95th percentile of pathway size, 2,363 pathways in total).

- Explanation level (no retraining): the top three evidence pathways are identical to the baseline for 96.4% of the 334 test pairs with indirect evidence. Downranking broad pathways (setting B) changes nothing visible here.
- Model level (five seeds, Node2Vec + RF): AUROC 0.890 ± 0.004 with filtering, against 0.888 ± 0.003 at baseline; AUPRC at 1:100 0.227 ± 0.009, against 0.212 ± 0.014. Differences are within the seed spread.

Conclusion: broad pathways do not drive the predictions, and removing them does not change performance. The baseline (all pathways) remains the primary method.

## Score saturation and within-drug ranking

- The forest's top scores saturate: at minimum leaf size 1, half of the drugs sampled had a top score of 0.99 or more, with only 192 distinct scores across their top predictions.
- Minimum leaf size 5, chosen on validation pairs (AUROC 0.900 against 0.905 at leaf size 1, costing about 0.005), reduces this to about 27% of drugs and 4,307 distinct scores.
- Saturation remains. Across drugs, scores mostly track how well-connected each drug is. Within a drug, the ranking is used.

## Literature check (first pass)

Status is recorded in `reviews/reviews.csv`. Each verdict is a first-pass screen from one or two searches and needs human review. A published study can support an association without establishing treatment.

Top prediction for each sampled drug (10 of 10 reviewed):

| Drug → disease | Status | Summary |
|---|---|---|
| Fluoxetine → cognition disorders | Reported in literature (mixed) | Small Alzheimer's trial reported cognitive benefit with rivastigmine; reviews and case reports describe cognitive side effects. |
| Alpha-ketoglutarate → weight loss | Reported in literature (mice only) | Two mouse studies; no human trial found. |
| Fluorouracil → melanoma | Reported in literature (mixed) | A 2012 small topical study reports responses; systemic trials show low activity. |
| Risperidone → seizures | Contradicted | Seizures are a labelled risk of the drug. |
| Metformin → heart failure | Contradicted | Met-HeFT randomised trial and a meta-analysis found no cardiovascular outcome benefit. |
| Triiodothyronine → drug-induced liver injury | Reported in literature (preclinical) | Rats protected against ischaemia-reperfusion liver injury; no study of drug-induced liver injury in people. |
| Astaxanthin → acute kidney injury | Reported in literature (animal only) | Several rodent studies; no human trial found. |
| Naringenin → acute kidney injury | Reported in literature (animal only) | Several animal studies; limited clinical research. |
| Sulforaphane → adenocarcinoma | Reported in literature (pilot trials) | Pilot trials tested feasibility and safety, not efficacy. |
| Perillyl alcohol → necrosis | Not found | Studied in cancer; no study treats necrosis as an indication. |

Most of the 100-row literature sheet remains unreviewed. The top-ten check is a sample of the highest-ranked predictions, not a systematic review.

## Ranking limitation (reported, not addressed)

Scores are comparable only within one drug. Across drugs, the forest's top scores saturate: at minimum leaf size 5, about 27% of sampled drugs still have a top score of 0.99 or more. A high score mostly reflects how well-connected a drug is. Hub compounds dominate their own candidate lists, and the app flags pairs whose popularity percentile is 99 or higher. The analysis reports this as a limitation; the ranking method itself has not been changed.

## Faithfulness test (run, negative result)

Run on the author's machine: K = 10 test pairs with gene–pathway evidence, R = 5 random control sets per pair, one fit per condition (seed 13), retraining with the evidence nodes or control nodes removed from the walk graph. Full protocol: `docs/faithfulness_protocol.md`.

- Mean score change when evidence nodes are removed: −0.050 (score went up, on average). Mean change for random controls: −0.022.
- Evidence removal lowered the score more than the random mean for 4 of 10 pairs, which is what chance would give.
- One-sided Wilcoxon test, evidence against random: p = 0.86.
- Retraining noise is larger than the effect. Two baseline fits with seeds 13 and 21 differ by 0.061 on average (SD 0.052), which is more than the −0.028 gap between evidence and random drops.

Conclusion: this run gives no evidence that the model's scores depend on the evidence nodes shown in the paths. The test had too little power to show the opposite either. The evidence paths should be presented as what the graph contains, not as the reasons the model scored a pair.

To test this properly, the next run needs lower noise: several seeds per condition (for example 5), so that retraining variation averages out, and more pairs. That is roughly 5 to 10 times the current cost.

## Limitations

- A single temporal split, with 416 test pairs. Confidence intervals on AUROC for a set this size are roughly ±0.03 (estimated from the test-set size), so differences below that should be read cautiously.
- Cold-start pairs (drugs or diseases with no earlier evidence) are a small share of the test set (41 of 416 pairs have an unseen drug), and are reported separately as warm AUROC.
- Evidence paths describe what the graph contains. They do not show that the model relies on them. The faithfulness test that would show this requires retraining and has not been run.

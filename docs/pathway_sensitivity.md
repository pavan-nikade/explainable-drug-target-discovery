# Pathway-size sensitivity

Pathways are ranked for explanation by how many genes they contain (fewest first). This is a specificity proxy: smaller gene sets are described as narrower in scope, not as more biologically specific.

Settings:
- **A (baseline):** all pathways, ranked by gene count.
- **B (downranking):** all pathways kept; pathways above the 90th percentile (124 genes) ranked last.
- **C (filtering):** pathways above the 95th percentile (200 genes) excluded. This removes 118 of 2,363 pathways.

Explanation level (no retraining, 334 test pairs with indirect evidence):
- A vs B: top three pathways identical for 100% of pairs.
- A vs C: identical for 96.4%; 4 pairs keep no indirect evidence under C.

Model level (Node2Vec + RF, five seeds): C gives AUROC 0.890 ± 0.004 against 0.888 ± 0.003 for A; AUPRC at 1:100 0.227 ± 0.009 against 0.212 ± 0.014. Differences are within the seed spread.

Conclusion: broad pathways do not drive the predictions, and removing them does not change performance. The baseline (A) remains the primary method. The sensitivity results are reproducible with `scripts/run_setC_seeds.sh` and the explanation-level comparison in `src/dtd/evidence/sensitivity.py`.

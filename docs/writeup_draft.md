# Explainable drug–disease candidates from curated CTD evidence: a temporally evaluated pipeline

## Abstract
We build a drug–disease candidate pipeline on the Comparative Toxicogenomics Database (CTD). A Random Forest on random-walk embeddings of an earlier CTD release ranks candidate diseases for each drug, and every ranking is accompanied by evidence paths checked hop by hop against the data. We evaluate on associations first recorded in a later release, which tests prediction of genuinely new evidence rather than recovery of held-out links. On 416 new therapeutic pairs, the Random Forest reaches AUROC 0.888 ± 0.003 at 1:1 negatives, against 0.785 for a degree-only baseline (five seeds). Removing evidence nodes from the graph did not measurably change the model's scores, so the paths describe graph content rather than the model's reasons. A first-pass literature screen of the ten highest-ranked predictions found support for two and contradiction for two. The pipeline is a research tool for generating hypotheses; it does not establish treatment effects.

## 1. Introduction
Repurposing candidates are usually proposed from graphs of curated associations, but reported performance is often inflated by random link splits and by graph structure that already encodes the labels. We ask two questions: whether a model trained on earlier curated evidence ranks associations that appear later, and whether the evidence paths offered to a reviewer reflect what the model uses.

## 2. Data
- Earlier release: CTD files with report dates 29 January and 26 February 2026, treated as one set. The chemical–gene file is dated 26 February 2026.
- Later release: CTD files with report date 29 October 2026.
- Filter: therapeutic chemical–disease associations only, in both releases. Marker/mechanism associations are excluded because they do not mean a drug treats a disease.
- The pipeline refuses any CTD file without its report-date header. Dates per file are recorded in `data/MANIFEST.json`.
- Counts: 39,448 therapeutic pairs in the earlier release and 39,842 in the later one. 416 pairs are new in the later release; 22 earlier pairs are absent from it.

## 3. Method
**Graph.** Drug–gene, gene–disease, gene–pathway and disease–pathway edges from the earlier release, each with its reverse. Drug–disease pairs are excluded from the graph, because they are the labels.

**Embeddings.** Uniform random walks (5 walks of length 30 per node) and skip-gram Word2Vec with 64 dimensions. The graph has 84,443 nodes and about 7.7 million directed edges.

**Classifier.** A Random Forest with 200 trees and minimum leaf size 5 on the concatenated drug and disease embeddings. Training positives are the earlier-release pairs; negatives are random pairs not in either release. Minimum leaf size 5 was chosen on validation pairs. It cost 0.005 AUROC against leaf size 1 and reduced score saturation.

**Ranking.** Candidates are ranked within each drug. Scores are not comparable across drugs (Section 6).

**Evidence.** Two path types: drug–gene–disease, and drug–gene–pathway–disease. Each hop is checked against the data before a path is shown. Explanations are generated from templates, filled only with computed names and numbers, and pass a name check and a number check.

## 4. Evaluation design
- **Temporal split.** Train on the earlier release (35,503 pairs), validate on a random 10% of earlier pairs (3,945), and test on the 416 later pairs. Test negatives are sampled at 1:1, 1:10 and 1:100 from pairs absent from both releases.
- **Baselines.** Degree baseline (drug degree × disease degree, counted over the earlier graph). RGCN in three training modes (Section 5.2).
- **Subsets.** Warm pairs, where both drug and disease have earlier edges. Cold-start pairs: 41 of 416 test pairs have an unseen drug and 9 an unseen disease.
- **Popularity.** Each candidate is also shown with its degree-baseline percentile, so readers can see how much of its rank is popularity.
- **Seeds.** Five seeds (13, 21, 34, 55, 89), with the split fixed. Spreads reflect model randomness only.

## 5. Results
### 5.1 Main comparison (mean ± SD over five seeds)

| Model | AUROC, 1:1 | AUPRC, 1:100 | Warm AUROC, 1:1 |
|---|---|---|---|
| Node2Vec + Random Forest | 0.888 ± 0.003 | 0.212 ± 0.014 | 0.889 ± 0.005 |
| Degree baseline (fixed) | 0.785 | 0.068 | 0.886 |

Node2Vec + Random Forest is clearly ahead of the degree baseline at every negative ratio. Its advantage comes mainly from cold-start pairs: its AUROC is almost unchanged on warm pairs, while the degree baseline drops sharply on cold-start pairs, which it scores zero.

### 5.2 RGCN training modes
| Mode | AUROC, 1:1 | AUPRC, 1:100 |
|---|---|---|
| Main (pairs excluded from graph) | 0.798 ± 0.010 | 0.076 ± 0.006 |
| Halves (training pairs split) | 0.830 ± 0.010 | 0.080 ± 0.013 |
| All (all training pairs in graph) | 0.867 ± 0.005 | 0.088 ± 0.009 |

Including training pairs in the graph raises AUROC by about 0.07, larger than the seed spread. The halves variant keeps about half of that gain. The halves variant is partial evidence, not a clean control, because it evaluates on the full message graph. RGCN is reported as a comparison; Node2Vec + Random Forest is the primary model. GPU training is not bit-reproducible; differences between RGCN settings smaller than about 0.035 AUROC are not interpreted.

### 5.3 Pathway-size sensitivity
Pathways above 200 genes (the 95th percentile, 118 of 2,363 pathways) were removed in a second setting. The top three evidence pathways are unchanged for 96.4% of the 334 test pairs with gene–pathway evidence. Model performance is unchanged: AUROC 0.890 ± 0.004 against 0.888 ± 0.003, and AUPRC at 1:100 0.227 ± 0.009 against 0.212 ± 0.014. Broad pathways do not drive the predictions.

### 5.4 Faithfulness of evidence paths
We retrained the model with each pair's evidence genes and pathways removed from the walk graph, and compared the score change with that from removing random nodes of the same kinds and counts (10 pairs, 5 controls each, one seed per fit). Removing evidence lowered the score by −0.050 on average, against −0.022 for random controls. The evidence removal lowered the score more than the random mean for 4 of 10 pairs, and the one-sided Wilcoxon test gives p = 0.86. Retraining noise is larger than the effect: two baseline fits differing only in seed differ by 0.061 on average. The test is therefore inconclusive, and the paths are presented as graph evidence, not as the model's reasons.

### 5.5 Literature screen of the top predictions
For each of the ten drugs sampled from the later-release test set, we took the highest-ranked prediction and searched the literature (one or two searches each). Verdicts are first-pass screens and need human review.
- Reported in literature: 7 (of which 2 mixed, 4 animal or preclinical only, 1 pilot-trial only).
- Contradicted: 2 (metformin for heart failure, where randomised evidence shows no benefit; risperidone for seizures, a labelled risk).
- Not found: 1 (perillyl alcohol for necrosis).

These ten are a sample of top predictions, not a systematic review. Most of the 100-row candidate sheet is unreviewed.

## 6. Discussion
**Ranking across drugs.** The forest's scores saturate for many drugs, and across drugs they largely track how well-connected each drug is. Within a drug, the ranking is useful. We report this as a limitation and do not compare scores across drugs.

**Popularity.** For hub compounds, the top candidates are often high-degree diseases. The degree-baseline percentile is shown with each candidate, and candidates in the top 1% by popularity are flagged.

**What the evidence paths can and cannot say.** They show that a connection exists in curated data. They do not show that the model relies on that connection, and the faithfulness test was inconclusive. They also do not show that the connection is biologically causal.

**Strengths.** A leakage-controlled temporal evaluation; full provenance of every input file; evidence checked hop by hop; explanations that pass name and number checks.

## 7. Limitations
- One temporal split, 416 test pairs. AUROC intervals are roughly ±0.03, so differences below that should be read cautiously.
- Cold-start pairs are a small share of the test set.
- The later release is used only as the test set. The validation set is a random split of earlier pairs.
- Pathway membership has no date in CTD and is treated as always available, so it may carry information from after the cut-off.
- The faithfulness test is inconclusive at the current cost.
- Literature verdicts come from one or two searches each.

## 8. Conclusion
A Random Forest on random-walk embeddings of curated evidence ranks associations that appear in a later release better than popularity alone, on average across five seeds. The ranking is useful within a drug, and the evidence paths are checked against the data. The model's scores do not measurably depend on the evidence nodes shown, and the top predictions need literature review before any claim. The pipeline is a tool for generating hypotheses for expert review.

## Appendix: reproducing the results
- `docs/results.md`: all tables and the interpretation of each.
- `docs/faithfulness_protocol.md`: the faithfulness design and run instructions.
- `docs/ranking_decision.md`: the ranking options.
- `scripts/prepare_data.py`, `scripts/run_setC_seeds.sh`, `scripts/run_faithfulness.py`.

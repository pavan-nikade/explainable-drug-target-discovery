# Write-up outline (item 6)

1. **Introduction.** Drug repurposing, the gap in explainable evidence, and the contribution: a leakage-controlled temporal evaluation with evidence paths.
2. **Data.** CTD releases (January–February 2026 reports; October 2026 report), therapeutic filter, record of report dates per file (`data/MANIFEST.json`).
3. **Method.** Random-walk embeddings on the earlier-release graph, pairs excluded from walks; Random Forest on drug and disease embeddings; minimum leaf size chosen on validation pairs.
4. **Evaluation design.** Temporal split: train and validate on earlier release, test on new associations. Negatives at 1:1, 1:10, 1:100. Degree baseline and popularity percentile. Warm and cold-start subsets.
5. **Results.** Five-seed means and spreads (`docs/results.md`). Node2Vec + RF against RGCN in three modes. Pathway-size sensitivity.
6. **Leakage and ablation findings.** Including training pairs in the graph raises RGCN AUROC by about 0.07 across seeds; a split-message variant keeps about half of that. Report as partial evidence.
7. **Explanations.** Evidence paths, the name and number checks, templated text, and the within-drug ranking.
8. **Literature check.** First-pass screen of the top ten predictions; status counts; limits of search-based verdicts.
9. **Limitations.** Single temporal split with 416 test pairs (roughly ±0.03 AUROC); cold-start share; popularity effects for hub compounds; GPU non-determinism; faithfulness not yet tested.
10. **Conclusion.** Evidence paths are useful for review. The model ranks new associations above chance and above popularity alone on average, but its top predictions need literature checks before any claim.

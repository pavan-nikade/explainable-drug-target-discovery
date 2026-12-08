"""The four explanation checks from the papers, as code.

1. Complete-explanation rate   share of predictions with at least one evidence path.
2. Literature sheet            export of top predictions for a human to verify.
3. Faithfulness                does removing the evidence nodes lower the score more
                               than removing random nodes? (Wilcoxon, as in KG-Bench)
4. Degree bias                 score with degree alone, reported next to the model.

Checks 1, 2 and 4 are deterministic. Check 3 needs a scoring function that accepts
a set of masked node IDs; the Node2Vec model provides one.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from scipy.stats import wilcoxon

from dtd.evidence.paths import EvidenceGraph, Path_


def complete_rate(pairs: Iterable[tuple[str, str]], graph: EvidenceGraph) -> float:
    """Share of (drug, disease) pairs with at least one connecting path."""
    pairs = list(pairs)
    if not pairs:
        return 0.0
    complete = sum(1 for d, x in pairs if graph.paths(d, x, max_paths=1))
    return complete / len(pairs)


def write_literature_sheet(rows: list[dict], graph: EvidenceGraph, out: Path) -> None:
    """One row per prediction. The verdict columns are left blank for a human to fill in."""
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["rank", "drug", "disease", "score", "within_drug_percentile",
              "degree_baseline_score", "degree_baseline_percentile",
              "direct_paths", "indirect_paths", "example_path",
              "literature_verdict", "source_url", "checked_by"]
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            paths = graph.paths(r["drug"], r["disease"], max_paths=10_000)
            w.writerow({
                "rank": r["rank"],
                "drug": graph.name(r["drug"]),
                "disease": graph.name(r["disease"]),
                "score": round(r["score"], 4),
                "within_drug_percentile": r.get("within_drug_percentile", ""),
                "degree_baseline_score": r.get("degree_baseline_score", ""),
                "degree_baseline_percentile": r.get("degree_baseline_percentile", ""),
                "direct_paths": sum(p.kind == "direct" for p in paths),
                "indirect_paths": sum(p.kind == "indirect" for p in paths),
                "example_path": paths[0].describe() if paths else "",
                "literature_verdict": "",
                "source_url": "",
                "checked_by": "",
            })


def faithfulness(
    score_with_mask: Callable[[set[str]], float],
    paths: list[Path_],
    *,
    n_random: int = 20,
    candidate_nodes: list[str] | None = None,
    seed: int = 13,
) -> dict:
    """Compare the score drop from masking evidence nodes against masking random nodes.

    score_with_mask(masked_ids) returns the model score with those node embeddings
    zeroed. The evidence nodes are the genes and pathways on the paths. Random
    controls are drawn from candidate_nodes (for example, all genes in the graph).
    """
    rng = np.random.default_rng(seed)
    evidence = {n for p in paths for n in p.ids[1:-1]}  # intermediate nodes only
    if not evidence or not candidate_nodes:
        return {"evidence_nodes": len(evidence), "evidence_drop": None, "random_drop": None}
    base = score_with_mask(set())
    evidence_drop = base - score_with_mask(evidence)
    pool = [c for c in candidate_nodes if c not in evidence]
    k = len(evidence)
    random_drops = []
    for _ in range(n_random):
        picks = set(rng.choice(pool, size=min(k, len(pool)), replace=False).tolist())
        random_drops.append(base - score_with_mask(picks))
    return {
        "evidence_nodes": k,
        "evidence_drop": round(float(evidence_drop), 4),
        "random_drop_mean": round(float(np.mean(random_drops)), 4),
        "random_drop_sd": round(float(np.std(random_drops)), 4),
    }


def faithfulness_test(evidence_drops: list[float], random_drops: list[float]) -> dict:
    """Paired Wilcoxon test across pairs: evidence drops vs random drops."""
    stat, p = wilcoxon(evidence_drops, random_drops, alternative="greater")
    return {"n_pairs": len(evidence_drops), "statistic": float(stat), "p_value": float(p)}

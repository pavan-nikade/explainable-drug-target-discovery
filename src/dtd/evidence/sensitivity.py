"""Explanation-level sensitivity to pathway size.

Three settings (see docs/pathway_sensitivity.md):
    A  baseline          all pathways, ranked by gene count (fewest first)
    B  downranking       all pathways kept; those above the 90th percentile ranked last
    C  filtering         pathways above the 95th percentile excluded from evidence

This measures how explanations change. It does not retrain the model, so the
prediction scores are the same under all three settings.
"""

from __future__ import annotations

import numpy as np

from dtd.evidence.paths import EvidenceGraph, Path_


def thresholds(sizes: dict[str, int]) -> tuple[float, float]:
    values = np.array(list(sizes.values()))
    return float(np.percentile(values, 90)), float(np.percentile(values, 95))


def select(paths: list[Path_], mode: str, sizes: dict[str, int], p90: float, p95: float) -> list[Path_]:
    """Return the evidence paths allowed under a setting, in display order."""
    indirect = [p for p in paths if p.kind == "indirect"]
    direct = [p for p in paths if p.kind == "direct"]
    if mode == "C":
        indirect = [p for p in indirect if sizes.get(p.ids[2], 0) <= p95]
    if mode == "B":
        indirect.sort(key=lambda p: (sizes.get(p.ids[2], 0) > p90, sizes.get(p.ids[2], 0), p.ids[2]))
    else:
        indirect.sort(key=lambda p: (sizes.get(p.ids[2], 0), p.ids[2]))
    return direct + indirect


def top_pathways(paths: list[Path_], mode: str, sizes, p90, p95, k: int = 3) -> list[str]:
    seen, out = set(), []
    for p in select(paths, mode, sizes, p90, p95):
        if p.kind != "indirect" or p.ids[2] in seen:
            continue
        seen.add(p.ids[2])
        out.append(p.ids[2])
        if len(out) == k:
            break
    return out


def compare(graph: EvidenceGraph, pairs: list[tuple[str, str]], k: int = 3) -> dict:
    """Stability of the top-k pathways across settings, over pairs that have indirect evidence."""
    p90, p95 = thresholds(graph.pathway_size)
    same_ab = same_ac = 0
    evaluated = 0
    lost_ac = 0
    for d, x in pairs:
        paths = graph.paths(d, x, max_paths=10_000)
        if not any(p.kind == "indirect" for p in paths):
            continue
        evaluated += 1
        a = top_pathways(paths, "A", graph.pathway_size, p90, p95, k)
        b = top_pathways(paths, "B", graph.pathway_size, p90, p95, k)
        c = top_pathways(paths, "C", graph.pathway_size, p90, p95, k)
        same_ab += a == b
        same_ac += a == c
        if not c:
            lost_ac += 1
    return {
        "pairs_with_indirect_evidence": evaluated,
        "p90_genes": p90,
        "p95_genes": p95,
        "top3_identical_A_vs_B": round(same_ab / max(evaluated, 1), 4),
        "top3_identical_A_vs_C": round(same_ac / max(evaluated, 1), 4),
        "pairs_with_no_evidence_left_under_C": lost_ac,
    }

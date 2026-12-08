"""Context for each prediction: its position among one drug's candidates, and the
degree-baseline score for the same pair.

Within-drug percentile: the share of that drug's candidate diseases scored below this
one. Scores are compared only within a drug, because across drugs the forest's
probabilities mostly track how well-connected each drug is.

Degree baseline: deg(drug) x deg(disease), counted the same way as in
dtd.eval.baselines, over the February graph plus February training and validation pairs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from dtd.eval.baselines import degree_scores
from dtd.models.final_model import Scorer


class DegreeContext:
    def __init__(self, feb_dir: Path, split_dir: Path):
        pairs = pd.concat([
            pd.read_csv(split_dir / "positives_train.csv", dtype=str),
            pd.read_csv(split_dir / "positives_val.csv", dtype=str),
        ])
        self.drug_deg, self.disease_deg = degree_scores(feb_dir, pairs)

    def score(self, drug_prefixed: str, disease_prefixed: str) -> float:
        d = self.drug_deg.get(drug_prefixed[2:], 0)
        x = self.disease_deg.get(disease_prefixed[2:], 0)
        return float(d * x)


def within_drug(scorer: Scorer, drug: str, degree: DegreeContext, top_k: int,
                exclude: set[str]) -> list[dict]:
    """Top candidates for one drug, with within-drug percentiles and the degree baseline."""
    candidates = [x for x in scorer.diseases if x not in exclude]
    scores = scorer.score(drug, candidates)
    base = np.array([degree.score(drug, x) for x in candidates])
    order = np.argsort(-scores)
    n = len(candidates)
    sorted_scores = np.sort(scores)
    sorted_base = np.sort(base)
    out = []
    for rank, i in enumerate(order[:top_k], start=1):
        out.append({
            "rank": rank,
            "drug_id": drug,
            "disease_id": candidates[i],
            "score": float(scores[i]),
            "within_drug_percentile": round(float(np.searchsorted(sorted_scores, scores[i], side="left")) / n, 4),
            "degree_baseline_score": base[i],
            "degree_baseline_percentile": round(float(np.searchsorted(sorted_base, base[i], side="left")) / n, 4),
        })
    return out

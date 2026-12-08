"""Degree baseline and ranking metrics for drug-disease link prediction.

Degree baseline: score(drug, disease) = deg(drug) * deg(disease), where degrees are
counted over the earlier-release graph (chemical-gene links, gene-disease and
disease-pathway links, and known drug-disease training pairs). Pairs involving an
unseen node score 0. This measures how far popularity alone explains the test set.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from dtd.split.release import read_ctd
from dtd.ingest.ctd import CHEM_GENE, GENE_DISEASE, DISEASE_PATHWAY, resolve_path


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    ranks = rankdata(scores)
    n_pos = labels.sum()
    n_neg = len(labels) - n_pos
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(-scores, kind="mergesort")
    y = labels[order]
    cum = np.cumsum(y)
    precision = cum / np.arange(1, len(y) + 1)
    return float((precision * y).sum() / y.sum())


def degree_scores(feb_dir: Path, train_pairs: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    cg = read_ctd(resolve_path(feb_dir, CHEM_GENE), CHEM_GENE, ("ChemicalID", "GeneID"))
    gd = read_ctd(resolve_path(feb_dir, GENE_DISEASE), GENE_DISEASE, ("GeneID", "DiseaseID"))
    dp = read_ctd(resolve_path(feb_dir, DISEASE_PATHWAY), DISEASE_PATHWAY, ("DiseaseID", "PathwayID"))
    drug_deg = pd.concat([cg.ChemicalID, train_pairs.drug]).value_counts()
    disease_deg = pd.concat([gd.DiseaseID, dp.DiseaseID, train_pairs.disease]).value_counts()
    return drug_deg, disease_deg


def evaluate(split_dir: Path, feb_dir: Path, neg_ratio: int) -> dict:
    train = pd.read_csv(split_dir / "positives_train.csv", dtype=str)
    val = pd.read_csv(split_dir / "positives_val.csv", dtype=str)
    test = pd.read_csv(split_dir / "positives_test.csv", dtype=str)
    negs = pd.read_csv(split_dir / f"negatives_test_r{neg_ratio}.csv", dtype=str)

    graph_pairs = pd.concat([train, val])  # earlier-release pairs, known at test time
    drug_deg, disease_deg = degree_scores(feb_dir, graph_pairs)

    pairs = pd.concat([test.assign(label=1), negs.assign(label=0)], ignore_index=True)
    d = pairs.drug.map(drug_deg).fillna(0).to_numpy(dtype=float)
    x = pairs.disease.map(disease_deg).fillna(0).to_numpy(dtype=float)
    scores = d * x
    labels = pairs.label.to_numpy()

    seen = pairs.drug.isin(drug_deg.index) & pairs.disease.isin(disease_deg.index)
    warm = seen.to_numpy()

    result = {
        "neg_ratio": neg_ratio,
        "n_pos": int(labels.sum()),
        "n_neg": int((labels == 0).sum()),
        "auroc": round(auroc(scores, labels), 4),
        "auprc": round(average_precision(scores, labels), 4),
        "warm_auroc": round(auroc(scores[warm], labels[warm]), 4) if labels[warm].sum() and (labels[warm] == 0).sum() else None,
    }
    return result


if __name__ == "__main__":
    import json
    split = Path("data/processed/release_split")
    feb = Path("data/raw_feb")
    out = [evaluate(split, feb, r) for r in (1, 10, 100)]
    (split / "degree_baseline.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

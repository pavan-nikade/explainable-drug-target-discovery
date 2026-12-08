"""Train and save the final Node2Vec + Random Forest model, and rank diseases for a drug.

Training uses all earlier-release therapeutic pairs (train + validation), since the
final model needs no held-out data. The October test pairs are never used here.
Walks exclude drug-disease edges, as in the evaluated model.

Artifacts (written to out_dir):
    model.joblib        Random Forest
    vectors.npy         node embeddings, rows aligned with names.json
    names.json          node names (D:/G:/X:/P: prefixed) in embedding order
    meta.json           settings and counts, for the report
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np

from dtd.graph.common import DISEASE, DRUG, Index, load_message_edges, read_pairs


def train_final(feb_dir: Path, split_dir: Path, out_dir: Path, *, seed: int = 13,
                dim: int = 64, num_walks: int = 5, walk_len: int = 30, window: int = 5,
                n_trees: int = 200, min_samples_leaf: int = 5,
                max_pathway_genes: int | None = None) -> dict:
    from gensim.models import Word2Vec
    from sklearn.ensemble import RandomForestClassifier

    from dtd.models.node2vec_rf import drop_large_pathways, random_walks
    from dtd.split.temporal import sample_negatives

    t0 = time.time()
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    rel = load_message_edges(feb_dir)
    if max_pathway_genes is not None:
        rel, _ = drop_large_pathways(rel, max_pathway_genes)
    train_d, train_x = read_pairs(split_dir / "positives_train.csv")
    val_d, val_x = read_pairs(split_dir / "positives_val.csv")
    feb_d = np.concatenate([train_d, val_d])
    feb_x = np.concatenate([train_x, val_x])

    all_names = [s for _, s, _ in rel] + [t for _, _, t in rel] + [feb_d, feb_x]
    index = Index(np.concatenate(all_names))
    n = len(index)

    src_parts, dst_parts = [], []
    for _, s, t in rel:
        si, ti = index.ids(s), index.ids(t)
        src_parts += [si, ti]
        dst_parts += [ti, si]
    src = np.concatenate(src_parts).astype(np.int64)
    dst = np.concatenate(dst_parts).astype(np.int64)

    walks = random_walks(src, dst, n, num_walks, walk_len, rng)
    names_list = index.names.tolist()
    sentences = [[names_list[i] for i in row] for row in walks]
    w2v = Word2Vec(sentences, vector_size=dim, window=window, min_count=1, sg=1,
                   negative=5, workers=1, epochs=1, seed=seed)
    wv = w2v.wv
    print(f"Embeddings done, {time.time() - t0:.1f}s")

    # Vectors aligned to the full index; nodes absent from the walks get zeros.
    vectors = np.zeros((n, dim), dtype=np.float32)
    keys = wv.key_to_index
    for i, name in enumerate(names_list):
        j = keys.get(name)
        if j is not None:
            vectors[i] = wv.vectors[j]

    known = set(zip(feb_d.tolist(), feb_x.tolist()))
    drug_universe = np.array([x for x in names_list if x.startswith(DRUG)], dtype=object)
    dis_universe = np.array([x for x in names_list if x.startswith(DISEASE)], dtype=object)
    neg = sample_negatives(drug_universe, dis_universe, known, len(feb_d), rng)
    neg_d = np.array([d for d, _ in neg], dtype=object)
    neg_x = np.array([x for _, x in neg], dtype=object)

    def feats(d_names, x_names):
        d_idx, x_idx = index.ids(d_names), index.ids(x_names)
        return np.hstack([vectors[d_idx], vectors[x_idx]])

    X = np.vstack([feats(feb_d, feb_x), feats(neg_d, neg_x)])
    y = np.concatenate([np.ones(len(feb_d)), np.zeros(len(neg))])
    clf = RandomForestClassifier(n_estimators=n_trees, min_samples_leaf=min_samples_leaf,
                                 random_state=seed, n_jobs=1)
    clf.fit(X, y)
    print(f"Forest fitted, {time.time() - t0:.1f}s")

    joblib.dump(clf, out_dir / "model.joblib")
    np.save(out_dir / "vectors.npy", vectors)
    (out_dir / "names.json").write_text(json.dumps(names_list))
    meta = {
        "seed": seed, "dim": dim, "num_walks": num_walks, "walk_len": walk_len,
        "window": window, "n_trees": n_trees, "min_samples_leaf": min_samples_leaf,
        "max_pathway_genes": max_pathway_genes,
        "training_positives": int(len(feb_d)), "training_negatives": int(len(neg)),
        "nodes": int(n), "directed_edges": int(len(src)),
        "excluded_from_training": "October test pairs and their negatives",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


class Scorer:
    """Load saved artifacts and rank diseases for a drug."""

    def __init__(self, artifact_dir: Path):
        self.clf = joblib.load(artifact_dir / "model.joblib")
        self.vectors = np.load(artifact_dir / "vectors.npy")
        self.names = json.loads((artifact_dir / "names.json").read_text())
        self.index = {name: i for i, name in enumerate(self.names)}
        self.diseases = [nm for nm in self.names if nm.startswith(DISEASE)]

    def score(self, drug_name: str, disease_names: list[str]) -> np.ndarray:
        if drug_name not in self.index:
            raise KeyError(f"{drug_name} has no node in the February graph, so it cannot be scored")
        d = self.index[drug_name]
        x = np.array([self.index[x] for x in disease_names])
        X = np.hstack([np.repeat(self.vectors[[d]], len(x), axis=0), self.vectors[x]])
        return self.clf.predict_proba(X)[:, 1]

    def rank(self, drug_name: str, top_k: int = 20, exclude: set[str] | None = None):
        exclude = exclude or set()
        candidates = [x for x in self.diseases if x not in exclude]
        scores = self.score(drug_name, candidates)
        order = np.argsort(-scores)[:top_k]
        return [(candidates[i], float(scores[i])) for i in order]


def main() -> None:
    p = argparse.ArgumentParser(description="Train the final Node2Vec + Random Forest model")
    p.add_argument("--feb", type=Path, default=Path("data/raw_feb"))
    p.add_argument("--split", type=Path, default=Path("data/processed/release_split"))
    p.add_argument("--out", type=Path, default=Path("artifacts/final"))
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--max-pathway-genes", type=int, default=None)
    a = p.parse_args()
    print(json.dumps(train_final(a.feb, a.split, a.out, seed=a.seed,
                                 max_pathway_genes=a.max_pathway_genes), indent=2))


if __name__ == "__main__":
    main()

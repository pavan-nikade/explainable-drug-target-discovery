"""Faithfulness test: refit the model with evidence nodes removed from the walk graph.

Protocol: docs/faithfulness_protocol.md. Each fit trains Node2Vec + Random Forest exactly as
the main model does, except that the named nodes lose all their edges before the walks.
"""

from __future__ import annotations

import numpy as np
from gensim.models import Word2Vec
from sklearn.ensemble import RandomForestClassifier

from dtd.graph.common import DISEASE, DRUG, Index, load_message_edges, read_pairs
from dtd.models.node2vec_rf import features, random_walks
from dtd.split.temporal import sample_negatives


def fit_and_score(feb_dir, split_dir, *, seed: int, exclude: set[str],
                  score_pairs: list[tuple[str, str]], dim: int = 64, num_walks: int = 5,
                  walk_len: int = 30, window: int = 5, n_trees: int = 200) -> np.ndarray:
    """Fit once with the given nodes removed and return the score of each (drug, disease) pair.

    exclude uses prefixed names (G:gene, P:pathway, D:drug, X:disease). Excluded nodes lose all
    their message edges; drug-disease pairs are never in the walk graph.
    """
    rng = np.random.default_rng(seed)
    rel = load_message_edges(feb_dir)
    if exclude:
        filtered = []
        for name, src, tgt in rel:
            keep = np.array([(a not in exclude) and (b not in exclude) for a, b in zip(src, tgt)], dtype=bool)
            filtered.append((name, src[keep], tgt[keep]))
        rel = filtered

    train_d, train_x = read_pairs(split_dir / "positives_train.csv")
    val_d, val_x = read_pairs(split_dir / "positives_val.csv")
    feb_d = np.concatenate([train_d, val_d])
    feb_x = np.concatenate([train_x, val_x])
    pair_d = np.array([d for d, _ in score_pairs], dtype=object)
    pair_x = np.array([x for _, x in score_pairs], dtype=object)

    index = Index(np.concatenate([s for _, s, _ in rel] + [t for _, _, t in rel]
                                 + [feb_d, feb_x, pair_d, pair_x]))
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

    known = set(zip(feb_d.tolist(), feb_x.tolist()))
    drug_u = np.array([x for x in names_list if x.startswith(DRUG)], dtype=object)
    dis_u = np.array([x for x in names_list if x.startswith(DISEASE)], dtype=object)
    neg = sample_negatives(drug_u, dis_u, known, len(train_d), rng)
    neg_d = np.array([d for d, _ in neg], dtype=object)
    neg_x = np.array([x for _, x in neg], dtype=object)

    X = np.vstack([features(train_d, train_x, wv, dim), features(neg_d, neg_x, wv, dim)])
    y = np.concatenate([np.ones(len(train_d)), np.zeros(len(neg))])
    clf = RandomForestClassifier(n_estimators=n_trees, random_state=seed, n_jobs=1)
    clf.fit(X, y)
    return clf.predict_proba(features(pair_d, pair_x, wv, dim))[:, 1]


def evidence_nodes(paths) -> tuple[set[str], set[str]]:
    """Genes and pathways that appear on a pair's evidence paths (prefixed names)."""
    genes = {f"G:{p.ids[1]}" for p in paths}
    pathways = {f"P:{p.ids[2]}" for p in paths if p.kind == "indirect"}
    return genes, pathways


def random_control(rng, gene_pool: list[str], pathway_pool: list[str], n_genes: int,
                   n_pathways: int) -> set[str]:
    """Random nodes of the same kinds and counts as the evidence set."""
    picks = set()
    if n_genes:
        picks |= set(rng.choice(gene_pool, size=n_genes, replace=False).tolist())
    if n_pathways:
        picks |= set(rng.choice(pathway_pool, size=n_pathways, replace=False).tolist())
    return picks

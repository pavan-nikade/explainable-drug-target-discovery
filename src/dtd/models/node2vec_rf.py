"""Node2Vec + Random Forest baseline on the release split (your original method).

Embeddings
    Node2Vec-style walks (p = q = 1, i.e. uniform walks) over the earlier-release
    graph, then skip-gram Word2Vec (gensim). Drug-disease pairs are excluded from
    the walk graph by default, for the same reason as in the RGCN run. The
    --include-train-pairs flag is the ablation.

Classifier
    Features: concat(embedding of drug, embedding of disease). Random Forest
    trained on training pairs (label 1) against random unknown pairs (label 0).
    Scored on the October test pairs at 1:1, 1:10 and 1:100 negatives.

Known simplifications, to state in the report
    - Walks are uniform (p = q = 1), so this is DeepWalk-style. Tuning p and q
      would be a separate experiment.
    - Multi-edges are kept, so repeated CTD rows weight their pair more.
    - One Word2Vec epoch, to keep CPU time manageable.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from gensim.models import Word2Vec
from sklearn.ensemble import RandomForestClassifier

from dtd.eval.baselines import auroc, average_precision
from dtd.graph.common import DISEASE, DRUG, Index, load_message_edges, read_pairs
from dtd.split.temporal import sample_negatives


def random_walks(src: np.ndarray, dst: np.ndarray, n: int, num_walks: int,
                 walk_len: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform random walks on a directed edge list (both directions already added).

    Vectorised over all start nodes at once, so it stays fast on a single CPU.
    A node with no outgoing edge stays where it is.
    """
    order = np.argsort(src, kind="stable")
    dst_sorted = dst[order]
    counts = np.bincount(src, minlength=n)
    indptr = np.zeros(n + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(counts)

    starts = np.tile(np.arange(n, dtype=np.int64), num_walks)
    walks = np.empty((len(starts), walk_len), dtype=np.int64)
    cur = starts
    walks[:, 0] = cur
    last = max(len(dst_sorted) - 1, 0)
    for t in range(1, walk_len):
        deg = counts[cur]
        pick = (rng.random(len(cur)) * np.maximum(deg, 1)).astype(np.int64)
        nxt_edge = np.minimum(indptr[cur] + pick, last)
        nxt = np.where(deg > 0, dst_sorted[nxt_edge], cur)
        walks[:, t] = nxt
        cur = nxt
    return walks


def drop_large_pathways(rel, max_genes: int):
    """Setting C: remove pathways with more than max_genes distinct genes from the graph.

    Applied to the gene-pathway and disease-pathway edges before the walks, so the
    embeddings are trained without those pathways. Returns a filtered copy of rel.
    """
    import pandas as pd
    gp = next(r for r in rel if r[0] == "gene-pathway")
    pairs = pd.DataFrame({"gene": gp[1], "pathway": gp[2]}).drop_duplicates()
    sizes = pairs.groupby("pathway").size()
    too_big = set(sizes.index[sizes > max_genes])
    out = []
    for name, src, tgt in rel:
        if name in ("gene-pathway", "disease-pathway"):
            keep = np.array([t not in too_big for t in tgt])
            out.append((name, src[keep], tgt[keep]))
        else:
            out.append((name, src, tgt))
    return out, len(too_big)


def embed_pairs(names: np.ndarray, wv, dim: int) -> np.ndarray:
    out = np.zeros((len(names), dim), dtype=np.float32)
    keys = wv.key_to_index
    for i, name in enumerate(names):
        j = keys.get(name)
        if j is not None:
            out[i] = wv.vectors[j]
    return out


def features(d_names, x_names, wv, dim) -> np.ndarray:
    return np.hstack([embed_pairs(d_names, wv, dim), embed_pairs(x_names, wv, dim)])


def run(
    feb_dir: Path,
    split_dir: Path,
    out_path: Path | None = None,
    *,
    dim: int = 64,
    num_walks: int = 5,
    walk_len: int = 30,
    window: int = 5,
    w2v_epochs: int = 1,
    n_trees: int = 200,
    seed: int = 13,
    include_train_pairs: bool = False,
    max_pathway_genes: int | None = None,
    ratios: tuple[int, ...] = (1, 10, 100),
) -> dict:
    t0 = time.time()
    rng = np.random.default_rng(seed)

    rel = load_message_edges(feb_dir)
    n_dropped_pathways = 0
    if max_pathway_genes is not None:
        rel, n_dropped_pathways = drop_large_pathways(rel, max_pathway_genes)
        print(f"Setting C: dropped {n_dropped_pathways} pathways above {max_pathway_genes} genes")
    train_d, train_x = read_pairs(split_dir / "positives_train.csv")
    val_d, val_x = read_pairs(split_dir / "positives_val.csv")
    test_d, test_x = read_pairs(split_dir / "positives_test.csv")
    eval_negs = {r: read_pairs(split_dir / f"negatives_test_r{r}.csv") for r in ratios}
    val_neg_d, val_neg_x = read_pairs(split_dir / "negatives_val_r1.csv")
    feb_d = np.concatenate([train_d, val_d])
    feb_x = np.concatenate([train_x, val_x])

    all_names = [s for _, s, _ in rel] + [t for _, _, t in rel]
    all_names += [feb_d, feb_x, test_d, test_x, val_neg_d, val_neg_x]
    for neg_d, neg_x in eval_negs.values():
        all_names += [neg_d, neg_x]
    index = Index(np.concatenate(all_names))
    n = len(index)

    src_parts, dst_parts = [], []
    for _, s, t in rel:
        si, ti = index.ids(s), index.ids(t)
        src_parts += [si, ti]
        dst_parts += [ti, si]
    if include_train_pairs:
        di, xi = index.ids(train_d), index.ids(train_x)
        src_parts += [di, xi]
        dst_parts += [xi, di]
    src = np.concatenate(src_parts).astype(np.int64)
    dst = np.concatenate(dst_parts).astype(np.int64)
    degree = np.bincount(src, minlength=n)
    print(f"Graph: {n} nodes, {len(src)} directed edges, setup {time.time() - t0:.1f}s")

    walks = random_walks(src, dst, n, num_walks, walk_len, rng)
    names = index.names.values.astype(str)
    names_list = index.names.tolist()  # shared Python strings keep memory low
    sentences = [[names_list[i] for i in row] for row in walks]
    print(f"Walks: {len(sentences)} x {walk_len}, {time.time() - t0:.1f}s")

    w2v = Word2Vec(sentences, vector_size=dim, window=window, min_count=1, sg=1,
                   negative=5, workers=1, epochs=w2v_epochs, seed=seed)
    wv = w2v.wv
    print(f"Word2Vec done, {time.time() - t0:.1f}s")

    # Training set: known positives vs random unknown pairs (earlier-release pairs excluded).
    known = set(zip(feb_d.tolist(), feb_x.tolist()))
    drug_universe = np.array([x for x in names if x.startswith(DRUG)], dtype=object)
    dis_universe = np.array([x for x in names if x.startswith(DISEASE)], dtype=object)
    n_pos = len(train_d)
    neg = sample_negatives(drug_universe, dis_universe, known, n_pos, rng)
    neg_d = np.array([d for d, _ in neg], dtype=object)
    neg_x = np.array([x for _, x in neg], dtype=object)

    X = np.vstack([features(train_d, train_x, wv, dim), features(neg_d, neg_x, wv, dim)])
    y = np.concatenate([np.ones(n_pos), np.zeros(len(neg))])
    clf = RandomForestClassifier(n_estimators=n_trees, random_state=seed, n_jobs=1)
    clf.fit(X, y)
    print(f"Random Forest fitted, {time.time() - t0:.1f}s")

    def proba(d_names, x_names):
        return clf.predict_proba(features(d_names, x_names, wv, dim))[:, 1]

    metrics = {}
    for r in ratios:
        nd, nx = eval_negs[r]
        d_all = np.concatenate([test_d, nd])
        x_all = np.concatenate([test_x, nx])
        yy = np.concatenate([np.ones(len(test_d)), np.zeros(len(nd))])
        s = proba(d_all, x_all)
        warm = np.concatenate([
            (degree[index.ids(test_d)] > 0) & (degree[index.ids(test_x)] > 0),
            (degree[index.ids(nd)] > 0) & (degree[index.ids(nx)] > 0),
        ])
        metrics[f"r{r}"] = {
            "n_pos": int(yy.sum()),
            "n_neg": int((yy == 0).sum()),
            "auroc": round(auroc(s, yy), 4),
            "auprc": round(average_precision(s, yy), 4),
            "warm_auroc": round(auroc(s[warm], yy[warm]), 4)
            if yy[warm].sum() and (yy[warm] == 0).sum() else None,
        }
        print(f"test r{r}: {metrics[f'r{r}']}")

    result = {
        "model": "Node2Vec (uniform walks) + Random Forest",
        "config": {
            "dim": dim, "num_walks": num_walks, "walk_len": walk_len, "window": window,
            "w2v_epochs": w2v_epochs, "n_trees": n_trees, "seed": seed,
            "include_train_pairs": include_train_pairs,
            "max_pathway_genes": max_pathway_genes,
            "pathways_dropped": n_dropped_pathways,
        },
        "test": metrics,
        "seconds": round(time.time() - t0, 1),
    }
    baseline = split_dir / "degree_baseline.json"
    if baseline.exists():
        result["degree_baseline"] = json.loads(baseline.read_text())
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Node2Vec + Random Forest baseline")
    p.add_argument("--feb", type=Path, default=Path("data/raw_feb"))
    p.add_argument("--split", type=Path, default=Path("data/processed/release_split"))
    p.add_argument("--out", type=Path, default=Path("results/node2vec_rf.json"))
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--include-train-pairs", action="store_true")
    p.add_argument("--max-pathway-genes", type=int, default=None,
                   help="Setting C: drop pathways with more genes than this (e.g. 200 ~ 95th percentile).")
    a = p.parse_args()
    result = run(a.feb, a.split, a.out, seed=a.seed, include_train_pairs=a.include_train_pairs,
                 max_pathway_genes=a.max_pathway_genes)
    print(json.dumps(result["test"], indent=2))


if __name__ == "__main__":
    main()

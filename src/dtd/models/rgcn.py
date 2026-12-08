"""RGCN link prediction for drug -> disease, in plain PyTorch.

Model
    Node embeddings (no node features) -> two RGCN layers over typed relations
    -> DistMult decoder: score(drug, disease) = sum(h_d * r * h_x).

Message-passing graph (earlier release only)
    drug-gene, gene-disease, gene-pathway, disease-pathway, each with its reverse.
    Drug-disease pairs are NOT in the graph by default. They are the labels, and
    a test pair is never in the graph, so including training pairs would let the
    model memorise its training answers. Use --include-train-pairs only as an
    ablation, to measure how much that inflates the score.

Training
    Positives: earlier-release training pairs (train split).
    Negatives: fresh random drug-disease pairs each batch, excluding every
    earlier-release pair (train + val). Test-release positives are never used.
    Early stopping on validation average precision at 1:1 negatives.

Memory
    Full-batch message passing with sparse matrices: about 8 million non-zeros
    for the full graph, which fits in 4 GB at dim 64. Use --dim 32 if needed.

Usage
    python -m dtd.models.rgcn --feb data/raw_feb \
        --split data/processed/release_split --out results/rgcn.json
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dtd.eval.baselines import auroc, average_precision
from dtd.graph.common import DISEASE, DRUG, Index, load_message_edges, read_pairs




# ---------------------------------------------------------------- data

# ---------------------------------------------------------------- graph

def build_adjacency(rel_edges, n_nodes: int, device: torch.device) -> list[torch.Tensor]:
    """One row-normalised sparse matrix per typed relation (target x source).

    Each entry is 1 / in-degree of the target within that relation, so messages
    are averaged rather than summed. Duplicate (source, target) pairs are removed.
    """
    adjs = []
    for src, tgt in rel_edges:
        if len(src) == 0:
            adjs.append(None)  # relation slot kept, no edges
            continue
        pairs = np.unique(np.stack([tgt, src], axis=1), axis=0)
        t, s = pairs[:, 0], pairs[:, 1]
        deg = np.bincount(t, minlength=n_nodes).astype(np.float32)
        vals = 1.0 / deg[t]
        idx = torch.tensor(np.stack([t, s]), dtype=torch.long)
        A = torch.sparse_coo_tensor(idx, torch.tensor(vals), (n_nodes, n_nodes))
        adjs.append(A.coalesce().to(device))
    return adjs


def directed_relations(base_pairs, dd_src, dd_tgt):
    """Base relations plus the drug-disease slot, each with its reverse (always 10 slots).

    base_pairs: list of (source_idx, target_idx) arrays for the four base relations.
    dd_src, dd_tgt: drug and disease indices used as message edges (may be empty).
    """
    out = []
    for s, t in base_pairs:
        out += [(s, t), (t, s)]
    out += [(dd_src, dd_tgt), (dd_tgt, dd_src)]
    return out


N_RELATIONS = 10

# ---------------------------------------------------------------- model

class RGCNLayer(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, n_rel: int):
        super().__init__()
        self.W = nn.Parameter(torch.empty(n_rel, dim_in, dim_out))
        for r in range(n_rel):
            nn.init.xavier_uniform_(self.W.data[r])
        self.self_loop = nn.Linear(dim_in, dim_out, bias=False)
        self.bias = nn.Parameter(torch.zeros(dim_out))

    def forward(self, h: torch.Tensor, adjs: list[torch.Tensor]) -> torch.Tensor:
        out = self.self_loop(h) + self.bias
        for r, A in enumerate(adjs):
            if A is not None:
                out = out + torch.sparse.mm(A, h @ self.W[r])
        return out


class RGCN(nn.Module):
    def __init__(self, n_nodes: int, n_rel: int, dim: int, n_layers: int, dropout: float):
        super().__init__()
        self.emb = nn.Embedding(n_nodes, dim)
        nn.init.normal_(self.emb.weight, std=0.1)
        self.layers = nn.ModuleList(RGCNLayer(dim, dim, n_rel) for _ in range(n_layers))
        self.dropout = dropout
        self.relation = nn.Parameter(torch.ones(dim))  # DistMult vector for "treats"

    def encode(self, adjs: list[torch.Tensor]) -> torch.Tensor:
        h = self.emb.weight
        for i, layer in enumerate(self.layers):
            h = layer(h, adjs)
            if i < len(self.layers) - 1:
                h = F.dropout(F.relu(h), self.dropout, self.training)
        return h

    def score(self, h: torch.Tensor, d: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return (h[d] * self.relation * h[x]).sum(-1)


# ---------------------------------------------------------------- training

def sample_negatives(n, drug_pool, dis_pool, known_keys, n_nodes, device):
    """Random drug-disease pairs that are not known earlier-release positives."""
    out_d, out_x, got = [], [], 0
    for _ in range(50):
        if got >= n:
            break
        k = n - got
        d = drug_pool[torch.randint(len(drug_pool), (k,), device=device)]
        x = dis_pool[torch.randint(len(dis_pool), (k,), device=device)]
        keep = ~torch.isin(d * n_nodes + x, known_keys)
        out_d.append(d[keep])
        out_x.append(x[keep])
        got += int(keep.sum())
    if got < n:
        raise RuntimeError("Could not sample enough negatives; candidate pool too small")
    return torch.cat(out_d)[:n], torch.cat(out_x)[:n]


@torch.no_grad()
def score_pairs(model, h, d_names, x_names, index: Index, device) -> np.ndarray:
    d = torch.tensor(index.ids(d_names), dtype=torch.long, device=device)
    x = torch.tensor(index.ids(x_names), dtype=torch.long, device=device)
    return torch.sigmoid(model.score(h, d, x)).cpu().numpy()


def run(
    feb_dir: Path,
    split_dir: Path,
    out_path: Path | None = None,
    *,
    dim: int = 64,
    layers: int = 2,
    dropout: float = 0.2,
    lr: float = 0.01,
    weight_decay: float = 0.0,
    epochs: int = 200,
    patience: int = 15,
    batch: int = 2048,
    seed: int = 13,
    device: str | None = None,
    include_train_pairs: bool = False,
    message_mode: str = "none",
    ratios: tuple[int, ...] = (1, 10, 100),
) -> dict:
    """message_mode:
        "none"   drug-disease pairs are not message edges (main result).
        "all"    all training pairs are message edges and supervision (ablation, shortcut risk).
        "halves" training pairs split in two. Each half is supervised using the other
                 half as message edges, so no pair is used as its own evidence.
    """
    if include_train_pairs and message_mode == "none":
        message_mode = "all"
    if message_mode not in ("none", "all", "halves"):
        raise ValueError(f"unknown message_mode {message_mode!r}")
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if dev.type == "cuda":
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("Using CPU")

    t0 = time.time()
    rel = load_message_edges(feb_dir)
    train_d, train_x = read_pairs(split_dir / "positives_train.csv")
    val_d, val_x = read_pairs(split_dir / "positives_val.csv")
    feb_d = np.concatenate([train_d, val_d])
    feb_x = np.concatenate([train_x, val_x])

    # Node index covers every name the model can see, including test-only nodes.
    test_d, test_x = read_pairs(split_dir / "positives_test.csv")
    eval_negs = {r: read_pairs(split_dir / f"negatives_test_r{r}.csv") for r in ratios}
    val_neg_d, val_neg_x = read_pairs(split_dir / "negatives_val_r1.csv")

    # Every name that is ever scored must be in the index, or get_indexer returns -1
    # and the wrong embedding would be read silently.
    all_names = [s for _, s, _ in rel] + [t for _, _, t in rel]
    all_names += [feb_d, feb_x, test_d, test_x, val_neg_d, val_neg_x]
    for neg_d, neg_x in eval_negs.values():
        all_names += [neg_d, neg_x]
    index = Index(np.concatenate(all_names))
    n = len(index)

    base_pairs = [(index.ids(src), index.ids(tgt)) for _, src, tgt in rel]
    tr_d_idx = index.ids(train_d)
    tr_x_idx = index.ids(train_x)
    empty = np.zeros(0, dtype=np.int64)

    if message_mode == "none":
        train_sets = [np.arange(len(tr_d_idx))]
        train_adjs = [build_adjacency(directed_relations(base_pairs, empty, empty), n, dev)]
        eval_rel = directed_relations(base_pairs, empty, empty)
    elif message_mode == "all":
        train_sets = [np.arange(len(tr_d_idx))]
        train_adjs = [build_adjacency(directed_relations(base_pairs, tr_d_idx, tr_x_idx), n, dev)]
        eval_rel = directed_relations(base_pairs, tr_d_idx, tr_x_idx)
    else:  # halves
        perm = np.random.default_rng(seed).permutation(len(tr_d_idx))
        half = len(perm) // 2
        folds = [perm[:half], perm[half:]]
        train_sets = folds  # fold f is supervised ...
        train_adjs = [  # ... using the other fold as message edges
            build_adjacency(directed_relations(base_pairs, tr_d_idx[folds[1 - f]],
                                               tr_x_idx[folds[1 - f]]), n, dev)
            for f in (0, 1)
        ]
        eval_rel = directed_relations(base_pairs, tr_d_idx, tr_x_idx)
    eval_adjs = build_adjacency(eval_rel, n, dev)

    # Node degree in the evaluation graph (for the warm / cold-start split).
    all_src = np.concatenate([s_ for s_, _ in eval_rel])
    degree = np.bincount(all_src, minlength=n)

    drug_pool = torch.tensor(np.flatnonzero(np.asarray(index.names.str.startswith(DRUG), dtype=bool)),
                             dtype=torch.long, device=dev)
    dis_pool = torch.tensor(np.flatnonzero(np.asarray(index.names.str.startswith(DISEASE), dtype=bool)),
                            dtype=torch.long, device=dev)
    known = index.ids(feb_d) * n + index.ids(feb_x)
    known_keys = torch.tensor(np.unique(known), dtype=torch.long, device=dev)

    tr_d = torch.tensor(tr_d_idx, dtype=torch.long, device=dev)
    tr_x = torch.tensor(tr_x_idx, dtype=torch.long, device=dev)
    sup_sets = [torch.tensor(ix, dtype=torch.long, device=dev) for ix in train_sets]
    eval_d = np.concatenate([val_d, val_neg_d])
    eval_x = np.concatenate([val_x, val_neg_x])
    eval_y = np.concatenate([np.ones(len(val_d)), np.zeros(len(val_neg_d))])

    model = RGCN(n, N_RELATIONS, dim, layers, dropout).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    print(f"Nodes {n}, mode {message_mode}, train positives {len(tr_d)}, "
          f"setup {time.time() - t0:.1f}s")

    best = {"ap": -1.0, "epoch": -1, "state": None}
    bad = 0
    for epoch in range(1, epochs + 1):
        model.train()
        total, count = 0.0, 0
        for f, sup in enumerate(sup_sets):
            adjs_f = train_adjs[f]
            perm = sup[torch.randperm(len(sup), device=dev)]
            for start in range(0, len(perm), batch):
                idx = perm[start:start + batch]
                pd_, px_ = tr_d[idx], tr_x[idx]
                nd, nx = sample_negatives(len(idx), drug_pool, dis_pool, known_keys, n, dev)
                h = model.encode(adjs_f)
                logits = torch.cat([model.score(h, pd_, px_), model.score(h, nd, nx)])
                labels = torch.cat([torch.ones(len(idx), device=dev), torch.zeros(len(nd), device=dev)])
                loss = F.binary_cross_entropy_with_logits(logits, labels)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss) * len(idx)
                count += len(idx)

        model.eval()
        with torch.no_grad():
            h = model.encode(eval_adjs)
        scores = score_pairs(model, h, eval_d, eval_x, index, dev)
        ap = average_precision(scores, eval_y)
        print(f"epoch {epoch:3d}  loss {total / count:.4f}  val AP {ap:.4f}")
        if ap > best["ap"]:
            best = {"ap": ap, "epoch": epoch,
                    "state": copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                print(f"Early stop at epoch {epoch}; best epoch {best['epoch']}")
                break

    model.load_state_dict(best["state"])
    model.to(dev).eval()
    with torch.no_grad():
        h = model.encode(eval_adjs)

    metrics = {}
    for r in ratios:
        neg_d, neg_x = eval_negs[r]
        d_all = np.concatenate([test_d, neg_d])
        x_all = np.concatenate([test_x, neg_x])
        y = np.concatenate([np.ones(len(test_d)), np.zeros(len(neg_d))])
        s = score_pairs(model, h, d_all, x_all, index, dev)
        warm = np.concatenate([
            (degree[index.ids(test_d)] > 0) & (degree[index.ids(test_x)] > 0),
            (degree[index.ids(neg_d)] > 0) & (degree[index.ids(neg_x)] > 0),
        ])
        metrics[f"r{r}"] = {
            "n_pos": int(y.sum()),
            "n_neg": int((y == 0).sum()),
            "auroc": round(auroc(s, y), 4),
            "auprc": round(average_precision(s, y), 4),
            "warm_auroc": round(auroc(s[warm], y[warm]), 4)
            if y[warm].sum() and (y[warm] == 0).sum() else None,
        }
        print(f"test r{r}: {metrics[f'r{r}']}")

    result = {
        "model": "RGCN (plain PyTorch, DistMult decoder)",
        "config": {
            "dim": dim, "layers": layers, "dropout": dropout, "lr": lr,
            "weight_decay": weight_decay, "batch": batch, "epochs_max": epochs,
            "patience": patience, "seed": seed, "device": str(dev),
            "message_mode": message_mode,
        },
        "best_epoch": best["epoch"],
        "val_ap": round(best["ap"], 4),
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
    p = argparse.ArgumentParser(description="RGCN drug-disease link prediction")
    p.add_argument("--feb", type=Path, default=Path("data/raw_feb"))
    p.add_argument("--split", type=Path, default=Path("data/processed/release_split"))
    p.add_argument("--out", type=Path, default=Path("results/rgcn.json"))
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--device", default=None)
    p.add_argument("--message-mode", choices=["none", "all", "halves"], default="none",
                   help="none: main result. all: ablation (shortcut risk). "
                        "halves: split training pairs, each half supervised using the other as messages.")
    p.add_argument("--include-train-pairs", action="store_true",
                   help="Same as --message-mode all (kept for compatibility).")
    a = p.parse_args()
    result = run(
        a.feb, a.split, a.out, dim=a.dim, layers=a.layers, dropout=a.dropout, lr=a.lr,
        weight_decay=a.weight_decay, epochs=a.epochs, patience=a.patience, batch=a.batch,
        seed=a.seed, device=a.device, include_train_pairs=a.include_train_pairs,
        message_mode=a.message_mode,
    )
    print(json.dumps(result["test"], indent=2))
    print(f"Saved to {a.out}")


if __name__ == "__main__":
    main()

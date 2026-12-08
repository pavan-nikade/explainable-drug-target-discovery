"""Run the faithfulness protocol (docs/faithfulness_protocol.md).

Usage (from the project root):
    python scripts/run_faithfulness.py --k 10 --r 5 --workers 4

Every fit is CPU work (random walks, Word2Vec, Random Forest). The GPU is not used.
Fits are independent, so they run in parallel processes; each fit stays single-threaded,
so results match a serial run. Use --workers equal to the number of fits your RAM allows
(each fit needs about 2 GB). Results are saved after every fit, and re-running resumes.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from dtd.evidence.faithfulness import evidence_nodes, fit_and_score, random_control
from dtd.evidence.paths import EvidenceGraph


def _fit(task):
    key, seed, exclude, feb, split, score_pairs = task
    scores = fit_and_score(feb, split, seed=seed, exclude=exclude, score_pairs=score_pairs)
    return key, scores.tolist()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feb", type=Path, default=Path("data/raw_feb"))
    ap.add_argument("--split", type=Path, default=Path("data/processed/release_split"))
    ap.add_argument("--out", type=Path, default=Path("results/faithfulness.json"))
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--r", type=int, default=5)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()

    graph = EvidenceGraph.from_release(a.feb)
    test = pd.read_csv(a.split / "positives_test.csv", dtype=str)
    rng = np.random.default_rng(a.seed)

    eligible = []
    for d, x in zip(test.drug, test.disease):
        paths = graph.paths(d, x, max_paths=10_000)
        if any(p.kind == "indirect" for p in paths):
            eligible.append((d, x, paths))
    pick = rng.choice(len(eligible), size=min(a.k, len(eligible)), replace=False)
    pairs = [eligible[i] for i in sorted(pick)]
    score_pairs = [(d, x) for d, x, _ in pairs]

    gene_ids = set(graph.gene_pathways) | set(graph.gene_diseases) | {g for gs in graph.drug_genes.values() for g in gs}
    pathway_ids = {pw for pws in graph.gene_pathways.values() for pw in pws} | \
                  {pw for pws in graph.disease_pathways.values() for pw in pws}
    all_genes = sorted(f"G:{g}" for g in gene_ids)
    all_pathways = sorted(f"P:{p}" for p in pathway_ids)

    # Every fit is planned up front, with its exclusion set and controls fixed by the seed.
    tasks = {"baseline_seed13": (a.seed, set()), "baseline_seed21": (21, set())}
    controls = {}
    for i, (d, x, paths) in enumerate(pairs):
        genes, pathways = evidence_nodes(paths)
        tasks[f"pair{i}_evidence"] = (a.seed, genes | pathways)
        controls[i] = []
        for r in range(a.r):
            ctrl = random_control(rng, [g for g in all_genes if g not in genes],
                                  [p for p in all_pathways if p not in pathways],
                                  len(genes), len(pathways))
            tasks[f"pair{i}_random{r}"] = (a.seed, ctrl)
            controls[i].append(f"pair{i}_random{r}")

    state = json.loads(a.out.read_text()) if a.out.exists() else {"fits": {}}
    pending = [(k, s, e, str(a.feb), str(a.split), score_pairs) for k, (s, e) in tasks.items()
               if k not in state["fits"]]
    print(f"{len(tasks)} fits planned, {len(pending)} still to run, {a.workers} worker(s)", flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = [pool.submit(_fit, t) for t in pending]
        for n, fut in enumerate(as_completed(futures), start=1):
            key, scores = fut.result()
            state["fits"][key] = scores
            a.out.write_text(json.dumps(state, indent=2))
            print(f"[{n}/{len(pending)}] done {key}", flush=True)

    base = np.array(state["fits"]["baseline_seed13"])
    noise = np.array(state["fits"]["baseline_seed21"])
    evidence_drops, random_means, per_pair = [], [], []
    for i, (d, x, _) in enumerate(pairs):
        ev = float(base[i] - np.array(state["fits"][f"pair{i}_evidence"])[i])
        rnd = [float(base[i] - np.array(state["fits"][k])[i]) for k in controls[i]]
        evidence_drops.append(ev)
        random_means.append(float(np.mean(rnd)))
        per_pair.append({"drug": d, "disease": x, "base": float(base[i]), "evidence_drop": ev,
                         "random_drops": rnd, "noise_seed21_minus_base": float(noise[i] - base[i])})

    stat, p = wilcoxon(evidence_drops, random_means, alternative="greater") if len(pairs) > 1 else (None, None)
    summary = {
        "pairs": len(pairs), "random_controls_per_pair": a.r,
        "mean_evidence_drop": round(float(np.mean(evidence_drops)), 5),
        "mean_random_drop": round(float(np.mean(random_means)), 5),
        "noise_floor_mean_abs": round(float(np.mean(np.abs(noise - base))), 5),
        "wilcoxon_statistic": None if stat is None else float(stat),
        "wilcoxon_p_one_sided": None if p is None else float(p),
        "per_pair": per_pair,
    }
    state["summary"] = summary
    a.out.write_text(json.dumps(state, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_pair"}, indent=2))


if __name__ == "__main__":
    main()

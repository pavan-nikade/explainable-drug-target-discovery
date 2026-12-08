"""Leakage-safe temporal split for drug -> disease link prediction.

Time proxy
    CTD files carry no release dates, so each association is dated by its
    earliest supporting PubMed ID. PubMed IDs grow roughly with time, so
    "first supported by a paper with ID >= T" approximates "first known after T".
    This is an approximation, not a true release date. Cut-offs are parameters
    and must be checked against a PMID-to-year table before reporting.

Splits (drug -> disease positives)
    train: first PMID <  T_TRAIN_END
    val:   T_TRAIN_END <= first PMID < T_VAL_END
    test:  first PMID >= T_VAL_END

Message-passing graph per evaluation stage
    val stage:  every edge dated before T_TRAIN_END
    test stage: every edge dated before T_VAL_END (train + val)
    Test and val positives are never present in the graph used to score them.
    Edges with no PubMed ID (pathway memberships) carry no date and are always
    included. This is a known limitation and is reported in the summary.

Negatives
    Sampled uniformly from drug-disease pairs with no positive association at
    any time, among the drugs and diseases in the drug-disease table. Negatives
    are drawn once at the largest ratio and subsampled for smaller ratios.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from dtd.ingest.ctd import (
    CHEM_DISEASE,
    CHEM_GENE,
    DISEASE_PATHWAY,
    GENE_DISEASE,
    GENE_PATHWAY,
    iter_rows,
    resolve_path,
)

# Approximate cut-offs (PubMed IDs). Verify against a PMID-year table before use.
T_TRAIN_END = 33_000_000
T_VAL_END = 35_000_000
NEG_RATIOS = (1, 10, 100)


@dataclass
class Tables:
    chem_disease: pd.DataFrame  # drug, disease, first_pmid
    chem_gene: pd.DataFrame     # drug, gene, first_pmid
    gene_disease: pd.DataFrame  # gene, disease, first_pmid
    gene_pathway: pd.DataFrame  # gene, pathway (undated)
    disease_pathway: pd.DataFrame  # disease, pathway (undated)


def _first_pmid(value: str) -> float:
    ids = [int(x) for x in value.split("|") if x.strip().isdigit()]
    return float(min(ids)) if ids else float("nan")


def _load(path: Path, spec, columns: dict[str, str], dated: bool) -> pd.DataFrame:
    records = []
    for row in iter_rows(path, spec):
        rec = {out: row[src].strip() for out, src in columns.items()}
        if dated:
            rec["first_pmid"] = _first_pmid(row.get("PubMedIDs", ""))
        records.append(rec)
    return pd.DataFrame.from_records(records)


def _explode_ids(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Some CTD gene IDs hold several IDs separated by '|'. Split them into rows."""
    return df.assign(**{col: df[col].str.split("|")}).explode(col)


def load_tables(raw_dir: Path) -> Tables:
    cd = _load(resolve_path(raw_dir, CHEM_DISEASE), CHEM_DISEASE,
               {"drug": "ChemicalID", "disease": "DiseaseID"}, dated=True)
    cg = _load(resolve_path(raw_dir, CHEM_GENE), CHEM_GENE,
               {"drug": "ChemicalID", "gene": "GeneID"}, dated=True)
    cg = _explode_ids(cg, "gene")
    gd = _load(resolve_path(raw_dir, GENE_DISEASE), GENE_DISEASE,
               {"gene": "GeneID", "disease": "DiseaseID"}, dated=True)
    gd = _explode_ids(gd, "gene")
    gp = _load(resolve_path(raw_dir, GENE_PATHWAY), GENE_PATHWAY,
               {"gene": "GeneID", "pathway": "PathwayID"}, dated=False)
    gp = _explode_ids(gp, "gene")
    dp = _load(resolve_path(raw_dir, DISEASE_PATHWAY), DISEASE_PATHWAY,
               {"disease": "DiseaseID", "pathway": "PathwayID"}, dated=False)
    return Tables(cd, cg, gd, gp, dp)


def _prefix(df: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    out = df.copy()
    for col, prefix in mapping.items():
        out[col] = prefix + out[col].astype(str)
    return out


def pair_first_pmid(t: Tables) -> pd.DataFrame:
    """Earliest PubMed ID per drug-disease pair.

    Dating at pair level matters: one pair can appear in several CTD rows with
    different PubMed IDs. Using row-level dates would let a post-cut-off row
    leak into a graph that should only contain earlier evidence.
    """
    return (
        t.chem_disease.dropna(subset=["first_pmid"])
        .groupby(["drug", "disease"], as_index=False)["first_pmid"].min()
    )


def build_edges(t: Tables) -> pd.DataFrame:
    """One edge table with a relation label and a first_pmid date (NaN = undated)."""
    dd = pair_first_pmid(t)
    parts = [
        _prefix(dd, {"drug": "drug:", "disease": "disease:"})
        .assign(relation="drug-disease")
        .rename(columns={"drug": "src", "disease": "dst"}),
        _prefix(t.chem_gene, {"drug": "drug:", "gene": "gene:"})
        .assign(relation="drug-gene")
        .rename(columns={"drug": "src", "gene": "dst"}),
        _prefix(t.gene_disease, {"gene": "gene:", "disease": "disease:"})
        .assign(relation="gene-disease")
        .rename(columns={"gene": "src", "disease": "dst"}),
        _prefix(t.gene_pathway, {"gene": "gene:", "pathway": "pathway:"})
        .assign(relation="gene-pathway", first_pmid=np.nan)
        .rename(columns={"gene": "src", "pathway": "dst"}),
        _prefix(t.disease_pathway, {"disease": "disease:", "pathway": "pathway:"})
        .assign(relation="disease-pathway", first_pmid=np.nan)
        .rename(columns={"disease": "src", "pathway": "dst"}),
    ]
    edges = pd.concat(parts, ignore_index=True)[["src", "dst", "relation", "first_pmid"]]
    return edges.drop_duplicates(subset=["src", "dst", "relation"], keep="first")


def label_pairs(t: Tables, train_end: int, val_end: int) -> pd.DataFrame:
    """Unique drug-disease pairs with their earliest PubMed ID and split label."""
    pairs = pair_first_pmid(t)
    pairs["split"] = np.select(
        [pairs.first_pmid < train_end, pairs.first_pmid < val_end],
        ["train", "val"],
        default="test",
    )
    return pairs


def sample_negatives(
    universe_drugs: np.ndarray,
    universe_diseases: np.ndarray,
    known: set[tuple[str, str]],
    n: int,
    rng: np.random.Generator,
) -> list[tuple[str, str]]:
    """Draw n distinct pairs that are not known positives at any time."""
    pool = len(universe_drugs) * len(universe_diseases) - len(known)
    if n > pool:
        raise ValueError(f"Requested {n} negatives but only {pool} candidate pairs exist")
    chosen: set[tuple[str, str]] = set()
    while len(chosen) < n:
        need = n - len(chosen)
        d = rng.choice(universe_drugs, size=need * 2)
        x = rng.choice(universe_diseases, size=need * 2)
        for pair in zip(d.tolist(), x.tolist()):
            if pair not in known and pair not in chosen:
                chosen.add(pair)
                if len(chosen) == n:
                    break
    return sorted(chosen)


def build_split(
    raw_dir: Path,
    out_dir: Path,
    seed: int = 13,
    train_end: int = T_TRAIN_END,
    val_end: int = T_VAL_END,
    neg_ratios: tuple[int, ...] = NEG_RATIOS,
) -> dict:
    rng = np.random.default_rng(seed)
    t = load_tables(raw_dir)
    edges = build_edges(t)
    pairs = label_pairs(t, train_end, val_end)
    out_dir.mkdir(parents=True, exist_ok=True)

    universe_drugs = t.chem_disease["drug"].dropna().unique()
    universe_diseases = t.chem_disease["disease"].dropna().unique()
    known = set(zip(pairs["drug"], pairs["disease"]))
    report: dict = {
        "cutoffs": {"train_end_pmid": train_end, "val_end_pmid": val_end},
        "undated_chem_disease_rows": int(t.chem_disease["first_pmid"].isna().sum()),
        "positives": {}, "negatives": {}, "cold_start": {}, "graph_stages": {},
    }

    for split in ("train", "val", "test"):
        pos = pairs[pairs.split == split][["drug", "disease", "first_pmid"]]
        pos.to_csv(out_dir / f"positives_{split}.csv", index=False)
        report["positives"][split] = {
            "pairs": len(pos),
            "drugs": int(pos.drug.nunique()),
            "diseases": int(pos.disease.nunique()),
        }

    # Negatives: draw the largest ratio once per split, then subsample.
    max_ratio = max(neg_ratios)
    for split in ("train", "val", "test"):
        n_pos = report["positives"][split]["pairs"]
        if n_pos == 0:
            continue
        negs = sample_negatives(universe_drugs, universe_diseases, known,
                                n_pos * max_ratio, rng)
        negs_df = pd.DataFrame(negs, columns=["drug", "disease"])
        for ratio in neg_ratios:
            k = n_pos * ratio
            part = negs_df.iloc[rng.permutation(len(negs_df))[:k]] if ratio < max_ratio else negs_df
            part.to_csv(out_dir / f"negatives_{split}_r{ratio}.csv", index=False)
        report["negatives"][split] = {f"r{r}": n_pos * r for r in neg_ratios}

    # Cold start: test drugs/diseases unseen in the graph used to score them.
    stages = {
        "val": edges[edges.first_pmid.isna() | (edges.first_pmid < train_end)],
        "test": edges[edges.first_pmid.isna() | (edges.first_pmid < val_end)],
    }
    for name, stage in stages.items():
        stage_nodes = set(stage.src) | set(stage.dst)
        report["graph_stages"][name] = {
            "edges": len(stage),
            "nodes": len(stage_nodes),
            "undated_edges": int(stage.first_pmid.isna().sum()),
        }
    for split, stage_name in (("val", "val"), ("test", "test")):
        pos = pairs[pairs.split == split]
        stage_nodes = set(stages[stage_name].src) | set(stages[stage_name].dst)
        d_unseen = pos.drug.map(lambda d: f"drug:{d}" not in stage_nodes)
        x_unseen = pos.disease.map(lambda x: f"disease:{x}" not in stage_nodes)
        report["cold_start"][split] = {
            "pairs_with_unseen_drug": int(d_unseen.sum()),
            "pairs_with_unseen_disease": int(x_unseen.sum()),
            "pairs_total": len(pos),
        }

    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the temporal drug-disease split.")
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/splits"))
    args = parser.parse_args()
    print(json.dumps(build_split(args.raw, args.out), indent=2))


if __name__ == "__main__":
    main()

"""Temporal split across two CTD releases.

Train and validation come from the earlier release (February). The test set is
the therapeutic drug-disease pairs present in the later release (October) but
absent from the earlier one. These are associations that were not known when the
model was trained, so this is a true temporal test.

Validation: a random 10% of earlier-release pairs, held out of message passing
and training. Random here, because the earlier release has no reliable dates
beyond the PubMed-ID proxy, and the purpose is model selection, not the headline
result. The headline result is the October test set.

Filters: therapeutic chemical-disease rows only, in both releases. Other CTD
evidence (marker/mechanism) is excluded because it does not mean the drug treats
the disease.

Message-passing graph for the test stage: all earlier-release edges, including
validation pairs (they are known by then). Test pairs are not in the earlier
release, so they cannot leak.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dtd.ingest.ctd import (
    CHEM_DISEASE,
    CHEM_GENE,
    DISEASE_PATHWAY,
    GENE_DISEASE,
    GENE_PATHWAY,
    TableSpec,
    resolve_path,
)
from dtd.ingest.provenance import require_dated
from dtd.split.temporal import sample_negatives

NEG_RATIOS = (1, 10, 100)


def read_ctd(path: Path, spec: TableSpec, columns: tuple[str, ...]) -> pd.DataFrame:
    """Read selected columns from a CTD file without building per-row dicts.

    Three layouts occur in CTD downloads:
      1. Header inside the '#' comment block (official TSV style).
      2. Header as the first plain line after the comment block.
      3. No comment block; header is the first line.
    """
    header: list[str] | None = None
    skip = 0
    n_comment = 0
    first_data_header: list[str] | None = None
    with path.open("r", encoding="utf-8", newline="") as handle:
        for line in handle:
            if line.startswith("#"):
                n_comment += 1
                fields = [f.strip() for f in next(csv.reader([line.lstrip("#").strip()]))]
                if all(c in fields for c in spec.required_columns):
                    header = fields
                continue
            if not line.strip():
                continue
            first_data_header = [f.strip() for f in next(csv.reader([line]))]
            break
    if header is not None:
        skip = n_comment
    elif first_data_header is not None and all(c in first_data_header for c in spec.required_columns):
        header = first_data_header
        skip = n_comment + 1
    else:
        raise ValueError(f"{path.name}: no header containing {list(spec.required_columns)}")
    missing = [c for c in columns if c not in header]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")
    df = pd.read_csv(
        path, skiprows=skip, header=None, names=header,
        usecols=list(columns), dtype=str, keep_default_na=False, na_filter=False,
    )
    return df[list(columns)]


def therapeutic_pairs(raw_dir: Path) -> pd.DataFrame:
    path = resolve_path(raw_dir, CHEM_DISEASE)
    cols = ("ChemicalID", "DiseaseID", "DirectEvidence")
    df = read_ctd(path, CHEM_DISEASE, cols)
    df = df[df.DirectEvidence == "therapeutic"]
    return df[["ChemicalID", "DiseaseID"]].drop_duplicates().rename(
        columns={"ChemicalID": "drug", "DiseaseID": "disease"})


def build_release_split(
    feb_dir: Path,
    oct_dir: Path,
    out_dir: Path,
    seed: int = 13,
    val_frac: float = 0.10,
    neg_ratios: tuple[int, ...] = NEG_RATIOS,
) -> dict:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    require_dated(feb_dir)
    require_dated(oct_dir)

    feb_pairs = therapeutic_pairs(feb_dir)
    oct_pairs = therapeutic_pairs(oct_dir)
    feb_set = set(zip(feb_pairs.drug, feb_pairs.disease))
    oct_set = set(zip(oct_pairs.drug, oct_pairs.disease))
    known = feb_set | oct_set

    test_pos = pd.DataFrame(sorted(oct_set - feb_set), columns=["drug", "disease"])
    dropped = pd.DataFrame(sorted(feb_set - oct_set), columns=["drug", "disease"])

    # Random validation split over earlier-release pairs.
    perm = rng.permutation(len(feb_pairs))
    n_val = int(round(val_frac * len(feb_pairs)))
    val_pos = feb_pairs.iloc[perm[:n_val]].reset_index(drop=True)
    train_pos = feb_pairs.iloc[perm[n_val:]].reset_index(drop=True)

    universe_drugs = np.array(sorted({d for d, _ in known}))
    universe_diseases = np.array(sorted({x for _, x in known}))

    # Earlier-release graph: genes, pathways and chemical-gene links, plus train pairs.
    cg = read_ctd(resolve_path(feb_dir, CHEM_GENE), CHEM_GENE, ("ChemicalID", "GeneID"))
    gd = read_ctd(resolve_path(feb_dir, GENE_DISEASE), GENE_DISEASE, ("GeneID", "DiseaseID"))
    gp = read_ctd(resolve_path(feb_dir, GENE_PATHWAY), GENE_PATHWAY, ("GeneID", "PathwayID"))
    dp = read_ctd(resolve_path(feb_dir, DISEASE_PATHWAY), DISEASE_PATHWAY, ("DiseaseID", "PathwayID"))

    def degrees(drugs_col, diseases_col, extra_pairs):
        """Node degrees over the message-passing graph (drug-disease = extra_pairs)."""
        drug_deg = pd.concat([cg.ChemicalID, extra_pairs.drug]).value_counts()
        disease_deg = pd.concat([gd.DiseaseID, dp.DiseaseID, extra_pairs.disease]).value_counts()
        return drug_deg, disease_deg

    seen_drugs = set(cg.ChemicalID) | set(feb_pairs.drug)
    seen_diseases = set(gd.DiseaseID) | set(dp.DiseaseID) | set(feb_pairs.disease)

    # Negatives.
    negatives = {}
    for name, pos in (("val", val_pos), ("test", test_pos)):
        if len(pos) == 0:
            continue
        max_ratio = max(neg_ratios)
        pool = sample_negatives(universe_drugs, universe_diseases, known,
                                len(pos) * max_ratio, rng)
        negs = pd.DataFrame(pool, columns=["drug", "disease"])
        for ratio in neg_ratios:
            part = negs.iloc[rng.permutation(len(negs))[: len(pos) * ratio]] if ratio < max_ratio else negs
            part.to_csv(out_dir / f"negatives_{name}_r{ratio}.csv", index=False)
        negatives[name] = {f"r{r}": len(pos) * r for r in neg_ratios}

    train_pos.to_csv(out_dir / "positives_train.csv", index=False)
    val_pos.to_csv(out_dir / "positives_val.csv", index=False)
    test_pos.to_csv(out_dir / "positives_test.csv", index=False)
    dropped.to_csv(out_dir / "dropped_from_earlier_release.csv", index=False)

    # Cold start for the test set, relative to the earlier-release graph used at test time.
    test_drugs_seen = test_pos.drug.isin(seen_drugs)
    test_diseases_seen = test_pos.disease.isin(seen_diseases)
    report = {
        "release": {"earlier": "Jan-Feb 2026 reports", "later": "Oct 2026 report"},
        "filter": "DirectEvidence == therapeutic (both releases)",
        "pairs": {
            "earlier_therapeutic": len(feb_set),
            "later_therapeutic": len(oct_set),
            "new_in_later": len(test_pos),
            "dropped_from_earlier": len(dropped),
        },
        "split": {"train": len(train_pos), "val": len(val_pos), "test": len(test_pos)},
        "negatives": negatives,
        "test_cold_start": {
            "pairs_with_unseen_drug": int((~test_drugs_seen).sum()),
            "pairs_with_unseen_disease": int((~test_diseases_seen).sum()),
            "pairs_both_seen": int((test_drugs_seen & test_diseases_seen).sum()),
        },
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--feb", type=Path, default=Path("data/raw_feb"))
    parser.add_argument("--oct", type=Path, default=Path("data/raw_oct"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/release_split"))
    args = parser.parse_args()
    print(json.dumps(build_release_split(args.feb, args.oct, args.out), indent=2))

"""Shared data helpers for the drug-disease link prediction models.

Node names are prefixed by type (D: drug, G: gene, X: disease, P: pathway) so that
IDs of different types can never collide.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from dtd.ingest.provenance import require_dated
from dtd.ingest.ctd import (
    CHEM_GENE,
    DISEASE_PATHWAY,
    GENE_DISEASE,
    GENE_PATHWAY,
    resolve_path,
)
from dtd.split.release import read_ctd


DRUG, GENE, DISEASE, PATHWAY = "D:", "G:", "X:", "P:"


def load_message_edges(feb_dir: Path) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Earlier-release edges as (relation name, source names, target names)."""
    require_dated(feb_dir)
    cg = read_ctd(resolve_path(feb_dir, CHEM_GENE), CHEM_GENE, ("ChemicalID", "GeneID"))
    gd = read_ctd(resolve_path(feb_dir, GENE_DISEASE), GENE_DISEASE, ("GeneID", "DiseaseID"))
    gp = read_ctd(resolve_path(feb_dir, GENE_PATHWAY), GENE_PATHWAY, ("GeneID", "PathwayID"))
    dp = read_ctd(resolve_path(feb_dir, DISEASE_PATHWAY), DISEASE_PATHWAY, ("DiseaseID", "PathwayID"))
    return [
        ("drug-gene", DRUG + cg.ChemicalID.to_numpy(), GENE + cg.GeneID.to_numpy()),
        ("gene-disease", GENE + gd.GeneID.to_numpy(), DISEASE + gd.DiseaseID.to_numpy()),
        ("gene-pathway", GENE + gp.GeneID.to_numpy(), PATHWAY + gp.PathwayID.to_numpy()),
        ("disease-pathway", DISEASE + dp.DiseaseID.to_numpy(), PATHWAY + dp.PathwayID.to_numpy()),
    ]


def read_pairs(path: Path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return DRUG + df.drug.to_numpy(), DISEASE + df.disease.to_numpy()


class Index:
    """Maps node names to contiguous integer ids."""

    def __init__(self, names: np.ndarray):
        self.names = pd.Index(pd.unique(names))

    def __len__(self) -> int:
        return len(self.names)

    def ids(self, names: np.ndarray) -> np.ndarray:
        ids = self.names.get_indexer(names)
        if (ids < 0).any():
            missing = names[ids < 0][:5]
            raise KeyError(f"Names missing from node index: {list(missing)}")
        return ids



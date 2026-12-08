"""Evidence paths between a drug and a disease, from the earlier-release graph.

Two path types, matching the papers' "connecting path" idea:
    direct    drug -> gene -> disease
    indirect  drug -> gene -> pathway -> disease

Every hop is checked against the relation sets before a path is returned, so
an explanation can only name edges that exist in the CTD data.

Drug-disease pairs are never used as evidence: they are the labels being predicted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from dtd.ingest.ctd import (
    CHEM_GENE,
    DISEASE_PATHWAY,
    GENE_DISEASE,
    GENE_PATHWAY,
    resolve_path,
)
from dtd.ingest.provenance import require_dated
from dtd.split.release import read_ctd


@dataclass
class Path_:
    kind: str                  # "direct" or "indirect"
    drug_id: str
    disease_id: str
    gene_id: str
    pathway_id: str | None
    names: list[str]           # human-readable nodes, drug first
    ids: list[str]             # matching CTD identifiers

    def describe(self) -> str:
        return " -> ".join(self.names)


@dataclass
class EvidenceGraph:
    drug_genes: dict[str, set[str]] = field(default_factory=dict)
    gene_diseases: dict[str, set[str]] = field(default_factory=dict)
    gene_pathways: dict[str, set[str]] = field(default_factory=dict)
    disease_pathways: dict[str, set[str]] = field(default_factory=dict)
    names: dict[str, str] = field(default_factory=dict)
    pathway_size: dict[str, int] = field(default_factory=dict)  # genes per pathway

    # ------------------------------------------------------------ building

    @classmethod
    def from_release(cls, feb_dir: Path) -> "EvidenceGraph":
        g = cls()
        require_dated(feb_dir)
        cg = read_ctd(resolve_path(feb_dir, CHEM_GENE), CHEM_GENE,
                      ("ChemicalID", "GeneID", "ChemicalName", "GeneSymbol"))
        gd = read_ctd(resolve_path(feb_dir, GENE_DISEASE), GENE_DISEASE,
                      ("GeneID", "DiseaseID", "DiseaseName", "GeneSymbol"))
        gp = read_ctd(resolve_path(feb_dir, GENE_PATHWAY), GENE_PATHWAY,
                      ("GeneID", "PathwayID", "PathwayName"))
        dp = read_ctd(resolve_path(feb_dir, DISEASE_PATHWAY), DISEASE_PATHWAY,
                      ("DiseaseID", "PathwayID", "PathwayName", "DiseaseName"))

        g.drug_genes = _group(cg.ChemicalID, cg.GeneID)
        g.gene_diseases = _group(gd.GeneID, gd.DiseaseID)
        g.gene_pathways = _group(gp.GeneID, gp.PathwayID)
        g.disease_pathways = _group(dp.DiseaseID, dp.PathwayID)
        g.pathway_size = {pw: len(genes) for pw, genes in _group(gp.PathwayID, gp.GeneID).items()}

        # Display names. Each ID keeps the first name seen in the release.
        for ids, labels in ((cg.ChemicalID, cg.ChemicalName), (cg.GeneID, cg.GeneSymbol),
                            (gd.GeneID, gd.GeneSymbol), (gd.DiseaseID, gd.DiseaseName),
                            (gp.PathwayID, gp.PathwayName), (dp.PathwayID, dp.PathwayName),
                            (dp.DiseaseID, dp.DiseaseName)):
            for i, lbl in zip(ids.to_numpy(), labels.to_numpy()):
                g.names.setdefault(i, lbl)
        return g

    # ------------------------------------------------------------ querying

    def name(self, identifier: str) -> str:
        return self.names.get(identifier, identifier)

    def drugs(self) -> set[str]:
        return set(self.drug_genes)

    def diseases(self) -> set[str]:
        return set(self.disease_pathways) | {x for xs in self.gene_diseases.values() for x in xs}

    def candidate_diseases(self, drug_id: str) -> set[str]:
        """Diseases reachable from the drug in two hops (via any gene)."""
        out: set[str] = set()
        for gene in self.drug_genes.get(drug_id, ()):
            out |= self.gene_diseases.get(gene, set())
        return out

    def paths(self, drug_id: str, disease_id: str, max_paths: int = 50) -> list[Path_]:
        """All direct and indirect evidence paths, shortest-type first, capped at max_paths."""
        found: list[Path_] = []
        disease_pw = self.disease_pathways.get(disease_id, set())
        for gene in sorted(self.drug_genes.get(drug_id, ())):
            # Direct: the gene is linked to the disease.
            if disease_id in self.gene_diseases.get(gene, ()):
                found.append(self._make("direct", drug_id, disease_id, gene, None))
            # Indirect: the gene and the disease share a pathway.
            for pw in sorted(self.gene_pathways.get(gene, set()) & disease_pw):
                found.append(self._make("indirect", drug_id, disease_id, gene, pw))
            if len(found) >= max_paths:
                break
        return found[:max_paths]

    def _make(self, kind, drug_id, disease_id, gene, pathway) -> Path_:
        # Hop checks: every edge the path names must exist in the graph.
        assert gene in self.drug_genes.get(drug_id, ()), "drug-gene hop missing"
        if kind == "direct":
            assert disease_id in self.gene_diseases.get(gene, ()), "gene-disease hop missing"
            ids = [drug_id, gene, disease_id]
        else:
            assert pathway in self.gene_pathways.get(gene, ()), "gene-pathway hop missing"
            assert pathway in self.disease_pathways.get(disease_id, ()), "disease-pathway hop missing"
            ids = [drug_id, gene, pathway, disease_id]
        return Path_(kind, drug_id, disease_id, gene, pathway,
                     [self.name(i) for i in ids], ids)


def _group(keys: pd.Series, values: pd.Series) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for k, v in zip(keys.to_numpy(), values.to_numpy()):
        out.setdefault(k, set()).add(v)
    return out

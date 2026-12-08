from pathlib import Path

import pandas as pd

from dtd.split.temporal import build_split

HEADER_CD = "ChemicalName,ChemicalID,CasRN,DiseaseName,DiseaseID,DirectEvidence,PubMedIDs"
HEADER_CG = "ChemicalName,ChemicalID,CasRN,GeneSymbol,GeneID,GeneForms,Organism,OrganismID,Interaction,InteractionActions,PubMedIDs"
HEADER_GD = "GeneSymbol,GeneID,DiseaseName,DiseaseID,DirectEvidence,InferenceScore,PubMedIDs"
HEADER_GP = "GeneSymbol,GeneID,PathwayName,PathwayID"
HEADER_DP = "DiseaseName,DiseaseID,PathwayName,PathwayID"


def write_raw(raw: Path) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "chem_disease.csv").write_text("\n".join([
        HEADER_CD,
        # Pair A-X: first evidence 100 (train), second row later 900 -> must stay train.
        "A,D1,,X,MESH:X1,therapeutic,100",
        "A-alt,D1,,X,MESH:X1,therapeutic,900",
        # Pair B-Y: first evidence 500 (val).
        "B,D2,,Y,MESH:Y1,therapeutic,500",
        # Pair C-Z: first evidence 950 (test).
        "C,D3,,Z,MESH:Z1,therapeutic,950",
    ]) + "\n")
    (raw / "chem_gene.csv").write_text("\n".join([
        HEADER_CG,
        "A,D1,,G1,1,protein,Homo sapiens,9606,i,a,100",
        "B,D2,,G1,1,protein,Homo sapiens,9606,i,a,600",
        "C,D3,,G2,2,protein,Homo sapiens,9606,i,a,990",
    ]) + "\n")
    (raw / "gene_disease.csv").write_text("\n".join([
        HEADER_GD,
        "G1,1,X,MESH:X1,marker/mechanism,,100",
        "G2,2,Z,MESH:Z1,marker/mechanism,,990",
    ]) + "\n")
    (raw / "gene_pathway.csv").write_text("\n".join([HEADER_GP, "G1,1,P,REACT:R1"]) + "\n")
    (raw / "disease_pathway.csv").write_text("\n".join([HEADER_DP, "X,MESH:X1,P,REACT:R1"]) + "\n")


def test_pair_dated_by_earliest_evidence_not_row(tmp_path):
    raw = tmp_path / "raw"
    write_raw(raw)
    build_split(raw, tmp_path / "out", train_end=400, val_end=800, neg_ratios=(1,))
    train = pd.read_csv(tmp_path / "out" / "positives_train.csv")
    assert set(zip(train.drug, train.disease)) == {("D1", "MESH:X1")}


def test_test_positives_never_enter_their_scoring_graph(tmp_path):
    raw = tmp_path / "raw"
    write_raw(raw)
    report = build_split(raw, tmp_path / "out", train_end=400, val_end=800, neg_ratios=(1,))
    test_pos = pd.read_csv(tmp_path / "out" / "positives_test.csv")
    assert len(test_pos) == 1
    # The test-stage graph is built only from edges dated before val_end.
    # Recompute it and confirm the held-out pair is absent.
    from dtd.split.temporal import build_edges, load_tables
    edges = build_edges(load_tables(raw))
    stage = edges[edges.first_pmid.isna() | (edges.first_pmid < 800)]
    held_out = stage[(stage.src == "drug:D3") & (stage.dst == "disease:MESH:Z1")]
    assert held_out.empty
    assert report["positives"]["test"]["pairs"] == 1


def test_negatives_exclude_all_known_positives(tmp_path):
    raw = tmp_path / "raw"
    write_raw(raw)
    out = tmp_path / "out"
    build_split(raw, out, train_end=400, val_end=800, neg_ratios=(1,))
    known = {("D1", "MESH:X1"), ("D2", "MESH:Y1"), ("D3", "MESH:Z1")}
    for path in out.glob("negatives_*_r1.csv"):
        negs = pd.read_csv(path)
        assert not (set(zip(negs.drug, negs.disease)) & known)

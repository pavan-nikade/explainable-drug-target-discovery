from pathlib import Path

import pandas as pd

from dtd.split.release import build_release_split


def write_release(d: Path, cd_rows, gd_rows, gp_rows, dp_rows, cg_rows):
    d.mkdir(parents=True, exist_ok=True)
    (d / "chem_disease.csv").write_text(
        "ChemicalName,ChemicalID,CasRN,DiseaseName,DiseaseID,DirectEvidence,PubMedIDs\n"
        + "".join(f"x,{c},,y,{x},{e},1\n" for c, x, e in cd_rows))
    (d / "gene_disease.csv").write_text(
        "GeneSymbol,GeneID,DiseaseName,DiseaseID,DirectEvidence,InferenceScore,PubMedIDs\n"
        + "".join(f"g,{g},y,{x},marker/mechanism,,1\n" for g, x in gd_rows))
    (d / "gene_pathway.csv").write_text(
        "GeneSymbol,GeneID,PathwayName,PathwayID\n"
        + "".join(f"g,{g},p,{p}\n" for g, p in gp_rows))
    (d / "disease_pathway.csv").write_text(
        "DiseaseName,DiseaseID,PathwayName,PathwayID,InferenceGeneSymbol\n"
        + "".join(f"y,{x},p,{p},g\n" for x, p in dp_rows))
    (d / "chem_gene.csv").write_text(
        "ChemicalName,ChemicalID,CasRN,GeneSymbol,GeneID,GeneForms,Organism,OrganismID,Interaction,InteractionActions,PubMedIDs\n"
        + "".join(f"x,{c},,g,{g},protein,h,1,i,a,1\n" for c, g in cg_rows))


def test_test_positives_absent_from_earlier_release(tmp_path):
    feb, oct_ = tmp_path / "feb", tmp_path / "oct"
    write_release(feb,
                  cd_rows=[("D1", "MESH:X1", "therapeutic"), ("D2", "MESH:X2", "marker/mechanism")],
                  gd_rows=[("1", "MESH:X1")], gp_rows=[("1", "R1")], dp_rows=[("MESH:X1", "R1")],
                  cg_rows=[("D1", "1")])
    write_release(oct_,
                  cd_rows=[("D1", "MESH:X1", "therapeutic"),
                           ("D3", "MESH:X3", "therapeutic"),
                           ("D2", "MESH:X2", "therapeutic")],
                  gd_rows=[("1", "MESH:X1")], gp_rows=[("1", "R1")], dp_rows=[("MESH:X1", "R1")],
                  cg_rows=[("D1", "1")])
    report = build_release_split(feb, oct_, tmp_path / "out", neg_ratios=(1,), val_frac=0.0)
    test = pd.read_csv(tmp_path / "out" / "positives_test.csv", dtype=str)
    # Only therapeutic pairs that are new in the later release count as test.
    assert set(zip(test.drug, test.disease)) == {("D3", "MESH:X3"), ("D2", "MESH:X2")}
    assert report["pairs"]["new_in_later"] == 2


def test_negatives_exclude_all_known_pairs(tmp_path):
    feb, oct_ = tmp_path / "feb", tmp_path / "oct"
    rows = [("D1", "MESH:X1", "therapeutic"), ("D2", "MESH:X2", "therapeutic")]
    write_release(feb, rows, [("1", "MESH:X1")], [("1", "R1")], [("MESH:X1", "R1")], [("D1", "1")])
    write_release(oct_, rows + [("D3", "MESH:X3", "therapeutic")],
                  [("1", "MESH:X1")], [("1", "R1")], [("MESH:X1", "R1")], [("D1", "1")])
    out = tmp_path / "out"
    build_release_split(feb, oct_, out, neg_ratios=(1,), val_frac=0.5)
    known = {("D1", "MESH:X1"), ("D2", "MESH:X2"), ("D3", "MESH:X3")}
    for path in out.glob("negatives_*_r1.csv"):
        negs = pd.read_csv(path, dtype=str)
        assert not (set(zip(negs.drug, negs.disease)) & known)

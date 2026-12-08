import gzip
from pathlib import Path

import pytest

from dtd.app.bootstrap import (
    build_split_from_chem_disease,
    data_ready,
    ensure_data,
    filter_ctd_gz,
)
from dtd.ingest.provenance import report_date, require_dated
from dtd.split.release import build_release_split


def _write_gz(path: Path, lines: list[str]) -> None:
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        for line in lines:
            f.write(line + "\n")


def test_filter_ctd_gz_preserves_report_date_and_filters(tmp_path, monkeypatch):
    gz = tmp_path / "CTD_chem_gene_ixns.csv.gz"
    _write_gz(gz, [
        "# Report created: Thu Feb 26 11:42:36 EST 2026",
        "# Fields:",
        "# ChemicalName,ChemicalID,GeneSymbol,GeneID,OrganismID",
        "#",
        "Aspirin,D001241,PTGS2,5743,9606",
        "Aspirin,D001241,Ptgs2,19225,10090",
    ])
    out = tmp_path / "chem_gene.csv"
    kept = filter_ctd_gz(gz, out, ("OrganismID", lambda v: v == "9606"))
    assert kept == 1
    assert report_date(out) == "Thu Feb 26 11:42:36 EST 2026"
    monkeypatch.delenv("DTD_ALLOW_UNDATED", raising=False)
    assert require_dated(tmp_path) == {"chem_gene.csv": "Thu Feb 26 11:42:36 EST 2026"}
    text = out.read_text(encoding="utf-8")
    assert "5743" in text
    assert "19225" not in text


def test_build_split_from_chem_disease(tmp_path):
    feb = tmp_path / "raw_feb"
    feb.mkdir()
    rows = [
        "# Report created: Thu Jan 29 12:56:56 EST 2026",
        "ChemicalName,ChemicalID,DiseaseName,DiseaseID,DirectEvidence",
    ]
    for i in range(20):
        ev = "therapeutic" if i < 15 else "marker/mechanism"
        rows.append(f"Drug{i},C{i:03d},Dis{i},MESH:D{i:03d},{ev}")
    (feb / "chem_disease.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    split = tmp_path / "split"
    build_split_from_chem_disease(feb, split, val_frac=0.2, seed=13)
    train_lines = (split / "positives_train.csv").read_text(encoding="utf-8").strip().splitlines()
    val_lines = (split / "positives_val.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(train_lines) - 1 == 12
    assert len(val_lines) - 1 == 3


def test_ensure_data_raises_when_missing_and_download_disabled(tmp_path):
    feb = tmp_path / "raw_feb"
    split = tmp_path / "split"
    assert not data_ready(feb, split)
    with pytest.raises(FileNotFoundError):
        ensure_data(feb, split, allow_ctd_download=False)

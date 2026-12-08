"""Startup data bootstrap for deployments where data/raw_feb is not in Git.

Locally, data/raw_feb and data/processed/release_split are already on disk and
ensure_data() returns immediately. In cloud environments (such as Streamlit
Community Cloud), it can either extract a configured bundle URL (DTD_DATA_URL)
or stream-download and filter the public CTD reports into data/raw_feb and
rebuild the training/validation split in data/processed/release_split.
"""

from __future__ import annotations

import csv
import gzip
import os
import shutil
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from dtd.ingest.ctd import CHEM_DISEASE, resolve_path
from dtd.split.release import read_ctd

CTD_REPORTS_BASE = "https://ctdbase.org/reports"

FEB_REQUIRED = (
    "chem_gene.csv",
    "gene_disease.csv",
    "gene_pathway.csv",
    "disease_pathway.csv",
)
SPLIT_REQUIRED = ("positives_train.csv", "positives_val.csv")

CTD_FILES: tuple[tuple[str, str, tuple[str, Callable[[str], bool]] | None], ...] = (
    ("chem_gene.csv", "CTD_chem_gene_ixns.csv.gz", ("OrganismID", lambda v: v == "9606")),
    ("chem_disease.csv", "CTD_chemicals_diseases.csv.gz", ("DirectEvidence", lambda v: v == "therapeutic")),
    ("gene_disease.csv", "CTD_genes_diseases.csv.gz", ("DirectEvidence", lambda v: bool(v))),
    ("gene_pathway.csv", "CTD_genes_pathways.csv.gz", None),
    ("disease_pathway.csv", "CTD_diseases_pathways.csv.gz", None),
)


def data_ready(feb_dir: Path, split_dir: Path) -> bool:
    """Return True when all graph CSVs and split pair CSVs exist and are non-empty."""
    feb_ok = all((feb_dir / name).is_file() and (feb_dir / name).stat().st_size > 0 for name in FEB_REQUIRED)
    split_ok = all((split_dir / name).is_file() and (split_dir / name).stat().st_size > 0 for name in SPLIT_REQUIRED)
    return feb_ok and split_ok


def build_split_from_chem_disease(
    feb_dir: Path,
    split_dir: Path,
    *,
    val_frac: float = 0.1,
    seed: int = 13,
) -> None:
    """Create positives_train.csv and positives_val.csv from therapeutic chem-disease rows."""
    cd_path = resolve_path(feb_dir, CHEM_DISEASE)
    df = read_ctd(cd_path, CHEM_DISEASE, ("ChemicalID", "DiseaseID", "DirectEvidence"))
    pairs = (
        df[df.DirectEvidence == "therapeutic"][["ChemicalID", "DiseaseID"]]
        .drop_duplicates()
        .rename(columns={"ChemicalID": "drug", "DiseaseID": "disease"})
        .sort_values(["drug", "disease"])
        .reset_index(drop=True)
    )
    if pairs.empty:
        raise ValueError(f"No therapeutic pairs found in {cd_path}")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(pairs))
    n_val = max(1, int(round(val_frac * len(pairs))))
    val_df = pairs.iloc[perm[:n_val]].sort_values(["drug", "disease"])
    train_df = pairs.iloc[perm[n_val:]].sort_values(["drug", "disease"])
    split_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(split_dir / "positives_train.csv", index=False)
    val_df.to_csv(split_dir / "positives_val.csv", index=False)


def _safe_extract_zip(archive: Path, dest: Path) -> None:
    root = dest.resolve()
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            target = (root / member.filename).resolve()
            if not str(target).startswith(str(root)):
                raise ValueError(f"Unsafe archive path: {member.filename}")
        zf.extractall(root)


def _safe_extract_tar(archive: Path, dest: Path) -> None:
    root = dest.resolve()
    with tarfile.open(archive) as tf:
        for member in tf.getmembers():
            target = (root / member.name).resolve()
            if not str(target).startswith(str(root)):
                raise ValueError(f"Unsafe archive path: {member.name}")
        tf.extractall(root)


def download_data_bundle(url: str, data_dir: Path, timeout: int = 120) -> None:
    """Download a .zip or .tar.gz data archive and extract it into data_dir."""
    data_dir.mkdir(parents=True, exist_ok=True)
    suffix = ".zip" if url.lower().split("?")[0].endswith(".zip") else ".tar.gz"
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / f"bundle{suffix}"
        req = urllib.request.Request(url, headers={"User-Agent": "explainable-dtd/0.1"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, archive.open("wb") as out:
            shutil.copyfileobj(resp, out)
        if suffix == ".zip":
            _safe_extract_zip(archive, data_dir)
        else:
            _safe_extract_tar(archive, data_dir)


def filter_ctd_gz(
    gz_path: Path,
    out_path: Path,
    filter_spec: tuple[str, Callable[[str], bool]] | None = None,
) -> int:
    """Decompress a CTD .csv.gz file, optionally keeping only rows matching filter_spec.

    Preserves the '# Report created:' line required by dtd.ingest.provenance.
    Streams line-by-line so large CTD files use minimal memory.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    kept = 0
    header: list[str] | None = None
    col_idx: int | None = None
    report_line: str | None = None
    header_written = False

    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace", newline="") as fin, \
         tmp_path.open("w", encoding="utf-8", newline="") as fout:
        writer = csv.writer(fout)
        for raw in fin:
            line = raw.rstrip("\r\n")
            if not line:
                continue
            if line.startswith("#"):
                if line.startswith("# Report created:") and report_line is None:
                    report_line = line
                    fout.write(report_line + "\n")
                else:
                    cand = [c.strip() for c in next(csv.reader([line.lstrip("#").strip()]))]
                    if len(cand) >= 3 and any(k in cand for k in ("ChemicalID", "GeneID", "DiseaseID")):
                        header = cand
                continue

            if not header_written:
                if report_line is None:
                    fout.write("# Report created: downloaded from ctdbase.org\n")
                    report_line = "written"
                if header is None:
                    header = [c.strip() for c in next(csv.reader([line]))]
                    fout.write(line + "\n")
                    header_written = True
                    if filter_spec is not None and filter_spec[0] in header:
                        col_idx = header.index(filter_spec[0])
                    continue
                writer.writerow(header)
                header_written = True
                if filter_spec is not None and filter_spec[0] in header:
                    col_idx = header.index(filter_spec[0])

            if filter_spec is None or col_idx is None:
                fout.write(line + "\n")
                kept += 1
            else:
                fields = next(csv.reader([line]))
                if fields == header:
                    continue
                if col_idx < len(fields) and filter_spec[1](fields[col_idx].strip()):
                    writer.writerow(fields)
                    kept += 1

    tmp_path.replace(out_path)
    return kept


def download_ctd_reports(
    feb_dir: Path,
    *,
    base_url: str = CTD_REPORTS_BASE,
    progress: Callable[[str], None] | None = None,
    timeout: int = 300,
) -> None:
    """Download and filter public CTD report CSVs into feb_dir."""
    feb_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for out_name, remote_name, filter_spec in CTD_FILES:
            target = feb_dir / out_name
            if target.is_file() and target.stat().st_size > 0:
                continue
            if progress:
                progress(f"Downloading {remote_name} from CTD...")
            gz_path = tmp_dir / remote_name
            req = urllib.request.Request(
                f"{base_url}/{remote_name}",
                headers={"User-Agent": "explainable-dtd/0.1"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp, gz_path.open("wb") as fout:
                shutil.copyfileobj(resp, fout)
            if progress:
                progress(f"Processing {out_name}...")
            filter_ctd_gz(gz_path, target, filter_spec)
            gz_path.unlink(missing_ok=True)


def ensure_data(
    feb_dir: Path,
    split_dir: Path,
    *,
    data_url: str | None = None,
    allow_ctd_download: bool = True,
    progress: Callable[[str], None] | None = None,
) -> str:
    """Ensure feb_dir and split_dir contain the files needed by the app."""
    if data_ready(feb_dir, split_dir):
        return "ready"

    url = data_url or os.environ.get("DTD_DATA_URL")
    feb_ok = all((feb_dir / n).is_file() and (feb_dir / n).stat().st_size > 0 for n in FEB_REQUIRED)
    if not feb_ok and url:
        if progress:
            progress("Downloading configured data bundle...")
        download_data_bundle(url, feb_dir.parent)

    feb_ok = all((feb_dir / n).is_file() and (feb_dir / n).stat().st_size > 0 for n in FEB_REQUIRED)
    if not feb_ok:
        if not allow_ctd_download:
            raise FileNotFoundError(f"Missing CTD data in {feb_dir}")
        download_ctd_reports(feb_dir, progress=progress)

    split_ok = all((split_dir / n).is_file() and (split_dir / n).stat().st_size > 0 for n in SPLIT_REQUIRED)
    if not split_ok:
        if progress:
            progress("Building train/validation pair split...")
        build_split_from_chem_disease(feb_dir, split_dir)

    return "bootstrapped"

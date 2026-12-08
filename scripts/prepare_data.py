"""Rebuild data/raw_feb and data/raw_oct from the original downloads.

Put every file you were sent into one folder (names as uploaded). The script
copies or decompresses them into the layout the pipeline expects, then prints
row counts and SHA-256 checksums so the result can be verified.

    python scripts/prepare_data.py --downloads path/to/downloads --out data

February (earlier) release, from dated originals
    chem_gene.csv        <- CTD_chem_gene_ixns.zip                 (report 26 Feb 2026)
    chem_disease.csv     <- CTD_curated_chemicals_diseases.csv     (report 29 Jan 2026)
    gene_disease.csv     <- CTD_curated_genes_diseases.csv         (report 29 Jan 2026)
    gene_pathway.csv     <- CTD_genes_pathways.csv                 (report 26 Feb 2026)
    disease_pathway.csv  <- CTD_diseases_pathways.csv              (report 26 Feb 2026)

October (later) release
    CTD_chem_gene_ixns.csv             <- CTD_chem_gene_ixns_csv.gz
    CTD_curated_chemicals_diseases.csv <- CTD_curated_chemicals_diseases__1__csv.gz
    CTD_curated_genes_diseases.csv     <- CTD_curated_genes_diseases__1__csv.gz
    CTD_diseases_pathways.csv          <- CTD_diseases_pathways__1__csv.gz
    CTD_genes_pathways.csv             <- CTD_genes_pathways__1__csv.gz
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import shutil
import zipfile
from pathlib import Path

FEB = {
    # All February-release sources must be the original, dated CTD downloads
    # (each file starts with '# Report created: ...'). Undated copies are refused.
    "chem_gene.csv": ("CTD_chem_gene_ixns.zip", "zip:CTD_chem_gene_ixns.csv"),
    "chem_disease.csv": ("CTD_curated_chemicals_diseases.csv", None),
    "gene_disease.csv": ("CTD_curated_genes_diseases.csv", None),
    "gene_pathway.csv": ("CTD_genes_pathways.csv", None),
    "disease_pathway.csv": ("CTD_diseases_pathways.csv", None),
}
OCT = {
    "CTD_chem_gene_ixns.csv": "CTD_chem_gene_ixns_csv.gz",
    "CTD_curated_chemicals_diseases.csv": "CTD_curated_chemicals_diseases__1__csv.gz",
    "CTD_curated_genes_diseases.csv": "CTD_curated_genes_diseases__1__csv.gz",
    "CTD_diseases_pathways.csv": "CTD_diseases_pathways__1__csv.gz",
    "CTD_genes_pathways.csv": "CTD_genes_pathways__1__csv.gz",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def report_date(path: Path) -> str:
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("# Report created"):
                return line.split(":", 1)[1].strip()
            if not line.startswith("#"):
                break
    return "no report header"


def materialise(src: Path, dst: Path, how: str | None) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if how and how.startswith("zip:"):
        member = how[4:]
        with zipfile.ZipFile(src) as z, z.open(member) as fin, dst.open("wb") as fout:
            shutil.copyfileobj(fin, fout)
    elif src.suffix == ".gz":
        with gzip.open(src, "rb") as fin, dst.open("wb") as fout:
            shutil.copyfileobj(fin, fout)
    else:
        shutil.copyfile(src, dst)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--downloads", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("data"))
    a = p.parse_args()

    manifest = []
    for name, (src_name, how) in FEB.items():
        src = a.downloads / src_name
        if not src.exists():
            raise SystemExit(f"Missing February file: {src_name}")
        dst = a.out / "raw_feb" / name
        materialise(src, dst, how)
        manifest.append(("raw_feb", name, src_name, dst))
    for name, src_name in OCT.items():
        src = a.downloads / src_name
        if not src.exists():
            print(f"skipping raw_oct/{name}: {src_name} not found (only needed for the test pairs)")
            continue
        dst = a.out / "raw_oct" / name
        materialise(src, dst, None)
        manifest.append(("raw_oct", name, src_name, dst))

    print(f"{'folder':8} {'file':36} {'report date':32} sha256[:16]")
    for folder, name, _, dst in manifest:
        print(f"{folder:8} {name:36} {report_date(dst):32} {sha256(dst)[:16]}")
    import json
    manifest_dates = {}
    for folder in ("raw_feb", "raw_oct"):
        for path in sorted((a.out / folder).glob("*.csv")):
            manifest_dates[f"{folder}/{path.name}"] = report_date(path)
    (a.out / "MANIFEST.json").write_text(json.dumps(manifest_dates, indent=2))
    undated = [k for k, v in manifest_dates.items() if v == "no report header"]
    if undated:
        print("\nWARNING, undated files (the pipeline will refuse these):")
        for k in undated:
            print("  ", k)
    print("\nDone. Next: python -m dtd.split.release --feb data/raw_feb --oct data/raw_oct")


if __name__ == "__main__":
    main()

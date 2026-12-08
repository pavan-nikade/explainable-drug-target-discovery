"""Schema-checked readers for CTD (Comparative Toxicogenomics Database) exports.

Accepts both the official TSV exports (optional '#' comment block) and plain CSV
files (no comment block, comma-delimited, quoted fields). The header is located
by required column names rather than by position. Malformed rows raise an error
with the line number; nothing is dropped silently.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


class CTDSchemaError(ValueError):
    """Raised when a CTD file does not match the expected columns or row shape."""


@dataclass(frozen=True)
class TableSpec:
    filenames: tuple[str, ...]  # accepted file names, first match wins
    required_columns: tuple[str, ...]


CHEM_GENE = TableSpec(
    ("CTD_chem_gene_ixns.tsv", "chem_gene.csv"),
    ("ChemicalName", "ChemicalID", "GeneSymbol", "GeneID"),
)
CHEM_DISEASE = TableSpec(
    ("CTD_chemicals_diseases.tsv", "CTD_curated_chemicals_diseases.csv", "chem_disease.csv"),
    ("ChemicalName", "ChemicalID", "DiseaseName", "DiseaseID"),
)
GENE_DISEASE = TableSpec(
    ("CTD_genes_diseases.tsv", "CTD_curated_genes_diseases.csv", "gene_disease.csv"),
    ("GeneSymbol", "GeneID", "DiseaseName", "DiseaseID"),
)
GENE_PATHWAY = TableSpec(
    ("CTD_genes_pathways.tsv", "CTD_genes_pathways.csv", "gene_pathway.csv"),
    ("GeneSymbol", "GeneID", "PathwayName", "PathwayID"),
)
DISEASE_PATHWAY = TableSpec(
    ("CTD_diseases_pathways.tsv", "CTD_diseases_pathways.csv", "disease_pathway.csv"),
    ("DiseaseName", "DiseaseID", "PathwayName", "PathwayID"),
)

ALL_TABLES = (CHEM_GENE, CHEM_DISEASE, GENE_DISEASE, GENE_PATHWAY, DISEASE_PATHWAY)


def resolve_path(raw_dir: Path, spec: TableSpec) -> Path:
    """Return the first accepted file name present in raw_dir."""
    for name in spec.filenames:
        candidate = raw_dir / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"None of {list(spec.filenames)} found in {raw_dir}"
    )


def _delimiter(path: Path) -> str:
    return "\t" if path.suffix.lower() == ".tsv" else ","


def _parse(line: str, delimiter: str) -> list[str]:
    return next(csv.reader([line], delimiter=delimiter))


def _find_header(comment_lines: list[str], spec: TableSpec, path: Path, delimiter: str) -> list[str]:
    """Return the header whose columns include every required column."""
    for line in reversed(comment_lines):
        columns = [c.strip() for c in _parse(line.lstrip("#").strip(), delimiter)]
        if all(required in columns for required in spec.required_columns):
            return columns
    raise CTDSchemaError(
        f"{path.name}: no header containing {list(spec.required_columns)} found"
    )


def iter_rows(path: Path, spec: TableSpec) -> Iterator[dict[str, str]]:
    """Yield each data row as a dict keyed by column name.

    Raises CTDSchemaError if the header is missing a required column or a row
    has the wrong number of fields.
    """
    if not path.exists():
        raise FileNotFoundError(f"Expected CTD file not found: {path}")

    delimiter = _delimiter(path)
    comment_lines: list[str] = []
    header: list[str] | None = None

    with path.open("r", encoding="utf-8", newline="") as handle:
        for line_number, raw in enumerate(handle, start=1):
            line = raw.rstrip("\n").rstrip("\r")
            if not line:
                continue
            if line.startswith("#"):
                comment_lines.append(line)
                continue
            if header is None:
                # Header is either inside the comment block or the first plain line after it.
                try:
                    if comment_lines:
                        header = _find_header(comment_lines, spec, path, delimiter)
                except CTDSchemaError:
                    header = None
                if header is None:
                    candidate = [c.strip() for c in _parse(line, delimiter)]
                    if all(c in candidate for c in spec.required_columns):
                        header = candidate
                        continue
                    raise CTDSchemaError(
                        f"{path.name}: no header containing {list(spec.required_columns)} found"
                    )

            fields = _parse(line, delimiter)
            if fields == header:
                # A column-name row repeated after the comment block is not data.
                continue
            if len(fields) != len(header):
                raise CTDSchemaError(
                    f"{path.name}:{line_number}: expected {len(header)} fields, got {len(fields)}"
                )
            yield dict(zip(header, fields))

    if header is None:
        if comment_lines:
            _find_header(comment_lines, spec, path, delimiter)
        else:
            raise CTDSchemaError(f"{path.name}: file is empty")


def validate_table(path: Path, spec: TableSpec) -> int:
    """Check a CTD file end to end. Returns the number of data rows."""
    count = 0
    for row in iter_rows(path, spec):
        for column in spec.required_columns:
            if not row.get(column, "").strip():
                raise CTDSchemaError(
                    f"{path.name}: empty required field '{column}' at data row {count + 1}"
                )
        count += 1
    return count


def validate_directory(raw_dir: Path) -> dict[str, int]:
    """Validate all five CTD tables in a directory. Returns row counts by file name."""
    counts: dict[str, int] = {}
    for spec in ALL_TABLES:
        path = resolve_path(raw_dir, spec)
        counts[path.name] = validate_table(path, spec)
    return counts

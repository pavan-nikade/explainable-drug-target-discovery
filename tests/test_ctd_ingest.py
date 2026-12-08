from pathlib import Path

import pytest

from dtd.ingest.ctd import (
    CHEM_GENE,
    CTDSchemaError,
    iter_rows,
    validate_table,
)

HEADER = "# ChemicalName\tChemicalID\tCasRN\tGeneSymbol\tGeneID\tInteraction"


def write(tmp_path: Path, lines: list[str], name: str = "CTD_chem_gene_ixns.tsv") -> Path:
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_reads_rows_using_header_after_comment_block(tmp_path):
    path = write(
        tmp_path,
        [
            "# Comment line one",
            "# Fields: see documentation",
            HEADER,
            "Sildenafil\tC554291\t139755-83-2\tPDE5A\t5151\tdecreases^expression",
        ],
    )
    rows = list(iter_rows(path, CHEM_GENE))
    assert len(rows) == 1
    assert rows[0]["ChemicalID"] == "C554291"
    assert rows[0]["GeneSymbol"] == "PDE5A"


def test_header_found_by_required_columns_not_position(tmp_path):
    # Extra leading column in the header must not break the lookup.
    header = "# Extra\tChemicalName\tChemicalID\tGeneSymbol\tGeneID"
    path = write(tmp_path, [header, "x\tSildenafil\tC554291\tPDE5A\t5151"])
    rows = list(iter_rows(path, CHEM_GENE))
    assert rows[0]["Extra"] == "x"
    assert rows[0]["ChemicalID"] == "C554291"


def test_missing_required_column_raises(tmp_path):
    path = write(tmp_path, ["# ChemicalName\tChemicalID", "Sildenafil\tC554291"])
    with pytest.raises(CTDSchemaError, match="no header containing"):
        list(iter_rows(path, CHEM_GENE))


def test_wrong_field_count_raises_with_line_number(tmp_path):
    path = write(
        tmp_path,
        [HEADER, "Sildenafil\tC554291\t139755-83-2\tPDE5A\t5151\tdecreases\textra"],
    )
    with pytest.raises(CTDSchemaError, match=r":2: expected 6 fields, got 7"):
        list(iter_rows(path, CHEM_GENE))


def test_empty_required_field_is_reported(tmp_path):
    path = write(tmp_path, [HEADER, "Sildenafil\t\t139755-83-2\tPDE5A\t5151\tdecreases"])
    with pytest.raises(CTDSchemaError, match="empty required field 'ChemicalID'"):
        validate_table(path, CHEM_GENE)


def test_validate_counts_rows(tmp_path):
    path = write(
        tmp_path,
        [
            HEADER,
            "Sildenafil\tC554291\t1\tPDE5A\t5151\tdecreases",
            "Aspirin\tD001241\t50-78-2\tPTGS2\t5743\tdecreases",
        ],
    )
    assert validate_table(path, CHEM_GENE) == 2


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        validate_table(tmp_path / "absent.tsv", CHEM_GENE)

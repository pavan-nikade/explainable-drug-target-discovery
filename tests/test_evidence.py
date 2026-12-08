from pathlib import Path

import numpy as np
import pandas as pd

from dtd.evidence.checks import complete_rate, faithfulness, write_literature_sheet
from dtd.evidence.paths import EvidenceGraph
from dtd.explain.templates import check_names, check_numbers, explain
from test_release_split import write_release


def build(tmp_path: Path) -> EvidenceGraph:
    feb = tmp_path / "feb"
    # Drug C1 -> gene 1 -> disease X1 (direct).
    # Drug C1 -> gene 2 -> pathway R1 <- disease X2 (indirect).
    # Drug C2 -> gene 3 -> nothing reachable.
    write_release(
        feb,
        cd_rows=[("C1", "MESH:X9", "therapeutic")],
        gd_rows=[("1", "MESH:X1"), ("2", "MESH:X3")],
        gp_rows=[("2", "R1")],
        dp_rows=[("MESH:X2", "R1")],
        cg_rows=[("C1", "1"), ("C1", "2"), ("C2", "3")],
    )
    return EvidenceGraph.from_release(feb)


def test_direct_and_indirect_paths_found(tmp_path):
    g = build(tmp_path)
    direct = g.paths("C1", "MESH:X1")
    assert [p.kind for p in direct] == ["direct"]
    assert direct[0].ids == ["C1", "1", "MESH:X1"]
    indirect = g.paths("C1", "MESH:X2")
    assert [p.kind for p in indirect] == ["indirect"]
    assert indirect[0].ids == ["C1", "2", "R1", "MESH:X2"]


def test_no_path_when_nothing_connects(tmp_path):
    g = build(tmp_path)
    assert g.paths("C2", "MESH:X1") == []
    assert complete_rate([("C1", "MESH:X1"), ("C2", "MESH:X1")], g) == 0.5


def test_hop_check_rejects_missing_edge(tmp_path):
    g = build(tmp_path)
    import pytest
    with pytest.raises(AssertionError):
        g._make("direct", "C2", "MESH:X1", "3", None)


def test_literature_sheet_has_blank_verdicts(tmp_path):
    g = build(tmp_path)
    out = tmp_path / "lit.csv"
    write_literature_sheet([{"rank": 1, "drug": "C1", "disease": "MESH:X1", "score": 0.91234}],
                           g, out)
    df = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert df.loc[0, "direct_paths"] == "1"
    assert df.loc[0, "literature_verdict"] == ""
    assert df.loc[0, "checked_by"] == ""


def test_faithfulness_compares_evidence_and_random(tmp_path):
    g = build(tmp_path)
    paths = g.paths("C1", "MESH:X2")
    # Toy score: drops only when the evidence gene is masked.
    def score(masked):
        return 0.5 if "2" in masked else 0.9
    result = faithfulness(score, paths, candidate_nodes=["1", "2", "3", "4", "5"], n_random=5)
    assert result["evidence_drop"] == round(0.9 - 0.5, 4)
    assert result["random_drop_mean"] == 0.0


def test_guardrails_reject_invented_names_and_numbers():
    allowed = {"BRCA1", "Asthma", "Pathway X"}
    assert check_names("BRCA1 is linked to Asthma.", allowed)
    assert not check_names("TP53 is linked to Asthma.", allowed)
    assert check_numbers("Score 0.91 and 2 links.", {"0.91", "2"})
    assert not check_numbers("Score 0.95.", {"0.91"})


def test_explanation_names_most_specific_pathways_first(tmp_path):
    from dtd.explain.templates import explain as ex
    g = build(tmp_path)
    paths = g.paths("C1", "MESH:X2")
    # Pretend the shared pathway is large, so a small one would rank first.
    text = ex("C1", "MESH:X2", 0.9, paths, pathway_size={"R1": 500})
    assert "the most specific being" in text
    assert "gene-pathway route" in text


def test_template_explanation_passes_its_own_checks(tmp_path):
    g = build(tmp_path)
    paths = g.paths("C1", "MESH:X2") + g.paths("C1", "MESH:X1")
    text = explain("C1", "MESH:X2", 0.91, paths)
    allowed_names = {n for p in paths for n in p.names} | {"C1", "MESH:X2"}
    assert "0.910" in text
    assert check_names(text, allowed_names)
    assert check_numbers(text, {"0.910", "2", "1", "0"})

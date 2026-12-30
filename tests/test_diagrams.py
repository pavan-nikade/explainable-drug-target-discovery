from dtd.app.diagrams import mechanism_pipeline_html, supporting_pathways_html
from dtd.app.service import multi_path_dot, pick_representative_path, supporting_pathways
from dtd.evidence.paths import Path_


def test_mechanism_pipeline_html_renders_indirect_and_direct_and_empty():
    indirect = Path_(
        kind="indirect",
        drug_id="C070379",
        disease_id="MESH:D015431",
        gene_id="31",
        pathway_id="REACT:R-HSA-556833",
        names=["BAPTA-AM <test>", "ACACA", "Metabolism of lipids", "Weight Loss"],
        ids=["C070379", "31", "REACT:R-HSA-556833", "MESH:D015431"],
    )
    direct = Path_(
        kind="direct",
        drug_id="C070379",
        disease_id="MESH:D006973",
        gene_id="31",
        pathway_id=None,
        names=["BAPTA-AM", "ACACA", "Hypertension"],
        ids=["C070379", "31", "MESH:D006973"],
    )

    html_ind = mechanism_pipeline_html(indirect, "BAPTA-AM <test>", "Weight Loss")
    assert "GRAPH-SUPPORTED MECHANISM" in html_ind
    assert "03 &nbsp; PATHWAY" in html_ind
    assert "&lt;test&gt;" in html_ind

    html_dir = mechanism_pipeline_html(direct, "BAPTA-AM", "Hypertension")
    assert "02 &nbsp; GENE" in html_dir
    assert "03 &nbsp; DISEASE" in html_dir

    html_empty = mechanism_pipeline_html(None, "DrugA", "DisB")
    assert "No direct gene or gene" in html_empty


def test_supporting_pathways_and_multi_path_dot():
    p1 = Path_("indirect", "C1", "X1", "G1", "P1", ["D", "G1", "Broad", "X1"], ["C1", "G1", "P1", "X1"])
    p2 = Path_("indirect", "C1", "X1", "G2", "P2", ["D", "G2", "Specific", "X1"], ["C1", "G2", "P2", "X1"])
    p3 = Path_("direct", "C1", "X1", "G3", None, ["D", "G3", "X1"], ["C1", "G3", "X1"])
    sizes = {"P1": 500, "P2": 12}

    assert supporting_pathways([p1, p2, p3], sizes) == ["Specific", "Broad"]
    assert pick_representative_path([p1, p2, p3], sizes) == p2
    assert "Specific" in supporting_pathways_html(["Specific"])

    dot = multi_path_dot([p1, p2, p3], sizes)
    assert "digraph G" in dot
    assert "Specific" in dot
    assert "interacts with" in dot

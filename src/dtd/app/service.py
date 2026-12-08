"""Application logic for the Streamlit app, separated from the UI so it can be tested.

State is loaded once: the trained model, the February evidence graph, degree
context, and the known February pairs (so already-linked pairs can be hidden).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from dtd.evidence.context import DegreeContext, within_drug
from dtd.evidence.paths import EvidenceGraph
from dtd.explain.templates import DISCLAIMER, check_names, explain
from dtd.ingest.ctd import CHEM_DISEASE, resolve_path
from dtd.models.final_model import Scorer
from dtd.split.release import read_ctd

MAX_PATHS = 5000  # cap per pair for display speed; counts shown are capped


@dataclass
class AppState:
    scorer: Scorer
    graph: EvidenceGraph
    degree: DegreeContext
    known: dict[str, set[str]] = field(default_factory=dict)
    drug_names: dict[str, str] = field(default_factory=dict)  # prefixed id -> name


def load_state(artifacts: Path, feb_dir: Path, split_dir: Path) -> AppState:
    scorer = Scorer(artifacts)
    graph = EvidenceGraph.from_release(feb_dir)
    # Fill display names for chemicals/diseases that only appear in chem_disease
    # (no edges from chem_disease are ever added to the evidence graph).
    try:
        cd = read_ctd(resolve_path(feb_dir, CHEM_DISEASE), CHEM_DISEASE,
                      ("ChemicalID", "ChemicalName", "DiseaseID", "DiseaseName"))
        for ids, labels in ((cd.ChemicalID, cd.ChemicalName), (cd.DiseaseID, cd.DiseaseName)):
            for i, lbl in zip(ids.to_numpy(), labels.to_numpy()):
                if lbl:
                    graph.names.setdefault(i, lbl)
    except FileNotFoundError:
        pass
    degree = DegreeContext(feb_dir, split_dir)
    known: dict[str, set[str]] = {}
    for f in ("positives_train.csv", "positives_val.csv"):
        df = pd.read_csv(split_dir / f, dtype=str)
        for d, x in zip("D:" + df.drug, "X:" + df.disease):
            known.setdefault(d, set()).add(x)
    drug_names = {
        d: graph.name(d[2:]) for d in scorer.names if d.startswith("D:")
    }
    return AppState(scorer, graph, degree, known, drug_names)


def search_drugs(state: AppState, query: str, limit: int = 20) -> list[tuple[str, str]]:
    """Case-insensitive match on drug name or ID, among drugs the model can score."""
    q = query.strip().lower()
    if not q:
        return []
    hits = [(i, n) for i, n in state.drug_names.items()
            if q in n.lower() or q in i[2:].lower()]
    hits.sort(key=lambda t: (not t[1].lower().startswith(q), t[1].lower()))
    return hits[:limit]


def predict(state: AppState, drug_id: str, top_k: int = 20, hide_known: bool = True) -> dict:
    exclude = state.known.get(drug_id, set()) if hide_known else set()
    rows = within_drug(state.scorer, drug_id, state.degree, top_k=top_k, exclude=exclude)
    drug_name = state.drug_names.get(drug_id, drug_id)
    out = []
    for r in rows:
        raw_drug, raw_dis = drug_id[2:], r["disease_id"][2:]
        paths = state.graph.paths(raw_drug, raw_dis, max_paths=MAX_PATHS)
        dis_name = state.graph.name(raw_dis)
        text = explain(drug_name, dis_name, r["score"], paths,
                       pathway_size=state.graph.pathway_size)
        allowed = {n for p in paths for n in p.names} | {drug_name, dis_name}
        out.append({
            "rank": r["rank"],
            "disease": dis_name,
            "disease_id": raw_dis,
            "score": round(r["score"], 3),
            "top_percent_for_drug": round(100 * (1 - r["within_drug_percentile"]), 2),
            "degree_baseline_percentile": round(100 * r["degree_baseline_percentile"], 1),
            "direct_links": sum(p.kind == "direct" for p in paths),
            "gene_pathway_routes": sum(p.kind == "indirect" for p in paths),
            "explanation": text,
            "explanation_names_ok": check_names(text, allowed),
        })
    return {
        "drug": drug_name,
        "drug_id": drug_id[2:],
        "candidates_scored": len(state.scorer.diseases) - len(exclude),
        "known_pairs_hidden": len(exclude) if hide_known else 0,
        "rows": out,
        "disclaimer": DISCLAIMER,
    }


def _percent_top(scores: np.ndarray, value: float) -> float:
    """Percent of candidates that score at least as high as value."""
    return round(100.0 * float(np.mean(scores >= value)), 2)


def pair_detail(state: AppState, drug_id: str, disease_id: str) -> dict:
    """Everything shown for one drug-disease pair: rank, baseline, paths and explanation."""
    if disease_id not in state.scorer.index:
        raise KeyError(f"{disease_id} is not a disease node in the model")
    candidates = state.scorer.diseases
    scores = state.scorer.score(drug_id, candidates)
    this = float(state.scorer.score(drug_id, [disease_id])[0])
    base = np.array([state.degree.score(drug_id, x) for x in candidates])
    this_base = state.degree.score(drug_id, disease_id)

    raw_drug, raw_dis = drug_id[2:], disease_id[2:]
    paths = state.graph.paths(raw_drug, raw_dis, max_paths=MAX_PATHS)
    drug_name = state.drug_names.get(drug_id, drug_id)
    dis_name = state.graph.name(raw_dis)
    text = explain(drug_name, dis_name, this, paths, pathway_size=state.graph.pathway_size)
    allowed = {n for p in paths for n in p.names} | {drug_name, dis_name}
    return {
        "drug": drug_name,
        "disease": dis_name,
        "disease_id": raw_dis,
        "score": round(this, 3),
        "top_percent_for_drug": _percent_top(scores, this),
        "degree_baseline_score": this_base,
        "degree_baseline_top_percent": _percent_top(base, this_base),
        "known_in_february": disease_id in state.known.get(drug_id, set()),
        "paths": paths,
        "direct_links": sum(p.kind == "direct" for p in paths),
        "gene_pathway_routes": sum(p.kind == "indirect" for p in paths),
        "explanation": text,
        "explanation_names_ok": check_names(text, allowed),
        "disclaimer": DISCLAIMER,
    }


def disease_choices(state: AppState, drug_id: str) -> dict[str, str]:
    """Diseases to pick from for a drug: label -> prefixed disease id, excluding known pairs."""
    exclude = state.known.get(drug_id, set())
    out = {}
    for x in state.scorer.diseases:
        if x in exclude:
            continue
        out[f"{state.graph.name(x[2:])} ({x[2:]})"] = x
    return dict(sorted(out.items()))


def path_dot(path) -> str:
    """Graphviz source for one evidence path, colour-coded by node type."""
    colours = {"drug": "#dbeafe", "gene": "#dcfce7", "pathway": "#fef9c3", "disease": "#fee2e2"}
    kinds = ["drug", "gene", "disease"] if path.kind == "direct" else ["drug", "gene", "pathway", "disease"]
    hop_labels = ["drug-gene", "gene-disease"] if path.kind == "direct" else ["drug-gene", "gene-pathway", "pathway-disease"]
    lines = ['digraph G {', 'rankdir=LR;', 'node [shape=box style="rounded,filled" fontname="Helvetica" fontsize=11];',
             'edge [fontname="Helvetica" fontsize=9 color="#64748b"];']
    import textwrap
    for i, (kind, name) in enumerate(zip(kinds, path.names)):
        wrapped = textwrap.fill(name.replace('"', "'"), width=18).replace("\n", "\\n")
        lines.append(f'n{i} [label="{wrapped}\\n({kind})" fillcolor="{colours[kind]}"];')
    for i, hop in enumerate(hop_labels):
        lines.append(f'n{i} -> n{i + 1} [label="{hop}"];')
    lines.append("}")
    return "\n".join(lines)

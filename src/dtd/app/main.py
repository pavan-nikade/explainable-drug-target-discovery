"""Drug-disease evidence explorer (Streamlit).

Run from the project root:
    streamlit run src/dtd/app/main.py

Needs artifacts/final, data/raw_feb and data/processed/release_split on disk
(or downloads CTD data on startup when running in a fresh cloud environment).
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[2])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import pandas as pd
import streamlit as st

from dtd.app.bootstrap import data_ready, ensure_data
from dtd.app.diagrams import (
    confidence_label,
    mechanism_pipeline_html,
    supporting_pathways_html,
)
from dtd.app.reviews import STATUSES, apply_updates, load_reviews, review_lookup, save_reviews, status_counts
from dtd.app.service import (
    disease_choices,
    load_state,
    multi_path_dot,
    pair_detail,
    path_dot,
    pick_representative_path,
    predict,
    supporting_pathways,
)
from dtd.explain.templates import headline

_ROOT = Path.cwd() if (Path.cwd() / "artifacts/final").exists() else Path(__file__).resolve().parents[3]
ARTIFACTS = _ROOT / "artifacts/final"
FEB = _ROOT / "data/raw_feb"
SPLIT = _ROOT / "data/processed/release_split"
REVIEWS = _ROOT / "reviews/reviews.csv"

EXAMPLES = [
    ("C070379 (BAPTA-AM)", "C070379"),
    ("Aspirin", "D001241"),
    ("Metformin", "D008687"),
    ("Fluoxetine", "D005473"),
    ("Risperidone", "D018967"),
    ("Fluorouracil", "D005472"),
    ("Cisplatin", "D002945"),
    ("Doxorubicin", "D004317"),
    ("Tamoxifen", "D013629"),
    ("Atorvastatin", "D000069059"),
    ("Ibuprofen", "D007052"),
    ("Curcumin", "D003474"),
]

st.set_page_config(page_title="Explainable Drug Target Discovery", page_icon="🧬", layout="wide")


@st.cache_resource(show_spinner="Loading the model and the evidence graph (about 15 seconds)...")
def get_state():
    return load_state(ARTIFACTS, FEB, SPLIT)


def popularity_note(top_pct: float) -> str | None:
    if top_pct <= 1.0:
        return "Popularity alone ranks this pair in the top 1%, so it says little about this drug specifically."
    return None


def candidate_card(
    state,
    drug_id: str,
    detail: dict,
    reviewer: str,
    reviews_df: pd.DataFrame,
    key: str,
    rank_prefix: str = "",
) -> None:
    """Render one candidate card with mechanism graph pipeline, pathways, and review controls."""
    paths = detail["paths"]
    best_path = pick_representative_path(paths, state.graph.pathway_size)
    pw_chips = supporting_pathways(paths, state.graph.pathway_size, limit=6)
    conf_text, conf_color = confidence_label(detail["top_percent_for_drug"], detail["score"])

    with st.container(border=True):
        h_left, h_mid, h_right = st.columns([3.2, 1.5, 0.8], vertical_alignment="center")
        with h_left:
            st.markdown(f"### {rank_prefix}{detail['disease']}")
        with h_mid:
            st.html(
                f'<div style="display:flex;align-items:center;justify-content:flex-end;gap:8px;'
                f'font-family:system-ui,sans-serif;">'
                f'<span style="width:11px;height:11px;border-radius:50%;background:{conf_color};'
                f'display:inline-block;flex-shrink:0;"></span>'
                f'<span style="font-size:15px;font-weight:600;color:#F8FAFC;">{conf_text}</span>'
                f'</div>'
            )
        with h_right:
            st.markdown(f"### {detail['score']:.3f}")

        st.progress(min(max(float(detail["score"]), 0.0), 1.0))

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Top % for this drug", f"{detail['top_percent_for_drug']}%")
        c2.metric("Popularity top %", f"{detail['degree_baseline_top_percent']}%")
        c3.metric("Direct links", detail["direct_links"])
        c4.metric("Gene-pathway routes", detail["gene_pathway_routes"])

        note = popularity_note(detail["degree_baseline_top_percent"])
        if note:
            st.warning(note)
        if detail.get("known_in_february"):
            st.caption("This pair is already linked in the earlier CTD release.")

        col_left, col_right = st.columns([1.0, 1.45], gap="large")
        with col_left:
            st.markdown("#### :material/explore: Mechanistic Path")
            if best_path is not None:
                st.code(best_path.describe(), language=None)
            else:
                st.caption("No direct or indirect CTD path found for this pair.")

            st.markdown("#### :material/science: Supporting Pathways")
            st.html(supporting_pathways_html(pw_chips))

        with col_right:
            st.markdown("#### :material/hub: Discovered Mechanism Graph Pipeline")
            st.html(mechanism_pipeline_html(best_path, detail["drug"], detail["disease"]))

        if paths:
            with st.expander(f"Interactive evidence network ({len(paths)} total paths)", key=f"{key}-net-exp"):
                st.caption(headline(detail["disease"], paths))
                st.markdown("**Combined top evidence subgraph**")
                st.graphviz_chart(
                    multi_path_dot(paths, state.graph.pathway_size, max_paths=8),
                    width="stretch",
                )
                if len(paths) > 1:
                    preview_n = min(len(paths), 12)
                    path_idx = st.selectbox(
                        "Inspect individual path",
                        list(range(preview_n)),
                        format_func=lambda idx: f"Path {idx + 1}: {paths[idx].describe()}",
                        key=f"{key}-path-pick",
                    )
                    st.graphviz_chart(path_dot(paths[path_idx]), width="stretch")

        with st.expander("Plain-language explanation"):
            if detail["explanation_names_ok"]:
                st.write(detail["explanation"])
            else:
                st.error("The explanation failed the name check, so it is hidden.")

        with st.expander("Review details: status, source and note"):
            saved = review_lookup(reviews_df, drug_id).get(detail["disease_id"], {})
            status = st.selectbox(
                "Status",
                STATUSES,
                index=STATUSES.index(saved.get("status", "not yet reviewed")),
                key=f"{key}-status",
            )
            source = st.text_input(
                "Source link (paper or database entry)",
                value=saved.get("source_url", ""),
                key=f"{key}-source",
            )
            note_text = st.text_area("Note", value=saved.get("note", ""), key=f"{key}-note")
            if st.button("Save this review", key=f"{key}-save", type="primary"):
                updated = apply_updates(
                    reviews_df,
                    drug_id,
                    {detail["disease_id"]: {"status": status, "source_url": source, "note": note_text}},
                    reviewer,
                )
                save_reviews(REVIEWS, updated)
                st.success("Saved.")
                st.rerun()


def drug_options(state) -> dict[str, str]:
    """Label 'Name  (ID)' -> prefixed drug id, sorted by name, for the drug list."""
    ordered = sorted(state.drug_names.items(), key=lambda t: t[1].lower())
    return {f"{name}  ({did[2:]})": did for did, name in ordered}


def pick_example(label: str) -> None:
    """Runs before the page is redrawn, so the drug list can be set safely."""
    st.session_state["drug_pick"] = label


def start_screen(options: dict[str, str]) -> None:
    st.caption("Choose a drug from the list above (type to narrow it), or pick an example below.")
    by_id = {did[2:]: label for label, did in options.items()}
    cols = st.columns(4)
    shown = 0
    for btn_label, raw_id in EXAMPLES:
        label = by_id.get(raw_id)
        if label is None:
            continue
        cols[shown % 4].button(
            btn_label,
            key=f"ex-{raw_id}",
            width="stretch",
            on_click=pick_example,
            args=(label,),
        )
        shown += 1


def _secret_data_url() -> str | None:
    try:
        return st.secrets.get("DTD_DATA_URL")
    except Exception:
        return None


def _ensure_data_ready() -> bool:
    if data_ready(FEB, SPLIT):
        return True
    st.title("Explainable Drug Target Discovery")
    with st.status("Preparing CTD knowledge graph and split data (first run only)...", expanded=True) as status:
        try:
            ensure_data(FEB, SPLIT, data_url=_secret_data_url(), progress=st.write)
            status.update(label="CTD data ready.", state="complete", expanded=False)
            return True
        except Exception as exc:
            status.update(label="Could not prepare CTD data automatically.", state="error")
            st.error(
                f"Startup data download failed: {exc}\n\n"
                "To run locally, rebuild `data/` with `python scripts/prepare_data.py --downloads <folder> --out data`, "
                "or set `DTD_DATA_URL` in Streamlit secrets / environment variables."
            )
            return False


def main() -> None:
    if not _ensure_data_ready():
        return
    state = get_state()
    options = drug_options(state)

    st.title("🧬 Explainable Drug Target Discovery")
    st.subheader("Knowledge Graph + Machine Learning + Mechanistic Reasoning")
    st.caption(
        "Research leads from curated CTD associations (earlier release). "
        "They are not evidence that a drug treats a disease."
    )

    with st.sidebar:
        st.header("Settings")
        reviewer = st.text_input("Your name (saved with each review)", placeholder="for example: Pavan")
        hide_known = st.toggle("Hide pairs already linked in CTD", value=True)
        top_k = st.slider("Candidates to rank", 5, 50, 20)
        cards_to_show = st.slider("Mechanism cards & graphs to show", 1, 20, 5)
        st.divider()
        st.caption(f"{len(state.drug_names):,} drugs and {len(state.scorer.diseases):,} diseases in the model.")
        st.caption(
            "Source: Comparative Toxicogenomics Database (CTD), http://ctdbase.org/. "
            "Cite CTD in any publication that uses these results."
        )

    choice = st.selectbox(
        f"Select a drug ({len(options):,} available). Type a name or CTD ID to narrow the list.",
        list(options),
        index=None,
        placeholder="Type a drug name or CTD ID (e.g. C070379, Aspirin, Metformin)",
        key="drug_pick",
    )
    if choice is None:
        st.info("Pick a drug to see ranked disease hypotheses and mechanism graph pipelines.")
        start_screen(options)
        return
    drug_id = options[choice]

    tab_rank, tab_pair, tab_method = st.tabs(["Ranked candidates", "Check one disease", "How this works"])
    reviews_df = load_reviews(REVIEWS)

    with tab_rank:
        result = predict(state, drug_id, top_k=top_k, hide_known=hide_known)
        rows = result["rows"]
        st.success(f"Discovery completed for **{result['drug']}**")

        shown_cards = rows[: min(cards_to_show, len(rows))]
        best_score = rows[0]["score"] if rows else 0.0
        total_paths = sum(r["direct_links"] + r["gene_pathway_routes"] for r in shown_cards)

        m1, m2, m3 = st.columns(3)
        m1.metric("Diseases Shown", len(rows))
        m2.metric("Best Score", f"{best_score:.3f}")
        m3.metric("Evidence Paths (top cards)", f"{total_paths:,}")
        st.caption(
            f"Scored {result['candidates_scored']:,} diseases; "
            f"{result['known_pairs_hidden']} already-linked pairs hidden. "
            "Ranks compare diseases for this drug only."
        )

        st.divider()

        for row in shown_cards:
            candidate_card(
                state,
                drug_id,
                row,
                reviewer,
                reviews_df,
                key=f"card-{drug_id}-{row['disease_id']}",
                rank_prefix=f"{row['rank']}. ",
            )

        with st.expander("Ranked table, batch review editing & CSV export", expanded=False):
            lookup = review_lookup(reviews_df, drug_id)
            shown_status = [lookup.get(r["disease_id"], {}).get("status", "not yet reviewed") for r in rows]
            reviewed_here = sum(s != "not yet reviewed" for s in shown_status)
            totals = status_counts(reviews_df)

            st.markdown(f"**{result['drug']}**: {reviewed_here} of {len(rows)} candidates shown are reviewed.")
            cols = st.columns(len(STATUSES))
            cols[0].metric("Reviewed (all drugs)", sum(totals.values()))
            for i, status in enumerate(totals, start=1):
                cols[i].metric(status.capitalize(), totals[status])

            table = pd.DataFrame([{
                "disease_id": r["disease_id"],
                "Rank": r["rank"],
                "Disease": r["disease"],
                "Score": r["score"],
                "Top % for this drug": r["top_percent_for_drug"],
                "Direct links": r["direct_links"],
                "Gene-pathway routes": r["gene_pathway_routes"],
                "Review status": status,
            } for r, status in zip(rows, shown_status)])
            edited = st.data_editor(
                table,
                key=f"table-{drug_id}-{hide_known}-{top_k}",
                hide_index=True,
                width="stretch",
                column_order=[
                    "Rank",
                    "Disease",
                    "Score",
                    "Top % for this drug",
                    "Direct links",
                    "Gene-pathway routes",
                    "Review status",
                ],
                disabled=["Rank", "Disease", "Score", "Top % for this drug", "Direct links", "Gene-pathway routes"],
                column_config={"Review status": st.column_config.SelectboxColumn(options=STATUSES, required=True)},
            )
            if st.button("Save statuses from the table"):
                updates = {
                    row["disease_id"]: {"status": row["Review status"]}
                    for _, row in edited.iterrows()
                    if row["Review status"] != lookup.get(row["disease_id"], {}).get("status", "not yet reviewed")
                }
                if updates:
                    save_reviews(REVIEWS, apply_updates(reviews_df, drug_id, updates, reviewer))
                    st.rerun()
                st.caption("No changes to save.")
            st.download_button(
                "Download this table (CSV)",
                edited.drop(columns=["disease_id"]).to_csv(index=False).encode("utf-8"),
                file_name=f"candidates_{result['drug_id']}.csv",
                mime="text/csv",
            )

    with tab_pair:
        choices = disease_choices(state, drug_id)
        dis_query = st.text_input("Filter diseases", placeholder="for example: seizure, asthma", key="dis-filter")
        filtered = [k for k in choices if dis_query.lower() in k.lower()][:300] if dis_query else list(choices)[:300]
        if not filtered:
            st.info("No disease matches. Try another word.")
        else:
            dis_label = st.selectbox("Disease", filtered, key="pair-dis")
            detail = pair_detail(state, drug_id, choices[dis_label])
            candidate_card(state, drug_id, detail, reviewer, reviews_df, key="pair")

    with tab_method:
        st.markdown(
            "**What the numbers mean**\n\n"
            "- **Top % for this drug:** every candidate disease is scored for the drug; this shows how high the chosen "
            "disease ranks among them.\n"
            "- **Popularity top %:** the same ranking using only how many connections each drug and disease "
            "have. A very low top % (top 1%) means popularity alone explains the candidate.\n"
            "- **Evidence paths:** routes through curated CTD data (drug to gene to disease, or drug to gene to "
            "pathway to disease). Every hop exists in the data.\n\n"
            "**What this is not.** A candidate is a research lead, not evidence of benefit, safety or dosing. "
            "Models trained on earlier data can miss new findings, and curated databases are incomplete.\n\n"
            "**Method.** Node2Vec-style random walks on the earlier CTD release, then a Random Forest on drug and "
            "disease embeddings, trained on earlier-release pairs and tested on associations first recorded in the "
            "later release."
        )

    st.divider()
    st.caption("This system generates graph-based research hypotheses and does not provide clinical recommendations.")


main()

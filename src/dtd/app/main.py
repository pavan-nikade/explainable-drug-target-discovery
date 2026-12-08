"""Drug-disease evidence explorer (Streamlit).

Run from the project root:
    streamlit run src/dtd/app/main.py

Needs artifacts/final, data/raw_feb and data/processed/release_split on disk.
"""

import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[2])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import pandas as pd
import streamlit as st

from dtd.app.bootstrap import data_ready, ensure_data
from dtd.app.reviews import STATUSES, apply_updates, load_reviews, review_lookup, save_reviews, status_counts
from dtd.app.service import disease_choices, load_state, pair_detail, path_dot, predict, search_drugs
from dtd.explain.templates import headline

_ROOT = Path.cwd() if (Path.cwd() / "artifacts/final").exists() else Path(__file__).resolve().parents[3]
ARTIFACTS = _ROOT / "artifacts/final"
FEB = _ROOT / "data/raw_feb"
SPLIT = _ROOT / "data/processed/release_split"
REVIEWS = _ROOT / "reviews/reviews.csv"

EXAMPLES = ["aspirin", "metformin", "fluoxetine", "risperidone", "fluorouracil", "cisplatin",
            "doxorubicin", "tamoxifen", "atorvastatin", "simvastatin", "valproic acid", "lithium",
            "dexamethasone", "prednisone", "hydroxychloroquine", "methotrexate", "captopril",
            "losartan", "amlodipine", "propranolol", "warfarin", "ibuprofen", "acetaminophen",
            "digoxin", "nicotine", "caffeine", "quercetin", "resveratrol", "curcumin", "genistein"]

st.set_page_config(page_title="Drug-disease evidence explorer", page_icon="🧬", layout="wide")


@st.cache_resource(show_spinner="Loading the model and the evidence graph (about 15 seconds)...")
def get_state():
    return load_state(ARTIFACTS, FEB, SPLIT)


def popularity_note(pct: float) -> str | None:
    if pct >= 99:
        return "Popularity alone ranks this pair in the top 1%, so it says little about this drug specifically."
    return None


def candidate_card(state, drug_id: str, row: dict, reviewer: str, reviews_df: pd.DataFrame, key: str) -> None:
    detail = pair_detail(state, drug_id, "X:" + row["disease_id"])
    st.markdown(f"#### {detail['drug']}  →  {detail['disease']}")
    st.info(headline(detail["disease"], detail["paths"]))
    note = popularity_note(detail["degree_baseline_top_percent"])
    if note:
        st.warning(note)
    if detail["known_in_february"]:
        st.caption("This pair is already linked in the earlier CTD release.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Top % for this drug", f"{detail['top_percent_for_drug']}%")
    c2.metric("Popularity (degree) top %", f"{detail['degree_baseline_top_percent']}%")
    c3.metric("Direct links", detail["direct_links"])
    c4.metric("Gene-pathway routes", detail["gene_pathway_routes"])

    with st.expander("Full plain-English explanation"):
        st.write(detail["explanation"])
        if not detail["explanation_names_ok"]:
            st.error("The explanation failed the name check, so it is hidden.")

    paths = detail["paths"]
    if paths:
        with st.expander(f"Evidence diagrams ({len(paths)} paths)"):
            draw_n = (
                1
                if len(paths) == 1
                else st.slider("Paths to draw", 1, min(len(paths), 10), min(len(paths), 3),
                               key=f"{key}-draw")
            )
            for i, p in enumerate(paths[:draw_n], start=1):
                st.caption(f"Path {i}")
                st.graphviz_chart(path_dot(p), width="stretch")

    with st.expander("Review details: status, source and note"):
        saved = review_lookup(reviews_df, drug_id).get(row["disease_id"], {})
        status = st.selectbox("Status", STATUSES, index=STATUSES.index(saved.get("status", "not yet reviewed")),
                              key=f"{key}-status")
        source = st.text_input("Source link (paper or database entry)", value=saved.get("source_url", ""),
                               key=f"{key}-source")
        note_text = st.text_area("Note", value=saved.get("note", ""), key=f"{key}-note")
        if st.button("Save this review", key=f"{key}-save", type="primary"):
            updated = apply_updates(reviews_df, drug_id,
                                    {row["disease_id"]: {"status": status, "source_url": source, "note": note_text}},
                                    reviewer)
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
    by_name = {label.split("  (")[0].lower(): label for label in options}
    cols = st.columns(6)
    for i, name in enumerate(EXAMPLES):
        label = by_name.get(name)
        if label is None:
            continue
        cols[i % 6].button(name.title(), key=f"ex-{name}", width="stretch",
                           on_click=pick_example, args=(label,))


def _secret_data_url() -> str | None:
    try:
        return st.secrets.get("DTD_DATA_URL")
    except Exception:
        return None


def _ensure_data_ready() -> bool:
    if data_ready(FEB, SPLIT):
        return True
    st.title("Drug-disease evidence explorer")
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

    st.title("Drug-disease evidence explorer")
    st.caption("Research leads from curated CTD associations (earlier release). "
               "They are not evidence that a drug treats a disease.")

    with st.sidebar:
        st.header("Settings")
        reviewer = st.text_input("Your name (saved with each review)", placeholder="for example: Pavan")
        hide_known = st.toggle("Hide pairs already linked in CTD", value=True)
        top_k = st.slider("Candidates to show", 5, 50, 20)
        st.divider()
        st.caption(f"{len(state.drug_names):,} drugs and {len(state.scorer.diseases):,} diseases in the model.")
        st.caption("Source: Comparative Toxicogenomics Database (CTD), http://ctdbase.org/. "
                   "Cite CTD in any publication that uses these results.")

    st.subheader("Choose a drug")
    choice = st.selectbox(
        f"Drug ({len(options):,} available). Type a name or CTD ID to narrow the list.",
        list(options), index=None, placeholder="Type a drug name, or scroll the list", key="drug_pick")
    if choice is None:
        st.info("Pick a drug to see its candidate diseases. Only drugs with February evidence can be scored.")
        start_screen(options)
        return
    drug_id = options[choice]

    tab_rank, tab_pair, tab_method = st.tabs(["Ranked candidates", "Check one disease", "How this works"])
    reviews_df = load_reviews(REVIEWS)

    with tab_rank:
        result = predict(state, drug_id, top_k=top_k, hide_known=hide_known)
        lookup = review_lookup(reviews_df, drug_id)
        shown_status = [lookup.get(r["disease_id"], {}).get("status", "not yet reviewed") for r in result["rows"]]
        reviewed_here = sum(s != "not yet reviewed" for s in shown_status)
        totals = status_counts(reviews_df)

        with st.container(border=True):
            st.markdown(f"**{result['drug']}**: {reviewed_here} of {len(result['rows'])} candidates shown are reviewed.")
            cols = st.columns(len(STATUSES) - 1 + 1)
            cols[0].metric("Reviewed (all drugs)", sum(totals.values()))
            for i, status in enumerate(totals, start=1):
                cols[i].metric(status.capitalize(), totals[status])
            st.caption(f"Scored {result['candidates_scored']:,} diseases; "
                       f"{result['known_pairs_hidden']} already-linked pairs hidden. "
                       "Ranks compare diseases for this drug only.")

        table = pd.DataFrame([{
            "disease_id": r["disease_id"],
            "Rank": r["rank"],
            "Disease": r["disease"],
            "Top % for this drug": r["top_percent_for_drug"],
            "Review status": status,
        } for r, status in zip(result["rows"], shown_status)])
        edited = st.data_editor(
            table,
            key=f"table-{drug_id}-{hide_known}-{top_k}",
            hide_index=True,
            width="stretch",
            column_order=["Rank", "Disease", "Top % for this drug", "Review status"],
            disabled=["Rank", "Disease", "Top % for this drug"],
            column_config={"Review status": st.column_config.SelectboxColumn(options=STATUSES, required=True)},
        )
        if st.button("Save statuses from the table"):
            updates = {row["disease_id"]: {"status": row["Review status"]} for _, row in edited.iterrows()
                       if row["Review status"] != lookup.get(row["disease_id"], {}).get("status", "not yet reviewed")}
            if updates:
                save_reviews(REVIEWS, apply_updates(reviews_df, drug_id, updates, reviewer))
                st.rerun()
            st.caption("No changes to save.")
        st.download_button("Download this table (CSV)",
                           edited.drop(columns=["disease_id"]).to_csv(index=False).encode("utf-8"),
                           file_name=f"candidates_{result['drug_id']}.csv", mime="text/csv")

        st.subheader("Look at one candidate")
        names = [f"{r['rank']}. {r['disease']}" for r in result["rows"]]
        if names:
            picked = st.selectbox("Candidate", names, key="rank-pick")
            candidate_card(state, drug_id, result["rows"][names.index(picked)], reviewer, reviews_df, key="rank")

    with tab_pair:
        choices = disease_choices(state, drug_id)
        dis_query = st.text_input("Filter diseases", placeholder="for example: seizure, asthma", key="dis-filter")
        filtered = [k for k in choices if dis_query.lower() in k.lower()][:300] if dis_query else list(choices)[:300]
        if not filtered:
            st.info("No disease matches. Try another word.")
        else:
            dis_label = st.selectbox("Disease", filtered, key="pair-dis")
            row = {"disease_id": choices[dis_label][2:], "rank": 0, "disease": dis_label}
            candidate_card(state, drug_id, row, reviewer, reviews_df, key="pair")

    with tab_method:
        st.markdown(
            "**What the numbers mean**\n\n"
            "- **Top % for this drug:** every candidate disease is scored for the drug; this shows how high the chosen "
            "disease ranks among them.\n"
            "- **Popularity (degree) top %:** the same ranking using only how many connections each drug and disease "
            "have. A high value means popularity alone explains the candidate.\n"
            "- **Evidence paths:** routes through curated CTD data (drug to gene to disease, or drug to gene to "
            "pathway to disease). Every hop exists in the data.\n\n"
            "**What this is not.** A candidate is a research lead, not evidence of benefit, safety or dosing. "
            "Models trained on earlier data can miss new findings, and curated databases are incomplete.\n\n"
            "**Method.** Node2Vec-style random walks on the earlier CTD release, then a Random Forest on drug and "
            "disease embeddings, trained on earlier-release pairs and tested on associations first recorded in the "
            "later release."
        )


main()

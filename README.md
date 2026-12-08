# Explainable Drug-Disease Discovery on CTD

Ranks candidate diseases for a given drug on a biomedical knowledge graph from the [Comparative Toxicogenomics Database (CTD)](http://ctdbase.org/), using random-walk embeddings (Node2Vec) and a Random Forest classifier, paired with hop-verified graph evidence paths and a Streamlit explorer.

> **Disclaimer:** This project generates computational research hypotheses from curated CTD associations. Predicted rankings and graph paths are **not** evidence of therapeutic efficacy, safety, or dosing, and must not be used for clinical decisions.

---

## Architecture

```mermaid
flowchart LR
    CTD["CTD Releases<br/>(Earlier: Jan-Feb 2026 | Later: Oct 2026)"] --> Ingest["Schema & Provenance Checks<br/>(src/dtd/ingest)"]
    Ingest --> Split["Temporal Split<br/>(src/dtd/split)<br/>35,503 train / 3,945 val / 416 test"]
    Ingest --> Graph["Evidence Graph<br/>(drug-gene, gene-disease,<br/>gene-pathway, disease-pathway)"]
    Graph --> Walks["Node2Vec Random Walks<br/>(5 walks x 30, 64-dim Word2Vec)<br/>Pairs excluded from walks"]
    Walks --> RF["Random Forest<br/>(200 trees, min_samples_leaf=5)"]
    Split --> RF
    RF --> Rank["Within-Drug Ranking<br/>+ Degree Baseline Context"]
    Graph --> Paths["Hop-Verified Evidence Paths<br/>(drug -> gene -> disease,<br/>drug -> gene -> pathway -> disease)"]
    Rank --> App["Streamlit Explorer<br/>(src/dtd/app/main.py)"]
    Paths --> App
```

---

## Dataset & Provenance

- **Source:** Comparative Toxicogenomics Database (CTD), `http://ctdbase.org/`.
- **Temporal split:**
  - **Earlier release (train + validation):** CTD reports dated **29 January 2026** and **26 February 2026** (`39,448` therapeutic drug–disease pairs: `35,503` train, `3,945` validation).
  - **Later release (test):** CTD reports dated **29 October 2026** (`416` newly recorded therapeutic pairs absent from the earlier release; `22` earlier pairs dropped).
- **Filter:** Only `DirectEvidence == "therapeutic"` chemical–disease associations are used as labels. Drug–disease edges are excluded from the message-passing and walk graph.
- **Provenance:** Every CTD file must include its `# Report created:` header (`src/dtd/ingest/provenance.py`). Snapshot report dates are recorded in [`data/MANIFEST.json`](data/MANIFEST.json), and checksums are in [`checksums_raw.sha256`](checksums_raw.sha256) and [`checksums_release_split.sha256`](checksums_release_split.sha256).
- **Why raw CTD CSVs are not in Git:** In line with CTD's citation and redistribution guidelines, `data/raw_feb/` is excluded from version control. When running in a fresh cloud environment (such as Streamlit Community Cloud), [`src/dtd/app/bootstrap.py`](src/dtd/app/bootstrap.py) automatically downloads and filters the public CTD reports (or extracts a configured `DTD_DATA_URL` bundle) and rebuilds the split at startup.

### CTD Citation & Licence Obligations
Please cite CTD in any publication, app, or derivative work that uses these results:
> Davis AP, Wiegers TC, Johnson RJ, Sciaky D, Wiegers J, Mattingly CJ. *Comparative Toxicogenomics Database (CTD): update 2023.* Nucleic Acids Research.

---

## Evaluation Results

All metrics use the fixed temporal split across **five seeds** (`13, 21, 34, 55, 89`), reported as mean ± sample SD (full details in [`docs/results.md`](docs/results.md)):

| Model | AUROC (1:1) | AUPRC (1:100) | Warm AUROC (1:1) |
|---|---:|---:|---:|
| **Node2Vec + Random Forest (primary, pairs excluded)** | **0.888 ± 0.003** | **0.212 ± 0.014** | **0.889 ± 0.005** |
| RGCN, main (pairs excluded from graph) | 0.798 ± 0.010 | 0.076 ± 0.006 | 0.803 ± 0.009 |
| RGCN, halves (train pairs split) | 0.830 ± 0.010 | 0.080 ± 0.013 | 0.856 ± 0.008 |
| RGCN, all (ablation: train pairs in graph) | 0.867 ± 0.005 | 0.088 ± 0.009 | 0.882 ± 0.005 |
| Degree baseline (fixed) | 0.785 | 0.068 | 0.886 |

---

## Explainability Methodology & Limitations

- **Hop-verified paths:** For every candidate pair, [`EvidenceGraph`](src/dtd/evidence/paths.py) finds direct (`drug -> gene -> disease`) and indirect (`drug -> gene -> pathway -> disease`) routes and verifies every hop against the earlier-release graph.
- **Guarded templates:** Plain-English explanations in [`src/dtd/explain/templates.py`](src/dtd/explain/templates.py) are generated from templates filled only with computed names and numbers, verified by `check_names` and `check_numbers`.
- **Within-drug ranking:** Random Forest probabilities saturate for well-connected compounds, so scores are ranked **within each drug** only and paired with each candidate's **degree-baseline top %** (`deg(drug) * deg(disease)`). Candidates at ≥ 99% popularity are flagged.
- **Faithfulness finding (negative / inconclusive):** Retraining experiments removing evidence nodes vs. random control nodes (`docs/faithfulness_protocol.md`, `docs/results.md`) gave `p = 0.86` (one-sided Wilcoxon, 10 pairs), because retraining variance (`0.061`) exceeded the mean difference. **Evidence paths show what exists in the curated graph, not causal reasons for the model's score.**
- **Pathway-size sensitivity:** Filtering out broad pathways (> 200 genes) left top-3 evidence pathways identical for 96.4% of pairs with indirect evidence and produced metrics within seed variance (AUROC `0.890 ± 0.004`).

---

## Quick Start

### 1. Install (Python 3.11+)

`artifacts/final/model.joblib` (93.4 MB) is stored with Git LFS and saved with `scikit-learn==1.9.1`.

```bash
git lfs install
git clone https://github.com/pavan-nikade/explainable-drug-target-discovery.git
cd explainable-drug-target-discovery

python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Run Tests

```bash
pytest -q
```

### 3. Run the Streamlit App

```bash
streamlit run src/dtd/app/main.py
```

If `data/raw_feb/` is already present locally, the app loads immediately. If `data/` is absent (for example in a fresh cloud deployment), the app downloads the public CTD reports (or extracts `DTD_DATA_URL` if configured) and builds the split automatically on first run.

To rebuild `data/` from your own dated CTD downloads:

```bash
python scripts/prepare_data.py --downloads path/to/downloads --out data
```

See [`QUICKSTART.md`](QUICKSTART.md) for full reproduction commands (Node2Vec seeds, RGCN, and final model training).

---

## Deploying to Streamlit Community Cloud

1. Ensure Git LFS is enabled on the repository (`artifacts/final/model.joblib` is tracked via `.gitattributes`).
2. Create a new app on [Streamlit Community Cloud](https://share.streamlit.io/) pointing to:
   - **Repository:** `pavan-nikade/explainable-drug-target-discovery`
   - **Main file path:** `src/dtd/app/main.py`
   - **Python version:** `3.11`
3. Optional: to pin an exact `data/raw_feb` + `data/processed/release_split` archive instead of streaming the latest CTD reports on first boot, set `DTD_DATA_URL` in Streamlit App Secrets.

---

## Project Layout

```text
├── artifacts/final/        # Frozen model.joblib (Git LFS), vectors.npy, names.json, meta.json
├── data/MANIFEST.json      # CTD snapshot report dates (raw CSVs gitignored)
├── docs/                   # Evaluation results, faithfulness protocol, ranking notes, draft write-up
├── results/                # Saved seed evaluation JSONs and literature sheet
├── reviews/reviews.csv     # First-pass literature verification notes
├── scripts/                # Data prep, seed runners, leaf-size selection, faithfulness script
├── src/dtd/
│   ├── app/                # Streamlit UI, app service, startup data bootstrap, review persistence
│   ├── eval/               # Degree baseline and ranking metrics
│   ├── evidence/           # EvidenceGraph paths, within-drug context, faithfulness checks
│   ├── explain/            # Template explanations with name & number checks
│   ├── graph/              # Shared node indexing & message edge loader
│   ├── ingest/             # CTD schema validation & report-date provenance
│   ├── models/             # Node2Vec+RF, final_model Scorer, RGCN comparison
│   └── split/              # Temporal & release splits
└── tests/                  # Unit, split, evidence, faithfulness, RGCN, and bootstrap tests
```

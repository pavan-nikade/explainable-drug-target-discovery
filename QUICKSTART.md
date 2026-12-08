# Quick start

Explainable drug-disease discovery on CTD. Read `README.md` for the design and `docs/` for the decisions.

## 1. Install

Python 3.11 or newer.

    python -m venv .venv
    source .venv/bin/activate        (Windows: .venv\Scripts\activate)
    pip install -e ".[dev]"
    pip install torch                (optional, only for the RGCN models)

## 2. Check the tests

    pytest -q

Expected: all pass, with 1 skipped if torch is not installed.

## 3. Run the app (uses the included trained model)

The app needs three things, all included or built in step 4:
- `artifacts/final/` (the trained model, included)
- `data/raw_feb/` (the February graph, see step 4)
- `data/processed/release_split/` (included)

    streamlit run src/dtd/app/main.py

## 4. Rebuild the February data from your CTD downloads

Put the original CTD files you downloaded in one folder, with their names as downloaded:
- `CTD_chem_gene_ixns.zip`
- `CTD_curated_chemicals_diseases.csv`
- `CTD_curated_genes_diseases.csv`
- `CTD_genes_pathways.csv`
- `CTD_diseases_pathways.csv`

Then run:

    python scripts/prepare_data.py --downloads <your-folder> --out data

The script refuses any file without its `# Report created` header, and writes `data/MANIFEST.json` with each file's date.

## 5. Reproduce the results

Model comparison (Node2Vec + Random Forest, five seeds):

    python -m dtd.models.node2vec_rf --seed 13 --out results/node2vec_rf_seed13.json

(repeat with seeds 21, 34, 55, 89)

RGCN (needs torch and a GPU is recommended):

    python -m dtd.models.rgcn --feb data/raw_feb --split data/processed/release_split --out results/rgcn.json

Retrain the final model from scratch (about 5 minutes):

    python -m dtd.models.final_model --seed 13

## Notes

- Each run takes about 4 minutes on one CPU for Node2Vec, and 6 minutes on a GPU for RGCN.
- `data/raw_oct/` is only needed to rebuild the October test pairs. The included split already contains them.
- Citation: CTD, http://ctdbase.org/. Cite CTD in any publication or app that uses these results.

## Literature reviews in the app

In the **Ranked candidates** table, set a review status for each candidate, add a source link and a note, then click **Save review changes**. Enter your name in the sidebar first, so each review records who made it.

Reviews are stored in `reviews/reviews.csv`. Keep this file when you move or update the project, since it holds the literature work. Statuses: *not yet reviewed*, *reported in literature*, *not found*, *contradicted*.

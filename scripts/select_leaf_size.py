"""Choose the random forest's minimum leaf size on validation pairs, to reduce score saturation.

Embeddings come from walks that exclude every drug-disease pair, so they carry no
validation labels. Only the forest is refit here, on training pairs. The October
test pairs are not used.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from dtd.eval.baselines import auroc, average_precision
from dtd.graph.common import DISEASE, DRUG, Index
from dtd.split.temporal import sample_negatives

ART = Path("artifacts/final")
SPLIT = Path("data/processed/release_split")
vectors = np.load(ART / "vectors.npy")
names = json.loads((ART / "names.json").read_text())
index = {n: i for i, n in enumerate(names)}

def load(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return "D:" + df.drug.to_numpy(), "X:" + df.disease.to_numpy()

tr_d, tr_x = load(SPLIT / "positives_train.csv")
va_d, va_x = load(SPLIT / "positives_val.csv")
vn_d, vn_x = load(SPLIT / "negatives_val_r1.csv")
known = set(zip(np.concatenate([tr_d, va_d]).tolist(), np.concatenate([tr_x, va_x]).tolist()))
rng = np.random.default_rng(13)
drug_u = np.array([n for n in names if n.startswith(DRUG)], dtype=object)
dis_u = np.array([n for n in names if n.startswith(DISEASE)], dtype=object)
neg = sample_negatives(drug_u, dis_u, known, len(tr_d), rng)
ng_d = np.array([d for d, _ in neg], dtype=object)
ng_x = np.array([x for _, x in neg], dtype=object)

def feats(d, x):
    di = [index[v] for v in d]
    xi = [index[v] for v in x]
    return np.hstack([vectors[di], vectors[xi]])

X = np.vstack([feats(tr_d, tr_x), feats(ng_d, ng_x)])
y = np.concatenate([np.ones(len(tr_d)), np.zeros(len(neg))])
# Validation negatives may name drugs or diseases the artifact index never saw.
# Those pairs cannot be scored, so they are dropped and the count is recorded.
keep = np.array([(d in index) and (x in index) for d, x in zip(vn_d, vn_x)])
dropped_negatives = int((~keep).sum())
vn_d, vn_x = vn_d[keep], vn_x[keep]
Xv = feats(np.concatenate([va_d, vn_d]), np.concatenate([va_x, vn_x]))
yv = np.concatenate([np.ones(len(va_d)), np.zeros(len(vn_d))])
print("validation negatives dropped (unseen node):", dropped_negatives, "kept:", len(vn_d), flush=True)

rows = []
for leaf in (1, 5, 20):
    t0 = time.time()
    clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=leaf, random_state=13, n_jobs=1)
    clf.fit(X, y)
    s = clf.predict_proba(Xv)[:, 1]
    rows.append({
        "min_samples_leaf": leaf,
        "val_auroc": round(auroc(s, yv), 4),
        "val_auprc": round(average_precision(s, yv), 4),
        "share_scores_ge_0.99": round(float(np.mean(s >= 0.99)), 4),
        "distinct_scores": int(len(np.unique(np.round(s, 6)))),
        "seconds": round(time.time() - t0, 1),
    })
    print(rows[-1], flush=True)
Path("results/leaf_size_validation.json").write_text(json.dumps(
    {"dropped_validation_negatives": dropped_negatives, "rows": rows}, indent=2))
print("LEAF_DONE")

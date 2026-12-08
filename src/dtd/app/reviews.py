"""Literature-review records for candidate pairs, stored in a CSV file.

One row per (drug, disease) pair that has been reviewed. Only the review fields are
stored; scores and evidence are always recomputed from the model and the data.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

STATUSES = ["not yet reviewed", "reported in literature", "not found", "contradicted"]
COLUMNS = ["drug_id", "disease_id", "status", "source_url", "note", "reviewed_by", "reviewed_at"]


def load_reviews(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for col in COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df[COLUMNS]


def save_reviews(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df[COLUMNS].to_csv(path, index=False)


def review_lookup(df: pd.DataFrame, drug_id: str) -> dict[str, dict]:
    """disease_id -> review fields, for one drug."""
    sub = df[df.drug_id == drug_id]
    return {r["disease_id"]: r for r in sub.to_dict("records")}


def merge_edits(df: pd.DataFrame, drug_id: str, edits: pd.DataFrame, reviewer: str,
                now: datetime | None = None) -> pd.DataFrame:
    """Apply edited rows for one drug. Rows for other drugs are untouched.

    edits must have columns disease_id, status, source_url, note.
    """
    now = now or datetime.now(timezone.utc)
    stamp = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    bad = sorted(set(edits.status) - set(STATUSES))
    if bad:
        raise ValueError(f"Unknown status values: {bad}")
    out = df[df.drug_id != drug_id].copy()
    rows = []
    for rec in edits.to_dict("records"):
        status = rec["status"]
        keep_untouched = status == "not yet reviewed" and not rec["source_url"] and not rec["note"]
        if keep_untouched:
            continue
        rows.append({
            "drug_id": drug_id,
            "disease_id": rec["disease_id"],
            "status": status,
            "source_url": rec["source_url"],
            "note": rec["note"],
            "reviewed_by": reviewer or "anonymous",
            "reviewed_at": stamp,
        })
    return pd.concat([out, pd.DataFrame(rows, columns=COLUMNS)], ignore_index=True)


def status_counts(df: pd.DataFrame) -> dict[str, int]:
    counts = df.status.value_counts().to_dict() if len(df) else {}
    return {s: int(counts.get(s, 0)) for s in STATUSES if s != "not yet reviewed"}


def apply_updates(df: pd.DataFrame, drug_id: str, updates: dict[str, dict], reviewer: str,
                  now: datetime | None = None) -> pd.DataFrame:
    """Change some candidates for one drug and keep the rest of that drug's saved reviews.

    updates maps disease_id to a dict with any of: status, source_url, note.
    """
    existing = review_lookup(df, drug_id)
    rows = []
    for disease_id in set(existing) | set(updates):
        base = {"status": "not yet reviewed", "source_url": "", "note": ""}
        for k in base:
            base[k] = existing.get(disease_id, {}).get(k, base[k])
        base.update(updates.get(disease_id, {}))
        rows.append({"disease_id": disease_id, **base})
    edits = pd.DataFrame(rows, columns=["disease_id", "status", "source_url", "note"])
    return merge_edits(df, drug_id, edits, reviewer, now)

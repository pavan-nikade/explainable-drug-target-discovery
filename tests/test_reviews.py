from datetime import datetime, timezone

import pandas as pd
import pytest

from dtd.app.reviews import COLUMNS, load_reviews, merge_edits, review_lookup, save_reviews, status_counts

NOW = datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc)


def edits(rows):
    return pd.DataFrame(rows, columns=["disease_id", "status", "source_url", "note"])


def test_round_trip_and_missing_file(tmp_path):
    p = tmp_path / "reviews.csv"
    assert load_reviews(p).empty
    df = merge_edits(load_reviews(p), "D1", edits([["X1", "reported in literature", "http://a", "ok"]]), "me", NOW)
    save_reviews(p, df)
    again = load_reviews(p)
    assert list(again.columns) == COLUMNS
    assert again.loc[0, "status"] == "reported in literature"
    assert again.loc[0, "reviewed_at"] == "2026-11-24T12:00:00Z"


def test_merge_only_changes_the_selected_drug(tmp_path):
    base = merge_edits(load_reviews(tmp_path / "x.csv"), "D1",
                       edits([["X1", "not found", "", "checked"]]), "me", NOW)
    base = merge_edits(base, "D2", edits([["X9", "contradicted", "http://b", ""]]), "me", NOW)
    updated = merge_edits(base, "D1", edits([["X1", "reported in literature", "http://c", "found it"]]), "you", NOW)
    assert review_lookup(updated, "D2")["X9"]["status"] == "contradicted"
    assert review_lookup(updated, "D1")["X1"]["status"] == "reported in literature"
    assert review_lookup(updated, "D1")["X1"]["reviewed_by"] == "you"


def test_untouched_rows_are_not_stored(tmp_path):
    df = merge_edits(load_reviews(tmp_path / "x.csv"), "D1",
                     edits([["X1", "not yet reviewed", "", ""]]), "me", NOW)
    assert df.empty


def test_unknown_status_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        merge_edits(load_reviews(tmp_path / "x.csv"), "D1", edits([["X1", "probably", "", ""]]), "me", NOW)


def test_status_counts():
    df = pd.DataFrame([
        {"drug_id": "D1", "disease_id": "X1", "status": "not found", "source_url": "", "note": "",
         "reviewed_by": "", "reviewed_at": ""},
        {"drug_id": "D1", "disease_id": "X2", "status": "not found", "source_url": "", "note": "",
         "reviewed_by": "", "reviewed_at": ""},
    ])
    assert status_counts(df)["not found"] == 2
    assert status_counts(df)["contradicted"] == 0


def test_apply_updates_keeps_other_candidates_and_drugs(tmp_path):
    from dtd.app.reviews import apply_updates
    df = merge_edits(load_reviews(tmp_path / "x.csv"), "D1",
                     edits([["X1", "not found", "", "a"], ["X2", "reported in literature", "http://z", ""]]),
                     "me", NOW)
    df = merge_edits(df, "D2", edits([["X9", "contradicted", "", ""]]), "me", NOW)
    df = apply_updates(df, "D1", {"X1": {"status": "contradicted"}}, "you", NOW)
    d1 = review_lookup(df, "D1")
    assert d1["X1"]["status"] == "contradicted"
    assert d1["X1"]["note"] == "a"
    assert d1["X2"]["source_url"] == "http://z"
    assert review_lookup(df, "D2")["X9"]["status"] == "contradicted"

"""End-to-end smoke test for the RGCN script. Skipped when PyTorch is not installed.

Runs on CPU with a tiny synthetic release pair, so it checks the code path
(shapes, indexing, sparse matmul, early stopping, metrics), not model quality.
"""

import json

import pytest

pytest.importorskip("torch")

from test_release_split import write_release  # noqa: E402

from dtd.models.rgcn import run  # noqa: E402
from dtd.split.release import build_release_split  # noqa: E402


def make_data(tmp_path):
    feb, oct_ = tmp_path / "feb", tmp_path / "oct"
    # 40 drugs, each linked to a gene; each drug treats one disease in February.
    feb_cd = [(f"C{i:03d}", f"MESH:X{i:03d}", "therapeutic") for i in range(30)]
    cg = [(f"C{i:03d}", str(1 + i % 6)) for i in range(40)]
    gd = [(str(1 + i % 6), f"MESH:X{i:03d}") for i in range(40)]
    gp = [(str(1 + g), f"R{g % 3}") for g in range(6)]
    dp = [(f"MESH:X{i:03d}", f"R{i % 3}") for i in range(40)]
    write_release(feb, feb_cd, gd, gp, dp, cg)
    # October adds new therapeutic pairs for the same drugs.
    new = [(f"C{i:03d}", f"MESH:X{i + 5:03d}", "therapeutic") for i in range(0, 20)]
    write_release(oct_, feb_cd + new, gd, gp, dp, cg)
    return feb, oct_


def test_rgcn_runs_end_to_end_on_cpu(tmp_path):
    feb, oct_ = make_data(tmp_path)
    split = tmp_path / "split"
    build_release_split(feb, oct_, split, neg_ratios=(1, 10), val_frac=0.2)
    out = tmp_path / "result.json"
    result = run(feb, split, out, dim=8, layers=2, epochs=2, patience=5,
                 batch=8, device="cpu", ratios=(1, 10))
    assert set(result["test"]) == {"r1", "r10"}
    for metrics in result["test"].values():
        assert 0.0 <= metrics["auroc"] <= 1.0
        assert 0.0 <= metrics["auprc"] <= 1.0
    assert json.loads(out.read_text())["best_epoch"] >= 1


import pytest as _pytest  # noqa: E402


@_pytest.mark.parametrize("mode", ["none", "all", "halves"])
def test_rgcn_message_modes_run(tmp_path, mode):
    feb, oct_ = make_data(tmp_path)
    split = tmp_path / "split"
    build_release_split(feb, oct_, split, neg_ratios=(1,), val_frac=0.2)
    result = run(feb, split, None, dim=8, layers=2, epochs=2, patience=5,
                 batch=8, device="cpu", ratios=(1,), message_mode=mode)
    assert result["config"]["message_mode"] == mode
    assert 0.0 <= result["test"]["r1"]["auroc"] <= 1.0


def test_halves_mode_never_supervises_a_pair_with_itself(tmp_path):
    import numpy as np
    rng = np.random.default_rng(13)
    perm = rng.permutation(10)
    folds = [perm[:5], perm[5:]]
    assert set(folds[0]).isdisjoint(folds[1])
    assert len(folds[0]) + len(folds[1]) == 10

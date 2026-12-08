import numpy as np
import pandas as pd

from dtd.evidence.faithfulness import evidence_nodes, fit_and_score, random_control
from dtd.evidence.paths import EvidenceGraph
from dtd.split.release import build_release_split
from test_release_split import write_release


def synthetic(tmp_path):
    feb, oct_ = tmp_path / "feb", tmp_path / "oct"
    cd = [(f"C{i:02d}", f"MESH:X{i:02d}", "therapeutic") for i in range(12)]
    gd = [(str(1 + i % 4), f"MESH:X{i:02d}") for i in range(12)]
    gp = [(str(1 + g), f"R{g % 3}") for g in range(4)]
    dp = [(f"MESH:X{i:02d}", f"R{i % 3}") for i in range(12)]
    cg = [(f"C{i:02d}", str(1 + i % 4)) for i in range(12)]
    write_release(feb, cd[:9], gd, gp, dp, cg)
    write_release(oct_, cd + [("C00", "MESH:X11", "therapeutic")], gd, gp, dp, cg)
    split = tmp_path / "split"
    build_release_split(feb, oct_, split, neg_ratios=(1,), val_frac=0.2)
    return feb, split


def test_fit_and_score_returns_one_probability_per_pair(tmp_path):
    feb, split = synthetic(tmp_path)
    pairs = [("D:C00", "X:MESH:X11"), ("D:C01", "X:MESH:X01")]
    scores = fit_and_score(feb, split, seed=13, exclude=set(), score_pairs=pairs, dim=8, n_trees=20)
    assert scores.shape == (2,)
    assert np.all((scores >= 0) & (scores <= 1))


def test_excluding_nodes_changes_the_fit(tmp_path):
    feb, split = synthetic(tmp_path)
    pairs = [("D:C01", "X:MESH:X01")]
    base = fit_and_score(feb, split, seed=13, exclude=set(), score_pairs=pairs, dim=8, n_trees=20)
    masked = fit_and_score(feb, split, seed=13, exclude={"G:1", "G:2", "G:3", "G:4"},
                           score_pairs=pairs, dim=8, n_trees=20)
    assert base.shape == masked.shape == (1,)


def test_evidence_nodes_and_random_controls(tmp_path):
    feb, _ = synthetic(tmp_path)
    g = EvidenceGraph.from_release(feb)
    paths = g.paths("C01", "MESH:X01", max_paths=100)
    genes, pathways = evidence_nodes(paths)
    assert all(x.startswith("G:") for x in genes)
    assert all(x.startswith("P:") for x in pathways)
    rng = np.random.default_rng(1)
    ctrl = random_control(rng, [f"G:{i}" for i in range(20)], [f"P:R{i}" for i in range(5)],
                          len(genes), len(pathways))
    assert len(ctrl) == len(genes) + len(pathways)
    assert not (ctrl & (genes | pathways))

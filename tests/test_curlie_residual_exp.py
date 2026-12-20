"""Small unit tests for helpers in experiments.campaign2.curlie_residual_exp."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.campaign2 import curlie_residual_exp as rx  # noqa: E402


def test_mi_feature_vs_bins_independent_vs_correlated():
    rng = np.random.default_rng(0)
    n, F = 8000, 4
    X = sp.csr_matrix((rng.random((n, F)) < 0.5).astype(np.float32))
    XT = X.T.tocsr()
    indep_bins = rng.integers(0, 4, size=n)
    mi_indep = rx._mi_feature_vs_bins(XT, indep_bins, n)
    assert mi_indep.shape == (F,)
    assert np.all(mi_indep >= 0) and np.all(mi_indep < 0.02)
    # feature 0 determines the residual bin exactly -> MI = ln 2 (max for binary)
    corr_bins = X[:, 0].toarray().ravel().astype(int) * 2 + rng.integers(0, 2, size=n)
    mi_corr = rx._mi_feature_vs_bins(XT, corr_bins, n)
    assert mi_corr[0] == np.float64(mi_corr[0])
    assert abs(mi_corr[0] - np.log(2)) < 0.02
    assert mi_corr[0] > 10 * float(np.median(mi_indep))


def test_stratified_train_subset_size_and_determinism():
    y = np.repeat(np.arange(14), 100)
    y = np.concatenate([y, y])
    idx1 = rx.stratified_train_subset(y, n_total=700, seed=42)
    idx2 = rx.stratified_train_subset(y, n_total=700, seed=42)
    assert idx1.size == 700 and np.array_equal(idx1, idx2)
    assert np.array_equal(idx1, np.sort(idx1)) and np.unique(idx1).size == 700
    counts = np.bincount(y[idx1], minlength=14)
    assert counts.min() >= 45 and counts.max() <= 55  # proportional (~50/class)


def test_build_semantic_aggregate():
    H = np.array([
        [1, 0, 0, 0],
        [0, 1, 1, 0],
        [1, 1, 0, 1],
    ], dtype=np.float32)
    # cols 0,1 -> class 0; col 2 -> class 1; col 3 -> class 2
    meta_expected = [0, 0, 1, 2]
    df = rx.build_semantic_aggregate(H, tree_idx=[0, 1, 2, 3], meta_by_col=meta_expected)
    assert df.shape == (3, 28)
    assert "sem_c00_hit" in df.columns and "sem_c00_weight" in df.columns
    assert df["sem_c00_hit"].tolist() == [1.0, 1.0, 1.0]
    assert np.allclose(df["sem_c00_weight"].to_numpy(), np.log1p([1, 1, 2]))
    assert df["sem_c01_hit"].tolist() == [0.0, 1.0, 0.0]
    assert np.allclose(df["sem_c01_weight"].to_numpy(), np.log1p([0, 1, 0]))
    assert df["sem_c02_hit"].tolist() == [0.0, 0.0, 1.0]
    # empty class -> zeros
    assert df["sem_c13_hit"].sum() == 0.0 and df["sem_c13_weight"].sum() == 0.0


def test_residual_bin_ids():
    r = np.array([-0.9, -0.4, 0.1, 0.8])
    assert rx._residual_bin_ids(r).tolist() == [0, 1, 2, 3]

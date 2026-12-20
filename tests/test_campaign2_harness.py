"""Tests for the Phase 2 Round 1 generic baseline harness."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

from experiments.campaign2 import harness as H  # noqa: E402


@pytest.fixture(scope="module")
def syn():
    return H.load_toy_synthetic(n=240, seed=0)


# --------------------------------------------------------------------------
# dataset interface
# --------------------------------------------------------------------------
def test_make_dataset_auto_inference():
    df = pd.DataFrame({
        "id": ["a", "b", "c", "d"],
        "text": ["invoice pay", "holiday trip", "pay invoice", "trip holiday"],
        "url": ["https://pay.example/a", "https://shop.example/b",
                "https://pay.example/c", "https://shop.example/d"],
        "host": ["pay.example", "shop.example", "pay.example", "shop.example"],
        "amount": [10.0, 2.0, 9.0, 3.0],
        "group": ["g1", "g1", "g2", "g2"],
        "time": [1, 2, 3, 4],
        "embedding": [np.array([1.0, 2.0]), np.array([0.0, 1.0]),
                      np.array([1.0, 3.0]), np.array([0.0, 0.0])],
        "label": [1, 0, 1, 0],
    })
    ds = H.make_dataset("auto", df, group_col="group", time_col="time", id_col="id")
    assert ds.text_cols == ["text", "url", "host"]
    assert ds.num_cols == ["amount"]
    assert ds.emb_cols == []
    assert ds.n_rows == 4 and ds.n_classes == 2
    assert list(ds.y) == [1, 0, 1, 0]
    assert ds.embedding_matrix().shape == (4, 2)
    assert ds.summary()["n_pos"] == 2


def test_load_toy_digits():
    ds = H.load_toy_digits()
    assert ds.n_rows == 1797 and ds.n_classes == 10
    assert len(ds.num_cols) == 64 and ds.text_cols == []


def test_unknown_dataset_raises():
    with pytest.raises(ValueError):
        H.load_dataset("definitely_not_a_dataset")


# --------------------------------------------------------------------------
# splits
# --------------------------------------------------------------------------
def test_stratified_folds_partition_and_determinism(syn):
    folds = H.make_folds(syn.y, strategy="stratified", n_splits=5, seed=42)
    assert len(folds) == 5
    covered = np.concatenate([va for _, va in folds])
    assert np.array_equal(np.sort(covered), np.arange(syn.n_rows))
    for tr, va in folds:
        assert set(tr).isdisjoint(set(va))
        assert len(tr) + len(va) == syn.n_rows
    folds2 = H.make_folds(syn.y, strategy="stratified", n_splits=5, seed=42)
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(folds, folds2))


def test_group_folds_entity_disjoint(syn):
    groups = syn.df[syn.group_col].to_numpy()
    folds = H.make_folds(syn.y, strategy="group", n_splits=4, seed=42, groups=groups)
    assert len(folds) == 4
    covered = np.concatenate([va for _, va in folds])
    assert np.array_equal(np.sort(covered), np.arange(syn.n_rows))
    for tr, va in folds:
        assert set(groups[tr]).isdisjoint(set(groups[va]))
    with pytest.raises(ValueError):
        H.make_folds(syn.y, strategy="group", n_splits=4)


def test_time_folds_no_future_leakage(syn):
    time = syn.df[syn.time_col].to_numpy()
    folds = H.make_folds(syn.y, strategy="time", n_splits=3, seed=42, time=time)
    assert len(folds) == 3
    seen_val = []
    for tr, va in folds:
        assert time[tr].max() <= time[va].min()
        seen_val.append(va)
    covered = np.sort(np.concatenate(seen_val))
    assert covered.size < syn.n_rows  # initial warm-up block is never evaluated
    assert covered.size + int(syn.n_rows / 4) == syn.n_rows
    with pytest.raises(ValueError):
        H.make_folds(syn.y, strategy="time", n_splits=3)


# --------------------------------------------------------------------------
# CV runner
# --------------------------------------------------------------------------
def test_run_cv_core_models_and_comparisons(syn):
    res = H.run_cv(
        syn, ["majority", "num_lr", "tfidf_lr", "emb_lr"], n_splits=3, seed=42,
        metric="auto", bootstrap_B=2000, reference="majority",
    )
    assert res["config"]["metric"] == "roc_auc"
    assert res["config"]["metrics_version"] == "v2"
    assert res["n_eval"] == syn.n_rows
    for m in ["majority", "num_lr", "tfidf_lr", "emb_lr"]:
        assert m in res["models"]
        pt = res["models"][m]["point"]
        assert pt["value"] is not None
        ci = res["models"][m]["ci"]
        assert ci["ci_low"] <= ci["ci_high"]
    # majority predicts fold-local class priors (~constant -> AUC near 0.5)
    assert res["models"]["majority"]["point"]["value"] == pytest.approx(0.5, abs=0.03)
    # learned baselines should beat constant scores on the synthetic fixture
    assert res["models"]["num_lr"]["point"]["value"] > 0.6
    assert res["models"]["tfidf_lr"]["point"]["value"] > 0.7
    assert res["comparisons"]["num_lr-majority"]["delta"] > 0.1
    assert set(res["comparisons"]) == {"num_lr-majority", "tfidf_lr-majority", "emb_lr-majority"}
    # sanitised payload is strict-JSON readable
    payload = H.to_jsonable(res)
    assert json.loads(json.dumps(payload, allow_nan=False))["config"]["models"] == [
        "majority", "num_lr", "tfidf_lr", "emb_lr"]


def test_run_cv_group_split_symbolic_bootstrap(syn):
    res = H.run_cv(
        syn, ["majority", "num_lr"], split="group", n_splits=4, seed=42,
        metric="accuracy", bootstrap_B=2000, reference="majority",
    )
    assert res["config"]["resample"] == "group"
    assert res["config"]["metric"] == "accuracy"
    assert res["models"]["majority"]["point"]["n_groups"] == syn.df[syn.group_col].nunique()
    assert res["comparisons"]["num_lr-majority"]["n_groups"] == syn.df[syn.group_col].nunique()


def test_run_cv_time_split_eval_mask(syn):
    res = H.run_cv(
        syn, ["majority"], split="time", n_splits=3, seed=42,
        metric="accuracy", bootstrap_B=2000,
    )
    assert res["n_eval"] == syn.n_rows - syn.n_rows // 4
    assert res["comparisons"] == {}


def test_run_cv_text_xgb_strong_and_multiclass_digits():
    # fast text XGB path with a miniature tree budget override
    syn = H.load_toy_synthetic(n=160, seed=1)
    params = {"strong": {"n_estimators": 10}}
    res = H.run_cv(syn, ["majority", "strong"], n_splits=2, seed=42,
                   bootstrap_B=2000, reference="majority", model_params=params)
    assert res["models"]["strong"]["point"]["value"] > 0.6
    assert res["config"]["model_params"]["strong"]["char"] is True
    # multiclass numeric baseline on sklearn digits (subset for speed)
    digits = H.load_toy_digits()
    sub = H.make_dataset(
        "digits_sub", digits.df.groupby("label", group_keys=False).head(30).reset_index(drop=True),
        label_col="label", text_cols=[], num_cols=digits.num_cols, id_col="id",
    )
    res2 = H.run_cv(sub, ["majority", "num_lr"], n_splits=2, seed=42,
                    metric="auto", bootstrap_B=2000, reference="majority")
    assert res2["config"]["metric"] == "macro_f1"
    assert res2["models"]["num_lr"]["point"]["value"] > res2["models"]["majority"]["point"]["value"]
    assert res2["models"]["num_lr"]["point"]["value"] > 0.6


def test_run_cv_errors(syn):
    with pytest.raises(ValueError):
        H.run_cv(syn, ["nope"])
    with pytest.raises(ValueError):
        H.run_cv(syn, ["majority"], metric="roc_auc", bootstrap_B=100)
    no_emb = H.make_dataset(
        "no_emb", syn.df.drop(columns=["embedding"]), label_col="label",
        text_cols=["text"], num_cols=["amount"], group_col="group", time_col="time",
    )
    with pytest.raises(ValueError):
        H.run_cv(no_emb, ["emb_lr"])


def test_cli_main_writes_json(tmp_path, syn):
    out = tmp_path / "run.json"
    payload = H.main([
        "--dataset", "toy_synthetic",
        "--model", "majority,num_lr",
        "--n-splits", "2",
        "--bootstrap", "2000",
        "--limit", "160",
        "--out", str(out),
    ])
    assert out.exists()
    loaded = json.loads(out.read_text())
    assert loaded["harness"] == "campaign2.harness"
    assert set(loaded["config"]["models"]) == {"majority", "num_lr"}
    assert loaded["config"]["reference"] == "majority"
    assert "num_lr-majority" in loaded["comparisons"]
    assert payload["dataset"]["n_rows"] == 160

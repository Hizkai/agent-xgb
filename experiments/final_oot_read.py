"""Final milestone · single OOT / test read (Go/No-Go North Star).

!! OOT READ BUDGET: total 2 reads for the whole project.  Read #1 was the
   baseline milestone (reports/baseline.md, oot_read_count=1).  This script
   performs the FINAL read (#2) exactly once.  DO NOT RUN `--execute` twice.

Workflow (safe):
  1. `uv run python -m experiments.final_oot_read --dry-run`
       - builds and caches test/oot FEATURES (events only; never reads
         test/oot flags), trains the models, predicts, validates shapes,
         exercises the evaluator contract on train OOF, writes
         results/final_oot_read_dryrun.json (aggregate-only diagnostics).
  2. `uv run python -m experiments.final_oot_read --execute`
       - reuses the cached features, reads test/oot flags ONCE, evaluates:
         * final models: B3 (seed taxonomy) + baselines B0 / B1 / B2b
         * OOT (North Star) and test: ROC-AUC, AP, Recall@K, single-model CI
           (B=5000), paired ΔCI (B3−B1, B3−B2b, B3−B0, B2b−B1, B2b−B0; B=5000)
         * R1 user-disjoint probe: models trained on one half of train users,
           scoring the OTHER half's test/oot rows (each row scored by a model
           that never saw that user) — auxiliary, B=2000.
       - writes results/final_oot_read.json (atomic), appends the read ledger.
       - refuses to run again if results/final_oot_read.json exists.

Constraints:
  * frozen protocol docs/metrics.md v1 (XGB params, seed 42, bootstrap 20261220).
  * all features/rules fit on train only (vocab, taxonomy restricted to train hosts).
  * test/oot users are 100% train-overlapping -> external AUC mixes known-user
    recognition + label persistence; NOT a generalisation estimate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb

from agentxgb import BOOTSTRAP_SEED, SEED, baselines as B, data, evaluation, rsi
from agentxgb import features as F
from agentxgb import taxonomy as tx
from experiments import common
from experiments import w3common as W

MODELS = ("B3", "B1", "B2b", "B0")
PAIRS_PRIMARY = (("B3", "B1"), ("B3", "B2b"), ("B3", "B0"), ("B2b", "B1"), ("B2b", "B0"))
PAIRS_DISJOINT = (("B3", "B1"), ("B3", "B2b"), ("B3", "B0"))
B_FINAL = 5000
B_AUX = 2000
CACHE_DIR = common.W4_CACHE
FEAT_CACHE_META = CACHE_DIR / "final_feat_meta.json"


def _log(msg: str) -> None:
    W.log("FINAL", msg)


def frame_digest(df: pd.DataFrame) -> str:
    arr = np.ascontiguousarray(df.to_numpy(dtype=np.float64))
    h = hashlib.sha256()
    h.update(json.dumps(list(df.columns)).encode())
    h.update(str(arr.shape).encode())
    h.update(arr.tobytes())
    return h.hexdigest()[:16]


def load_train_frames():
    ids, y = common.load_train_labels()
    feats = common.load_features("full")
    if feats is None:
        raise SystemExit("missing .cache/w4 train features; run experiments.exp_robustness --build-only")
    frames = {m: feats[m].reindex(ids) for m in ("B0", "B1", "B2b")}
    tax = W.train_taxonomy()
    base = W.load_base("train")
    X_main, X_tag, X_b0, units = W.b3_train_features(tax=tax, base=base, ids=ids)
    frames["B3"] = X_main
    return ids, y, frames, tax


def _feature_cache_paths(split: str) -> dict[str, Path]:
    return {m: CACHE_DIR / f"final_feat_{split}_{m}.parquet" for m in MODELS}


def build_or_load_split_features(split: str, tax: tx.Taxonomy, rebuild: bool = False):
    """Features for test/oot (events only — NEVER reads flags)."""
    ids = sorted(data.load_split(split).select("sample_id").to_pandas()["sample_id"].tolist())
    paths = _feature_cache_paths(split)
    meta_all = json.loads(FEAT_CACHE_META.read_text()) if FEAT_CACHE_META.exists() else {}
    cached_digests = meta_all.get(split, {})
    if not rebuild and all(p.exists() for p in paths.values()) and len(cached_digests) == len(MODELS):
        frames = {}
        ok = True
        for m in MODELS:
            df = pd.read_parquet(paths[m])
            df = df.set_index("sample_id")
            if df.index.to_list() != ids:
                ok = False
                break
            frames[m] = df.astype(np.float64)
        if ok:
            digests = {m: frame_digest(frames[m]) for m in MODELS}
            if digests == cached_digests:
                return frames, ids, {"cached": True, "feature_digests": digests}

    _log(f"building features for split={split} (events only, no flags) ...")
    t0 = time.time()
    vocab = json.loads((common.RESULTS_DIR / "baseline.json").read_text())["vocab"]
    base_feats = B.build_features(split, vocab)  # B0 / B1 / B2b (events only)
    frames = {m: base_feats[m].reindex(ids).astype(np.float64) for m in ("B0", "B1", "B2b")}
    _log(f"  baselines features: {time.time()-t0:.1f}s")
    t1 = time.time()
    base = F.as_sessionized(split)
    units = tx.unit_table(base)
    X_tag = F.build_tag_features(base, tax, F.DEFAULT_TEMPLATES, F.DEFAULT_WINDOWS,
                                 sample_ids=ids, units=units)
    frames["B3"] = frames["B0"].join(X_tag).astype(np.float64)
    _log(f"  B3 tag features: {time.time()-t1:.1f}s cols={frames['B3'].shape[1]}")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for m in MODELS:
        frames[m].reset_index().to_parquet(paths[m], index=False)
    digests = {m: frame_digest(frames[m]) for m in MODELS}
    meta_all[split] = digests
    FEAT_CACHE_META.write_text(json.dumps(meta_all, indent=2))
    return frames, ids, {"cached": False, "feature_digests": digests,
                         "build_seconds": round(time.time() - t0, 1)}


def _fit(X: pd.DataFrame, y: np.ndarray) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(**B.XGB_PARAMS).fit(X, y)


def _predict(model: xgb.XGBClassifier, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X)[:, 1].astype(np.float64)


def _fold_map(ids_train: list[str], folds) -> dict[str, int]:
    out = {}
    for k, (_, va) in enumerate(folds):
        for i in va:
            out[ids_train[int(i)]] = k
    return out


def fit_and_predict_all(ids_train, y_train, train_frames, splits_feats, folds):
    """Full-train models + user-disjoint fold-half models; predictions only."""
    log = _log
    full_scores = {}
    disjoint_scores = {}
    fmap = _fold_map(ids_train, folds)
    for split, (feats, ids) in splits_feats.items():
        full_scores[split] = {}
        disjoint_scores[split] = {}
    for m in MODELS:
        Xtr = train_frames[m]
        model = _fit(Xtr, y_train)
        for split, (feats, ids) in splits_feats.items():
            full_scores[split][m] = _predict(model, feats[m])
        # user-disjoint: fit on each fold half, score rows of users in the other half
        fold_models = {}
        for k, (tr, _va) in enumerate(folds):
            fold_models[k] = _fit(Xtr.iloc[tr], y_train[tr])
        for split, (feats, ids) in splits_feats.items():
            fold_of = np.array([fmap.get(s, -1) for s in ids])
            if (fold_of < 0).any():
                log(f"WARNING: {m} {split}: {(fold_of < 0).sum()} unseen users (not in train)")
            scores = np.full(len(ids), np.nan, dtype=float)
            for k, mk in fold_models.items():
                rows = np.where(fold_of == k)[0]
                if rows.size == 0:
                    continue
                scores[rows] = _predict(mk, feats[m].iloc[rows])
            disjoint_scores[split][m] = scores
    return full_scores, disjoint_scores


def _eval_block(y, ids, scores: dict[str, np.ndarray], pairs, B: int, seed: int) -> dict:
    out = {"n": int(len(y)), "n_pos": int(y.sum()),
           "models": {}, "comparisons": {}}
    for m in MODELS:
        s = scores[m]
        ok = np.isfinite(s)
        if not ok.all():
            raise AssertionError(f"non-finite scores for {m} ({(~ok).sum()})")
        point = evaluation.evaluate(y, s, ids)
        ci = W.bootstrap_single_auc(y, s, ids, B=B, seed=seed)
        out["models"][m] = {
            "metrics": W.compact_metrics(point),
            "single_ci": {
                "roc_auc": {"ci_low": ci["ci_low"], "ci_high": ci["ci_high"], "se": ci["se"],
                            "B": ci["B"], "seed": ci["seed"], "n_skipped": ci["n_skipped"]},
            },
        }
    for a, b in pairs:
        d = W.paired(y, scores[a], scores[b], ids, B=B, seed=seed)
        out["comparisons"][f"{a}-{b}"] = W.compact_delta(
            d, metrics=("roc_auc", "average_precision", "recall_at_1pct", "recall_at_2pct",
                        "recall_at_5pct", "recall_at_100"))
    out["bootstrap"] = {"B": B, "seed": seed}
    return out


def prepare_predictions(rebuild_features: bool = False):
    t0 = time.time()
    ids_tr, y_tr, train_frames, tax = load_train_frames()
    folds = common.make_folds(y_tr)
    _log("train features loaded; building/loading test/oot features (events only) ...")
    splits_feats = {}
    feat_meta = {}
    for split in ("test", "oot"):
        frames, ids, info = build_or_load_split_features(split, tax, rebuild=rebuild_features)
        splits_feats[split] = (frames, ids)
        feat_meta[split] = info
        _log(f"  {split}: ids={len(ids)} feature_meta={info}")
    _log("fitting full-train + user-disjoint models and predicting ...")
    full_scores, disjoint_scores = fit_and_predict_all(
        ids_tr, y_tr, train_frames, splits_feats, folds)
    # user overlap metadata (ids only, from events metadata; no flags)
    train_id_set = set(ids_tr)
    overlap = {
        split: {
            "n_split": len(ids),
            "n_overlap_with_train": int(sum(1 for s in ids if s in train_id_set)),
            "n_unseen": int(sum(1 for s in ids if s not in train_id_set)),
        } for split, (_frames, ids) in splits_feats.items()
    }
    return {
        "prep_seconds": round(time.time() - t0, 1),
        "feature_meta": feat_meta,
        "overlap": overlap,
        "splits_feats": splits_feats,
        "full_scores": full_scores,
        "disjoint_scores": disjoint_scores,
        "ids_train": ids_tr, "y_train": y_tr,
        "tax_version": tax.version,
    }


def _score_summary(scores: dict[str, np.ndarray]) -> dict:
    out = {}
    for m, s in scores.items():
        v = s[np.isfinite(s)]
        out[m] = {"n": int(v.size), "min": float(v.min()), "max": float(v.max()),
                  "mean": float(v.mean()), "std": float(v.std())}
    return out


def dry_run(rebuild_features: bool = False) -> dict:
    t0 = time.time()
    prep = prepare_predictions(rebuild_features=rebuild_features)
    out = {
        "meta": {
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "mode": "dry-run",
            "flags_read": {"test": False, "oot": False},
            "oot_read_count": 1,
            "note": "dry-run never reads test/oot flags; only events-based features + models + train-OOF evaluator sanity",
            "prep_seconds": prep["prep_seconds"],
            "feature_meta": prep["feature_meta"],
            "overlap": prep["overlap"],
            "taxonomy_version": prep["tax_version"],
            "runtime_seconds": None,
        },
        "predictions_aggregate_only": {
            split: _score_summary(prep["full_scores"][split]) for split in ("test", "oot")
        },
        "user_disjoint_predictions_aggregate_only": {
            split: _score_summary(prep["disjoint_scores"][split]) for split in ("test", "oot")
        },
        "evaluator_sanity_on_train": {},
    }
    # sanity: contract check with frozen evaluator on train OOF of B1 (no test/oot labels)
    import numpy as np
    ids = prep["ids_train"]
    y = prep["y_train"]
    feats = common.load_features("full")
    b1_oof = common.oof_predict(feats["B1"].reindex(ids), y, common.make_folds(y))
    met = evaluation.evaluate(y, b1_oof, ids)
    d = evaluation.paired_delta(y, b1_oof, b1_oof, ids, B=2000, seed=BOOTSTRAP_SEED)
    ci = W.bootstrap_single_auc(y, b1_oof, ids, B=50, seed=BOOTSTRAP_SEED)
    assert abs(d["delta"]["roc_auc"]) < 1e-12
    assert "roc_auc" in met and met["metrics_version"] == evaluation.METRICS_VERSION
    out["evaluator_sanity_on_train"] = {
        "B1_train_oof_auc": met["roc_auc"],
        "paired_delta_self_zero": d["delta"]["roc_auc"] == 0.0,
        "single_ci_smoke_ok": bool(math.isfinite(ci["ci_low"]) and math.isfinite(ci["ci_high"])),
    }
    out["meta"]["runtime_seconds"] = round(time.time() - t0, 1)
    common.write_json(common.RESULTS_DIR / "final_oot_read_dryrun.json", out)
    _log(f"dry-run OK ({out['meta']['runtime_seconds']}s); wrote results/final_oot_read_dryrun.json")
    _log(f"overlap metadata: {json.dumps(out['meta']['overlap'])}")
    # restore empty R1 line for readability? none
    return out


def _ledger_path() -> Path:
    return common.RESULTS_DIR / "oot_read_ledger.jsonl"


def _append_ledger(entry: dict) -> None:
    p = _ledger_path()
    p.parent.mkdir(exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _read_split_flags(split: str, expected_ids: list[str]) -> np.ndarray:
    lab = data.load_labels(split).sort("sample_id")  # evaluator-only label read (FINAL, once)
    got = lab["sample_id"].to_list()
    if got != expected_ids:
        raise AssertionError(f"{split}: label ids misaligned with feature ids")
    return lab["flag"].to_numpy().astype(np.int64)


def execute(rebuild_features: bool = False, allow_reread: bool = False) -> dict:
    out_path = common.RESULTS_DIR / "final_oot_read.json"
    if out_path.exists() and not allow_reread:
        raise SystemExit(
            "results/final_oot_read.json already exists — refusing to re-read OOT/test flags. "
            "OOT budget is 2 reads total (baseline=1; this final read=2).")
    t0 = time.time()

    # 1) compute everything that does not need labels (features/models/predictions)
    prep = prepare_predictions(rebuild_features=rebuild_features)

    # 2) ledger + single label read (test, oot)
    prev_oot_reads = 1  # baseline milestone (reports/baseline.md, baseline.json oot_read_count=1)
    prev_test_reads = 1
    existing_ledger = []
    if _ledger_path().exists():
        existing_ledger = [json.loads(l) for l in _ledger_path().read_text().splitlines() if l.strip()]
    oot_read_index = prev_oot_reads + 1 + sum(1 for e in existing_ledger if e.get("split") == "oot")
    test_read_index = prev_test_reads + 1 + sum(1 for e in existing_ledger if e.get("split") == "test")
    _append_ledger({
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "experiments/final_oot_read.py",
        "split": "oot",
        "event": "label_read_start",
        "oot_read_index": oot_read_index,
        "oot_read_budget": 2,
    })
    _log(f"FINAL READ: reading test & oot flags once (oot read #{oot_read_index}/2, test read #{test_read_index})")
    labels = {}
    for split in ("test", "oot"):
        ids = prep["splits_feats"][split][1]
        labels[split] = _read_split_flags(split, ids)
        _log(f"  read {split} labels: n={len(labels[split])} n_pos={int(labels[split].sum())}")
    _append_ledger({
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "experiments/final_oot_read.py",
        "split": "test",
        "event": "label_read_start",
        "test_read_index": test_read_index,
    })

    # 3) evaluate
    _log("evaluating OOT (North Star) and test ...")
    per_split = {}
    for split in ("test", "oot"):
        ids = prep["splits_feats"][split][1]
        y = labels[split]
        known = np.isfinite(prep["disjoint_scores"][split]["B3"])
        if not known.all():
            _log(f"WARNING {split}: {(~known).sum()} users not in train (user-disjoint undefined); "
                 f"restricting disjoint probe to known users")
        _log(f"  {split}: full-train comparisons (B={B_FINAL}) ...")
        block_full = _eval_block(y, ids, prep["full_scores"][split], PAIRS_PRIMARY,
                                 B=B_FINAL, seed=BOOTSTRAP_SEED)
        idx = np.where(known)[0]
        d_scores = {m: prep["disjoint_scores"][split][m][idx] for m in MODELS}
        _log(f"  {split}: user-disjoint comparisons (n={len(idx)}, B={B_AUX}) ...")
        block_disjoint = _eval_block(y[idx], [ids[i] for i in idx], d_scores, PAIRS_DISJOINT,
                                     B=B_AUX, seed=BOOTSTRAP_SEED)
        per_split[split] = {
            "n": int(len(y)), "n_pos": int(y.sum()),
            "known_user_full_train_models": block_full,
            "user_disjoint_half_train_models": {
                **block_disjoint,
                "n_evaluated": int(len(idx)),
                "note": ("each user's score comes from a model fitted on the OTHER half of train users; "
                         "user never seen in fitting; models trained on only 1000 users -> lower power; "
                         "auxiliary B=2000"),
            },
        }

    out = {
        "meta": {
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "stage": "final_milestone",
            "experiment": "final OOT (North Star) + test read (single read)",
            "metrics_version": evaluation.METRICS_VERSION,
            "seeds": {"model": SEED, "bootstrap": BOOTSTRAP_SEED, "fold": SEED},
            "splits_read": ["train", "test", "oot"],
            "oot_read_count": oot_read_index,
            "oot_read_budget": 2,
            "test_read_index": test_read_index,
            "flags_read_once": True,
            "feature_meta": prep["feature_meta"],
            "overlap_metadata": prep["overlap"],
            "taxonomy_version": prep["tax_version"],
            "models": {"B3": "B0 (22) + seed taxonomy tag features (270) = 292 cols",
                       "B1": "W1 B0 + 5 seed rule categories (42 cols)",
                       "B2b": "W1 B0 + Top-200 train host bag (222 cols)",
                       "B0": "W1 structural (22 cols)"},
            "bootstrap": {"primary_B": B_FINAL, "aux_B": B_AUX, "seed": BOOTSTRAP_SEED},
            "xgb_params": {k: v for k, v in B.XGB_PARAMS.items() if k != "eval_metric"},
            "prep_seconds": prep["prep_seconds"],
            "runtime_seconds": None,
            "critical_validity_warning": (
                "test/oot users are 100% overlapping with train (n_unseen=0). External AUC mixes "
                "known-user recognition + label persistence; it is NOT generalisation to new users. "
                "New-user generalisation is estimated by train OOF (validation_e4_growth). "
                "The user-disjoint probe (models fit on half of train users, scoring the other "
                "half's test/oot rows) is the one external reading that removes user memorisation."),
        },
        "splits": per_split,
    }
    out["meta"]["runtime_seconds"] = round(time.time() - t0, 1)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=2, default=float))
    tmp.replace(out_path)
    _append_ledger({
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "experiments/final_oot_read.py",
        "split": "oot",
        "event": "label_read_completed",
        "oot_read_index": oot_read_index,
        "wrote": str(out_path),
    })
    _log(f"wrote {out_path} ({out['meta']['runtime_seconds']}s)")
    for split in ("test", "oot"):
        s = per_split[split]
        _log(f"== {split} (n={s['n']} n_pos={s['n_pos']}) ==")
        for m in MODELS:
            mm = s["known_user_full_train_models"]["models"][m]
            _log(f"  {m:3s} AUC={mm['metrics']['roc_auc']:.4f} "
                 f"CI[{mm['single_ci']['roc_auc']['ci_low']:.4f},{mm['single_ci']['roc_auc']['ci_high']:.4f}] "
                 f"AP={mm['metrics']['average_precision']:.4f} R@5%={mm['metrics']['recall_at_5pct']:.3f}")
        for p, d in s["known_user_full_train_models"]["comparisons"].items():
            v = d["roc_auc"]
            _log(f"  {p}: ΔAUC={v['delta']:+.4f} [{v['ci_low']:+.4f},{v['ci_high']:+.4f}] "
                 f"MDE80={v['mde80']:.4f}")
        dj = s["user_disjoint_half_train_models"]
        _log(f"  -- user-disjoint probe (n={dj['n_evaluated']} pos={dj['n_pos']}) --")
        for m in MODELS:
            _log(f"    {m:3s} disjoint AUC={dj['models'][m]['metrics']['roc_auc']:.4f}")
        if split == "oot":
            for p, d in dj["comparisons"].items():
                v = d["roc_auc"]
                _log(f"    {p}: ΔAUC={v['delta']:+.4f} [{v['ci_low']:+.4f},{v['ci_high']:+.4f}]")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Final OOT/test read (budget: 1 final read)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--execute", action="store_true")
    ap.add_argument("--rebuild-features", action="store_true")
    ap.add_argument("--allow-reread", action="store_true",
                    help="ONLY if a re-read is truly intended (will be recorded in the ledger)")
    args = ap.parse_args()
    if args.dry_run:
        dry_run(rebuild_features=args.rebuild_features)
    else:
        execute(rebuild_features=args.rebuild_features, allow_reread=args.allow_reread)


if __name__ == "__main__":
    main()

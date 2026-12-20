"""Round-2 (C2) evaluation: struct vs +beh_ vs +eda_ vs +both.

Tracks (no oot flag is read; oot is not touched at all):
  U  : train+test pool 3910 rows; StratifiedGroupKFold(5) × seeds {42,20261220,7};
       user-cluster bootstrap (B=2000).
  D3 : train 2000 rows; StratifiedKFold(2, seed 42); row-level paired bootstrap.
  D1 : train internal time proxy: fit Jan-Jun -> score Jul-Aug (main, cut 2010-06-30);
       sensitivity Jan-Apr -> May-Aug (cut 2010-04-30). Label = train full-window flag.

Run: uv run python -m experiments.campaign.beh2_eval
"""

from __future__ import annotations

import datetime as dt
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold

from agentxgb import BOOTSTRAP_SEED, SEED, data, evaluation
from experiments.campaign import beh2_features as BF
from experiments.campaign import model1_run as R

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "campaign" / "beh2_eval.json"
CACHE = ROOT / ".cache" / "campaign"

B_BOOT = 2000
U_SEEDS = [42, 20261220, 7]


def _j(x):
    if isinstance(x, dict):
        return {str(k): _j(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_j(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        x = x.item()
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    return x


def _write(obj: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(_j(obj), indent=2, ensure_ascii=False))


def _st_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("st_")]


def _beh_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("beh_")]


def _eda_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("eda_")]


def assemble_full_split(split: str) -> pd.DataFrame:
    """C4 cached st_ + our beh_/eda_ for one full split window."""
    st = pd.read_parquet(CACHE / f"model1_feats_{split}.parquet").set_index("sample_id")
    st = st[[c for c in st.columns if c.startswith("st_")]]
    blk = BF.behavior_and_eda_features(data.scan_events(split), *BF.WINDOWS[split])
    out = st.join(blk, how="inner")
    return out.sort_index().astype(np.float32)


def eval_xgb_oof(X: np.ndarray, y: np.ndarray, folds, rid: np.ndarray) -> np.ndarray:
    oof = R.xgb_oof(X, y, folds, R.XGB_FIXED)
    return oof


def metrics_for(y, score, rid, users):
    m = evaluation.evaluate(y, score, rid)
    ci = R.cluster_auc_ci(y, score, users)
    y_um, s_um, uid_um = R.aggregate_user_mean(y, score, users)
    um = evaluation.evaluate(y_um, s_um, uid_um)
    return {
        "metrics": m,
        "cluster_auc_ci": ci,
        "user_mean": {
            "roc_auc": um["roc_auc"],
            "average_precision": um["average_precision"],
            "recall_at_5pct": um["recall_at_5pct"],
        },
    }


def main() -> None:
    t_all = time.time()
    out: dict = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "protocol": "v2",
        "tracks": "U (train+test pool), D3 (train 2-fold), D1 (train sub-window); NO oot read",
        "seeds": {"U": U_SEEDS, "D3": SEED, "bootstrap": BOOTSTRAP_SEED},
        "bootstrap_B": B_BOOT,
        "xgb_fixed": R.XGB_FIXED,
    }

    # ------------------------------------------------------------------
    # Build full train/test features (C4 struct + our blocks)
    # ------------------------------------------------------------------
    print("[0] building full train/test features ...", flush=True)
    f_tr = assemble_full_split("train")
    f_te = assemble_full_split("test")
    ltr = data.load_labels("train").sort("sample_id")
    lte = data.load_labels("test").sort("sample_id")
    users_tr = ltr["sample_id"].to_list()
    users_te = lte["sample_id"].to_list()
    y_tr = ltr["flag"].to_numpy().astype(int)
    y_te = lte["flag"].to_numpy().astype(int)

    f_tr = f_tr.reindex(users_tr)
    f_te = f_te.reindex(users_te)
    U = pd.concat([f_tr, f_te], axis=0, ignore_index=True)
    y_U = np.concatenate([y_tr, y_te])
    users_U = np.array(users_tr + users_te)
    split_U = np.array(["train"] * len(users_tr) + ["test"] * len(users_te))
    rid_U = np.array([f"{u}::train" for u in users_tr] + [f"{u}::test" for u in users_te])
    train_mask = split_U == "train"
    test_mask = split_U == "test"

    st_cols = _st_cols(U)
    beh_cols = _beh_cols(U)
    eda_cols = _eda_cols(U)
    sets = {
        "struct": st_cols,
        "struct+beh": st_cols + beh_cols,
        "struct+eda": st_cols + eda_cols,
        "struct+beh+eda": st_cols + beh_cols + eda_cols,
    }
    out["features"] = {
        "structures": {"struct": len(st_cols), "beh": len(beh_cols), "eda": len(eda_cols)},
        "beh_cols": beh_cols,
        "eda_cols": eda_cols,
        "sets": {k: len(v) for k, v in sets.items()},
    }
    print(
        f"    pool U={U.shape}, y_pos={int(y_U.sum())}, "
        f"st={len(st_cols)} beh={len(beh_cols)} eda={len(eda_cols)}",
        flush=True,
    )

    # Fold hashes expected from C4 (check)
    folds_by_seed = {s: R.make_folds(y_U, users_U, s)[0] for s in U_SEEDS}
    fold_hashes = {str(s): R.make_folds(y_U, users_U, s)[1] for s in U_SEEDS}
    out["u_fold_hashes"] = fold_hashes
    print(f"    U fold hashes: {fold_hashes}", flush=True)

    # ------------------------------------------------------------------
    # U track
    # ------------------------------------------------------------------
    print("[1] U track: 4 sets × 3 seeds ...", flush=True)
    U_res: dict = {"sets": {}, "deltas": {}, "multiseed": {}}
    oofs42: dict[str, np.ndarray] = {}
    for name, cols in sets.items():
        t0 = time.time()
        X = U[cols].to_numpy(np.float32)
        oof42 = eval_xgb_oof(X, y_U, folds_by_seed[42], rid_U)
        oofs42[name] = oof42
        mm = metrics_for(y_U, oof42, rid_U, users_U)
        strat = {
            "train_rows": evaluation.evaluate(y_U[train_mask], oof42[train_mask], rid_U[train_mask]),
            "test_rows": evaluation.evaluate(y_U[test_mask], oof42[test_mask], rid_U[test_mask]),
        }
        fold_aucs = [
            float(evaluation.evaluate(y_U[va], oof42[va], rid_U[va])["roc_auc"])
            for _, va in folds_by_seed[42]
        ]
        U_res["sets"][name] = {
            "n_features": len(cols),
            **mm,
            "fold_aucs": fold_aucs,
            "stratified_by_window": {
                k: {
                    "roc_auc": v["roc_auc"],
                    "average_precision": v["average_precision"],
                    "recall_at_5pct": v["recall_at_5pct"],
                    "n": v["n"],
                    "n_pos": v["n_pos"],
                }
                for k, v in strat.items()
            },
            "runtime_s": round(time.time() - t0, 1),
        }
        print(
            f"    {name:16s} nf={len(cols):3d} AUC={mm['metrics']['roc_auc']:.4f} "
            f"CI=[{mm['cluster_auc_ci']['ci_low']:.4f},{mm['cluster_auc_ci']['ci_high']:.4f}] "
            f"AP={mm['metrics']['average_precision']:.4f} "
            f"trainAUC={strat['train_rows']['roc_auc']:.4f} testAUC={strat['test_rows']['roc_auc']:.4f} "
            f"({time.time()-t0:.1f}s)",
            flush=True,
        )

    # multiseed
    for name, cols in sets.items():
        X = U[cols].to_numpy(np.float32)
        res = {"42": {k: U_res["sets"][name]["metrics"][k] for k in ("roc_auc", "average_precision", "recall_at_5pct")}}
        res["42"]["fold_aucs"] = U_res["sets"][name]["fold_aucs"]
        for seed in U_SEEDS:
            if seed == 42:
                continue
            oof = eval_xgb_oof(X, y_U, folds_by_seed[seed], rid_U)
            m = evaluation.evaluate(y_U, oof, rid_U)
            res[str(seed)] = {
                "roc_auc": m["roc_auc"],
                "average_precision": m["average_precision"],
                "recall_at_5pct": m["recall_at_5pct"],
                "fold_aucs": [
                    float(evaluation.evaluate(y_U[va], oof[va], rid_U[va])["roc_auc"])
                    for _, va in folds_by_seed[seed]
                ],
            }
            print(f"    {name:16s} seed={seed:8d} AUC={m['roc_auc']:.4f}", flush=True)
        aucs = [res[str(s)]["roc_auc"] for s in U_SEEDS]
        res["mean_auc"] = float(np.mean(aucs))
        res["std_auc"] = float(np.std(aucs, ddof=1))
        res["min_auc"] = float(np.min(aucs))
        res["max_auc"] = float(np.max(aucs))
        U_res["multiseed"][name] = res

    # cluster paired deltas (seed 42)
    for a, b in [
        ("struct+beh", "struct"),
        ("struct+eda", "struct"),
        ("struct+beh+eda", "struct"),
        ("struct+beh+eda", "struct+beh"),
        ("struct+beh+eda", "struct+eda"),
    ]:
        cd = R.cluster_delta_ci(y_U, oofs42[a], oofs42[b], users_U)
        U_res["deltas"][f"{a} - {b}"] = cd
        print(
            f"    Δ {a} - {b}: {cd['delta']:+.4f} "
            f"CI=[{cd['ci_low']:+.4f},{cd['ci_high']:+.4f}] MDE80={cd['mde80']:.4f}",
            flush=True,
        )
    out["U"] = U_res
    _write(out)

    # ------------------------------------------------------------------
    # D3: train 2-fold OOF (same folds as C4)
    # ------------------------------------------------------------------
    print("[2] D3 train 2-fold OOF ...", flush=True)
    rid_tr = np.array([f"{u}::train" for u in users_tr])
    skf2 = StratifiedKFold(n_splits=2, shuffle=True, random_state=SEED)
    folds_d3 = list(skf2.split(np.zeros(len(y_tr)), y_tr))
    D3_res: dict = {"sets": {}, "paired_deltas": {}}
    oofs_d3: dict[str, np.ndarray] = {}
    for name, cols in sets.items():
        X = f_tr[cols].to_numpy(np.float32)
        oof = R.xgb_oof(X, y_tr, folds_d3, R.XGB_FIXED)
        oofs_d3[name] = oof
        m = evaluation.evaluate(y_tr, oof, rid_tr)
        fold_aucs = [
            float(evaluation.evaluate(y_tr[va], oof[va], rid_tr[va])["roc_auc"])
            for _, va in folds_d3
        ]
        D3_res["sets"][name] = {"n_features": len(cols), "metrics": m, "fold_aucs": fold_aucs}
        print(
            f"    D3 {name:16s} nf={len(cols):3d} AUC={m['roc_auc']:.4f} "
            f"AP={m['average_precision']:.4f} R@5%={m['recall_at_5pct']:.3f}",
            flush=True,
        )
    for a, b in [
        ("struct+beh", "struct"),
        ("struct+eda", "struct"),
        ("struct+beh+eda", "struct"),
        ("struct+beh+eda", "struct+beh"),
        ("struct+beh+eda", "struct+eda"),
    ]:
        pd_ = evaluation.paired_delta(
            y_tr, oofs_d3[a], oofs_d3[b], rid_tr, B=B_BOOT, seed=BOOTSTRAP_SEED
        )
        D3_res["paired_deltas"][f"{a} - {b}"] = pd_
        print(
            f"    ΔD3 {a} - {b}: {pd_['delta']['roc_auc']:+.4f} "
            f"CI=[{pd_['ci_low']['roc_auc']:+.4f},{pd_['ci_high']['roc_auc']:+.4f}] "
            f"MDE80={pd_['mde80']['roc_auc']:.4f}",
            flush=True,
        )
    out["D3"] = D3_res
    _write(out)

    # ------------------------------------------------------------------
    # D1: train internal time proxy (two pre-registered cuts)
    # ------------------------------------------------------------------
    print("[3] D1 train sub-window proxy ...", flush=True)
    ws_tr, we_tr = BF.WINDOWS["train"]
    label_map = dict(zip(users_tr, y_tr.tolist()))
    D1_res: dict = {"cuts": {}}

    # verify our parameterized struct copy on the full window equals C4 cache
    full_struct = BF.struct_features(data.scan_events("train"))
    cached = pd.read_parquet(CACHE / "model1_feats_train.parquet").set_index("sample_id")
    st_c = [c for c in cached.columns if c.startswith("st_")]
    diff = (full_struct.reindex(cached.index)[st_c] - cached[st_c]).abs()
    D1_res["struct_copy_check"] = {
        "max_abs_diff": float(np.nanmax(diff.to_numpy())),
        "nan_mismatch": int((full_struct.reindex(cached.index)[st_c].isna() != cached[st_c].isna()).sum().sum()),
    }
    print(f"    struct copy vs C4 cache: {D1_res['struct_copy_check']}", flush=True)

    for cut_name, (early_end, late_start) in BF.D1_CUTS.items():
        t0 = time.time()
        print(f"    D1 cut={cut_name}: early<= {early_end}, late>= {late_start}", flush=True)
        early_lf = BF.subset_events("train", ws_tr, early_end)
        late_lf = BF.subset_events("train", late_start, we_tr)
        # struct + block
        e_st = BF.struct_features(early_lf)
        e_blk = BF.behavior_and_eda_features(early_lf, ws_tr, early_end)
        l_st = BF.struct_features(late_lf)
        l_blk = BF.behavior_and_eda_features(late_lf, late_start, we_tr)
        e_all = e_st.join(e_blk, how="outer").sort_index().astype(np.float32)
        l_all = l_st.join(l_blk, how="outer").sort_index().astype(np.float32)
        e_users = e_all.index.to_numpy()
        l_users = l_all.index.to_numpy()
        y_fit = np.array([label_map[u] for u in e_users])
        y_score = np.array([label_map[u] for u in l_users])
        rid_l = np.array([f"{u}::d1_{cut_name}" for u in l_users])
        sets_d1 = {
            "struct": _st_cols(e_all),
            "struct+beh": _st_cols(e_all) + _beh_cols(e_all),
            "struct+eda": _st_cols(e_all) + _eda_cols(e_all),
            "struct+beh+eda": _st_cols(e_all) + _beh_cols(e_all) + _eda_cols(e_all),
        }
        cut_res = {
            "early_window": [str(ws_tr), str(early_end)],
            "late_window": [str(late_start), str(we_tr)],
            "n_fit_users": int(len(e_users)),
            "n_fit_pos": int(y_fit.sum()),
            "n_score_users": int(len(l_users)),
            "n_score_pos": int(y_score.sum()),
            "sets": {},
            "paired_deltas": {},
        }
        scores = {}
        for name, cols in sets_d1.items():
            if not all(c in e_all.columns for c in cols) or not all(c in l_all.columns for c in cols):
                missing = [c for c in cols if c not in e_all.columns or c not in l_all.columns]
                raise RuntimeError(f"missing D1 cols {missing[:5]}")
            X_fit = e_all[cols].to_numpy(np.float32)
            X_score = l_all[cols].to_numpy(np.float32)
            clf = xgb.XGBClassifier(**R.XGB_FIXED)
            clf.fit(X_fit, y_fit)
            score = clf.predict_proba(X_score)[:, 1]
            scores[name] = score
            m = evaluation.evaluate(y_score, score, rid_l)
            cut_res["sets"][name] = {"n_features": len(cols), "metrics": m}
            print(
                f"      D1[{cut_name}] {name:16s} nf={len(cols):3d} AUC={m['roc_auc']:.4f} "
                f"AP={m['average_precision']:.4f} R@5%={m['recall_at_5pct']:.3f}",
                flush=True,
            )
        for a, b in [
            ("struct+beh", "struct"),
            ("struct+eda", "struct"),
            ("struct+beh+eda", "struct"),
            ("struct+beh+eda", "struct+beh"),
            ("struct+beh+eda", "struct+eda"),
        ]:
            pd_ = evaluation.paired_delta(
                y_score, scores[a], scores[b], rid_l, B=B_BOOT, seed=BOOTSTRAP_SEED
            )
            cut_res["paired_deltas"][f"{a} - {b}"] = pd_
            print(
                f"      ΔD1[{cut_name}] {a} - {b}: {pd_['delta']['roc_auc']:+.4f} "
                f"CI=[{pd_['ci_low']['roc_auc']:+.4f},{pd_['ci_high']['roc_auc']:+.4f}] "
                f"MDE80={pd_['mde80']['roc_auc']:.4f}",
                flush=True,
            )
        cut_res["runtime_s"] = round(time.time() - t0, 1)
        D1_res["cuts"][cut_name] = cut_res
        out["D1"] = D1_res
        _write(out)

    # ------------------------------------------------------------------
    # Univariate train AUC of beh_/eda_ features (descriptive) +
    # XGB gain on combined set (full-fit)
    # ------------------------------------------------------------------
    print("[4] descriptive univariate AUC / gain ...", flush=True)
    from sklearn.metrics import roc_auc_score

    univ = {}
    for c in beh_cols + eda_cols:
        s = f_tr[c].to_numpy(np.float64)
        if np.all(np.isnan(s)):
            continue
        med = float(np.nanmedian(s))
        s = np.where(np.isnan(s), med, s)
        if np.all(s == s[0]):
            continue
        univ[c] = float(roc_auc_score(y_tr, s))
    out["univariate_train_auc"] = univ

    # average XGB gain across 5 U folds for struct+beh+eda
    cols = sets["struct+beh+eda"]
    X = U[cols].to_numpy(np.float32)
    gain = np.zeros(len(cols), np.float64)
    n_folds = 0
    for tr_idx, va_idx in folds_by_seed[42]:
        clf = xgb.XGBClassifier(**R.XGB_FIXED)
        clf.fit(X[tr_idx], y_U[tr_idx])
        sc = clf.get_booster().get_score(importance_type="gain")
        for k, v in sc.items():
            j = int(k[1:]) if k.startswith("f") else int(k)
            if j < len(gain):
                gain[j] += v
        n_folds += 1
    gain /= max(n_folds, 1)
    imp = sorted(
        [{"feature": cols[i], "mean_gain": float(gain[i])} for i in range(len(cols))],
        key=lambda r: -r["mean_gain"],
    )
    out["feature_importance_combined_U_seed42"] = {
        "top25": imp[:25],
        "top_beh": [r for r in imp if r["feature"].startswith("beh_")][:15],
        "top_eda": [r for r in imp if r["feature"].startswith("eda_")][:15],
    }
    out["runtime_s"] = round(time.time() - t_all, 1)
    _write(out)
    print(f"wrote {OUT} in {out['runtime_s']}s", flush=True)


if __name__ == "__main__":
    main()

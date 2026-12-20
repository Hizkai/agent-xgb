"""C3 Round 2 — does the compact semantic block ``sem_`` add anything on top of
C4's ``struct`` baseline?

Tracks (PROTOCOL_V2; discovery only, no oot flag / no oot events are read):

* **U**  train+test pool (3910 rows / 185 pos rows / 2000 users / 99 pos users),
  StratifiedGroupKFold(5) × seeds {42, 20261220, 7}, fixed XGB, user-cluster
  bootstrap (B=2000) for AUC / AP / R@5% and paired deltas.
* **D3** train-only 2-fold OOF (seed 42), v1-comparable, row-level paired bootstrap.
* **D1** train-internal temporal proxy: features from events <= cut (fit) score
  rows built from events > cut; label = train window flag; cuts 2010-06-30
  (primary) and 2010-04-30 (sensitivity).

Configs: struct, struct+sem, leave-one-group-out (scen / job / remote),
single-group additions, sem alone, and a user-level permutation placebo of the
sem block.

Run: ``uv run python -m experiments.campaign.c3_round2``
"""

from __future__ import annotations

import contextlib
import json
import math
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold

from agentxgb import BOOTSTRAP_SEED, SEED, data, evaluation
from experiments.campaign import model1_features as MF
from experiments.campaign import model1_run as MR
from experiments.campaign import semantics_v2_block as SB

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "campaign"
CACHE = ROOT / ".cache" / "campaign"
B = 2000
METRICS = ("roc_auc", "average_precision", "recall_at_5pct")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _j(x):
    if isinstance(x, (np.floating, np.integer)):
        x = x.item()
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    if isinstance(x, dict):
        return {k: _j(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_j(v) for v in x]
    return x


def load_struct(split: str) -> pd.DataFrame:
    df = pd.read_parquet(MF._cache_path(split)).set_index("sample_id")
    return df[[c for c in df.columns if c.startswith("st_")]].astype(np.float32)


def cluster_delta_metrics(y, sa, sb, groups, rid, metrics=METRICS, B=B, seed=BOOTSTRAP_SEED) -> dict:
    """User-cluster paired bootstrap for several metrics (shared resamples)."""
    uniq, idx_map = MR._cluster_index(groups)
    pa, pb = evaluation.evaluate(y, sa, rid), evaluation.evaluate(y, sb, rid)
    rng = np.random.default_rng(seed)
    ds = {m: [] for m in metrics}
    n_skip = 0
    for _ in range(B):
        samp = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_map[u] for u in samp])
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            n_skip += 1
            continue
        ma, mb = evaluation.evaluate(yb, sa[idx], rid[idx]), evaluation.evaluate(yb, sb[idx], rid[idx])
        for m in metrics:
            ds[m].append(ma[m] - mb[m])
    out = {"B": B, "n_skipped": n_skip, "method": "user_cluster_paired_bootstrap", "metrics": {}}
    for m in metrics:
        d = np.asarray(ds[m])
        lo, hi = np.quantile(d, [0.025, 0.975])
        se = float(d.std(ddof=1))
        out["metrics"][m] = {"a": pa[m], "b": pb[m], "delta": pa[m] - pb[m], "ci_low": float(lo),
                             "ci_high": float(hi), "se": se, "mde80": 2.8 * se,
                             "p_two_sided": min(1.0, 2.0 * min(float(np.mean(d <= 0)), float(np.mean(d >= 0))))}
    return out


@contextlib.contextmanager
def patched_scan(lazy_map: dict):
    """Temporarily make ``agentxgb.data.scan_events(split)`` return a prepared LazyFrame
    (used to build C4's ``struct`` features on D1 sub-windows with C4's own code)."""
    orig = data.scan_events
    data.scan_events = lambda split, *a, **k: lazy_map[split]
    try:
        yield
    finally:
        data.scan_events = orig


def user_permute(sem: pd.DataFrame, users: np.ndarray, seed: int = BOOTSTRAP_SEED) -> pd.DataFrame:
    """Permute the sem block across users (a user's whole row block moves together)."""
    rng = np.random.default_rng(seed)
    order = sorted(set(users.tolist()))
    blocks = {u: np.where(users == u)[0] for u in order}
    vals = sem.to_numpy()
    new = np.empty_like(vals)
    # permute within users that have the same number of rows (1-row vs 2-row users), so a
    # user's rows keep their window order and the per-window marginal distribution is unchanged
    for size in sorted({len(b) for b in blocks.values()}):
        grp = [u for u in order if len(blocks[u]) == size]
        perm = rng.permutation(len(grp))
        for j, u in enumerate(grp):
            new[blocks[u]] = vals[blocks[grp[perm[j]]]]
    out = sem.copy()
    out.iloc[:, :] = new
    return out


def configs(st: pd.DataFrame, sem: pd.DataFrame, sem_placebo: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    g = SB.GROUPS
    allc = SB.SEM_COLUMNS
    out = {
        "struct": st,
        "struct+sem": pd.concat([st, sem[allc]], axis=1),
        "struct+sem-scen": pd.concat([st, sem[[c for c in allc if c not in g["scen"]]]], axis=1),
        "struct+sem-job": pd.concat([st, sem[[c for c in allc if c not in g["job"]]]], axis=1),
        "struct+sem-remote": pd.concat([st, sem[[c for c in allc if c not in g["remote"]]]], axis=1),
        "struct+scen": pd.concat([st, sem[g["scen"]]], axis=1),
        "struct+job": pd.concat([st, sem[g["job"]]], axis=1),
        "struct+remote": pd.concat([st, sem[g["remote"]]], axis=1),
        "sem": sem[allc],
    }
    if sem_placebo is not None:
        out["struct+sem_placebo"] = pd.concat([st, sem_placebo[allc]], axis=1)
    return out


def row_delta(y, sa, sb, rid) -> dict:
    d = evaluation.paired_delta(y, sa, sb, rid, B=B, seed=BOOTSTRAP_SEED)
    return {m: {"delta": d["delta"][m], "ci_low": d["ci_low"][m], "ci_high": d["ci_high"][m],
                "se": d["se"][m], "mde80": d["mde80"][m], "p_two_sided": d["p_two_sided"][m]} for m in METRICS}


def main() -> None:
    t_all = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    log("loading struct (C4 cache) + building sem block for train/test ...")
    st = {s: load_struct(s) for s in ("train", "test")}
    sem = {s: SB.sem_split(s) for s in ("train", "test")}
    lab = {s: data.load_labels(s).sort("sample_id") for s in ("train", "test")}
    for s in ("train", "test"):
        assert st[s].index.to_list() == lab[s]["sample_id"].to_list()
        sem[s] = sem[s].reindex(st[s].index)
    log(f"struct {st['train'].shape}, sem {sem['train'].shape}")

    res: dict = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": "v2 (discovery tracks U / D3 / D1 only; no oot flag, no oot events)",
        "metrics_version": evaluation.METRICS_VERSION,
        "model": MR.XGB_FIXED,
        "bootstrap": {"B": B, "seed": BOOTSTRAP_SEED},
        "sem_block": SB.describe(),
        "versions": {"xgboost": xgb.__version__, "python": platform.python_version(), "polars": pl.__version__},
    }

    # ------------------------------------------------------------------ U
    U_st = pd.concat([st["train"], st["test"]], axis=0).reset_index(drop=True)
    U_sem = pd.concat([sem["train"], sem["test"]], axis=0).reset_index(drop=True)
    y_U = np.concatenate([lab["train"]["flag"].to_numpy(), lab["test"]["flag"].to_numpy()]).astype(int)
    users_U = np.concatenate([lab["train"]["sample_id"].to_numpy(), lab["test"]["sample_id"].to_numpy()])
    split_U = np.array(["train"] * len(st["train"]) + ["test"] * len(st["test"]))
    rid_U = np.array([f"{u}::{s}" for u, s in zip(users_U, split_U)])
    assert len(U_st) == 3910 and y_U.sum() == 185
    assert (pd.DataFrame({"u": users_U, "y": y_U}).groupby("u")["y"].nunique() == 1).all()
    folds, fold_hash = {}, {}
    for seed in MR.U_SEEDS:
        folds[seed], fold_hash[seed] = MR.make_folds(y_U, users_U, seed)
    res["U_pool"] = {"n": len(U_st), "n_pos": int(y_U.sum()), "n_users": len(set(users_U)),
                     "n_pos_users": int(pd.DataFrame({"u": users_U, "y": y_U}).groupby("u")["y"].first().sum()),
                     "fold_hashes": fold_hash}
    log(f"U pool ready; fold hashes {fold_hash}")

    U_sem_placebo = user_permute(U_sem, users_U)
    U_cfg = configs(U_st, U_sem, U_sem_placebo)
    U_oof: dict[tuple[str, int], np.ndarray] = {}
    U_res: dict = {"seed42": {}, "multiseed": {}, "deltas_vs_struct_seed42": {}, "s5a_full_minus_removed": {}}
    for name, Xdf in U_cfg.items():
        X = Xdf.to_numpy(np.float32)
        oof = MR.xgb_oof(X, y_U, folds[42], MR.XGB_FIXED)
        U_oof[(name, 42)] = oof
        m = evaluation.evaluate(y_U, oof, rid_U)
        ci = MR.cluster_auc_ci(y_U, oof, users_U)
        y_um, s_um, uid_um = MR.aggregate_user_mean(y_U, oof, users_U)
        um = evaluation.evaluate(y_um, s_um, uid_um)
        tr_m = split_U == "train"
        U_res["seed42"][name] = {
            "n_features": int(X.shape[1]), "roc_auc": m["roc_auc"], "average_precision": m["average_precision"],
            "recall_at_5pct": m["recall_at_5pct"], "cluster_ci": [ci["ci_low"], ci["ci_high"]],
            "fold_aucs": [float(evaluation.evaluate(y_U[va], oof[va], rid_U[va])["roc_auc"]) for _, va in folds[42]],
            "user_mean_auc": um["roc_auc"], "user_mean_ap": um["average_precision"],
            "train_rows_auc": evaluation.evaluate(y_U[tr_m], oof[tr_m], rid_U[tr_m])["roc_auc"],
            "test_rows_auc": evaluation.evaluate(y_U[~tr_m], oof[~tr_m], rid_U[~tr_m])["roc_auc"],
        }
        log(f"U42 {name:20s} nf={X.shape[1]:3d} AUC={m['roc_auc']:.4f} AP={m['average_precision']:.4f} "
            f"R@5%={m['recall_at_5pct']:.3f} CI=[{ci['ci_low']:.4f},{ci['ci_high']:.4f}]")
    for name in U_cfg:
        if name == "struct":
            continue
        U_res["deltas_vs_struct_seed42"][name] = cluster_delta_metrics(
            y_U, U_oof[(name, 42)], U_oof[("struct", 42)], users_U, rid_U)
    for rem in ("struct+sem-scen", "struct+sem-job", "struct+sem-remote"):
        U_res["s5a_full_minus_removed"][f"struct+sem - {rem}"] = cluster_delta_metrics(
            y_U, U_oof[("struct+sem", 42)], U_oof[(rem, 42)], users_U, rid_U)
    for k, v in U_res["deltas_vs_struct_seed42"].items():
        a = v["metrics"]["roc_auc"]
        log(f"U42 Δ {k:20s} - struct: {a['delta']:+.4f} [{a['ci_low']:+.4f},{a['ci_high']:+.4f}] MDE80={a['mde80']:.4f}")
    for k, v in U_res["s5a_full_minus_removed"].items():
        a = v["metrics"]["roc_auc"]
        log(f"U42 S5a {k:34s}: {a['delta']:+.4f} [{a['ci_low']:+.4f},{a['ci_high']:+.4f}]")

    # multi-seed
    for name in ("struct", "struct+sem", "struct+sem-scen", "struct+scen", "struct+job"):
        X = U_cfg[name].to_numpy(np.float32)
        per = {}
        for seed in MR.U_SEEDS:
            if (name, seed) not in U_oof:
                U_oof[(name, seed)] = MR.xgb_oof(X, y_U, folds[seed], MR.XGB_FIXED)
            oof = U_oof[(name, seed)]
            m = evaluation.evaluate(y_U, oof, rid_U)
            per[str(seed)] = {"roc_auc": m["roc_auc"], "average_precision": m["average_precision"],
                              "recall_at_5pct": m["recall_at_5pct"]}
        if name != "struct":
            for seed in MR.U_SEEDS:
                d = MR.cluster_delta_ci(y_U, U_oof[(name, seed)], U_oof[("struct", seed)], users_U)
                per[str(seed)]["delta_vs_struct"] = {"delta": d["delta"], "ci_low": d["ci_low"], "ci_high": d["ci_high"],
                                                     "mde80": d["mde80"]}
        aucs = [per[str(s)]["roc_auc"] for s in MR.U_SEEDS]
        per["mean_auc"] = float(np.mean(aucs))
        per["std_auc"] = float(np.std(aucs, ddof=1))
        if name != "struct":
            dl = [per[str(s)]["delta_vs_struct"]["delta"] for s in MR.U_SEEDS]
            per["mean_delta"] = float(np.mean(dl))
            per["n_seeds_positive"] = int(sum(d > 0 for d in dl))
        U_res["multiseed"][name] = per
        log(f"U 3-seed {name:18s} " + " / ".join(f"{per[str(s)]['roc_auc']:.4f}" for s in MR.U_SEEDS)
            + (f"  Δmean={per['mean_delta']:+.4f} ({per['n_seeds_positive']}/3 >0)" if name != "struct" else ""))
    res["U"] = U_res

    # gain share of the sem columns (full-pool fit, diagnostic only)
    m_full = xgb.XGBClassifier(**MR.XGB_FIXED).fit(U_cfg["struct+sem"].to_numpy(np.float32), y_U)
    gain = m_full.get_booster().get_score(importance_type="gain")
    names = list(U_cfg["struct+sem"].columns)
    g = {names[int(k[1:])]: v for k, v in gain.items()}
    tot = sum(g.values())
    res["sem_gain_share_fullpool_fit"] = {
        "sem_total": float(sum(v for k, v in g.items() if k.startswith("sem_")) / tot),
        "by_column": {k: float(v / tot) for k, v in sorted(g.items(), key=lambda kv: -kv[1]) if k.startswith("sem_")},
        "top_struct": {k: float(v / tot) for k, v in sorted(g.items(), key=lambda kv: -kv[1])[:5] if not k.startswith("sem_")},
    }

    # ----------------------------------------------------------------- D3
    log("D3 (train 2-fold OOF) ...")
    y_tr = lab["train"]["flag"].to_numpy().astype(int)
    ids_tr = lab["train"]["sample_id"].to_numpy()
    rid_tr = np.array([f"{u}::train" for u in ids_tr])
    skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=SEED)
    f3 = list(skf.split(np.zeros(len(y_tr)), y_tr))
    st_tr = st["train"].reset_index(drop=True)
    sem_tr = sem["train"].reset_index(drop=True)
    cfg3 = configs(st_tr, sem_tr, user_permute(sem_tr, ids_tr))
    D3: dict = {"configs": {}, "deltas_vs_struct": {}}
    oof3 = {}
    for name, Xdf in cfg3.items():
        oof = MR.xgb_oof(Xdf.to_numpy(np.float32), y_tr, f3, MR.XGB_FIXED)
        oof3[name] = oof
        m = evaluation.evaluate(y_tr, oof, rid_tr)
        D3["configs"][name] = {"n_features": int(Xdf.shape[1]), "roc_auc": m["roc_auc"],
                               "average_precision": m["average_precision"], "recall_at_5pct": m["recall_at_5pct"],
                               "fold_aucs": [float(evaluation.evaluate(y_tr[va], oof[va], rid_tr[va])["roc_auc"])
                                             for _, va in f3]}
        log(f"D3 {name:20s} AUC={m['roc_auc']:.4f} AP={m['average_precision']:.4f}")
    for name in ("struct+sem", "struct+sem-scen", "struct+scen", "struct+job", "struct+remote", "struct+sem_placebo"):
        D3["deltas_vs_struct"][name] = row_delta(y_tr, oof3[name], oof3["struct"], rid_tr)
        a = D3["deltas_vs_struct"][name]["roc_auc"]
        log(f"D3 Δ {name:20s} - struct: {a['delta']:+.4f} [{a['ci_low']:+.4f},{a['ci_high']:+.4f}]")
    for rem in ("struct+sem-scen", "struct+sem-job", "struct+sem-remote"):
        D3.setdefault("s5a_full_minus_removed", {})[f"struct+sem - {rem}"] = row_delta(
            y_tr, oof3["struct+sem"], oof3[rem], rid_tr)
    res["D3"] = D3

    # ----------------------------------------------------------------- D1
    log("D1 (temporal proxy) ...")
    D1: dict = {}
    ev_tr = data.scan_events("train")
    for cut in ("2010-06-30", "2010-04-30"):
        c = pl.lit(cut).str.to_datetime("%Y-%m-%d") + pl.duration(days=1)  # end of the cut day
        fit_ev = ev_tr.filter(pl.col("ts") < c)
        sco_ev = ev_tr.filter(pl.col("ts") >= c)
        with patched_scan({"train": fit_ev}):
            st_fit = MF.structural_features("train")
        with patched_scan({"train": sco_ev}):
            st_sco = MF.structural_features("train")
        sem_fit = SB.sem_features(fit_ev)
        sem_sco = SB.sem_features(sco_ev)
        y_map = dict(zip(lab["train"]["sample_id"].to_list(), y_tr.tolist()))
        fit_ids = st_fit.index.to_numpy()
        sco_ids = st_sco.index.to_numpy()
        y_fit = np.array([y_map[u] for u in fit_ids])
        y_sco = np.array([y_map[u] for u in sco_ids])
        rid_sco = np.array([f"{u}::d1" for u in sco_ids])
        cfg_fit = configs(st_fit, sem_fit, user_permute(sem_fit, fit_ids))
        cfg_sco = configs(st_sco, sem_sco, user_permute(sem_sco, sco_ids))
        out = {"n_fit": len(fit_ids), "n_fit_pos": int(y_fit.sum()), "n_score": len(sco_ids),
               "n_score_pos": int(y_sco.sum()), "configs": {}, "deltas_vs_struct": {}}
        preds = {}
        for name in cfg_fit:
            m = xgb.XGBClassifier(**MR.XGB_FIXED)
            m.fit(cfg_fit[name].to_numpy(np.float32), y_fit)
            p = m.predict_proba(cfg_sco[name].to_numpy(np.float32))[:, 1]
            preds[name] = p
            mm = evaluation.evaluate(y_sco, p, rid_sco)
            out["configs"][name] = {"n_features": int(cfg_fit[name].shape[1]), "roc_auc": mm["roc_auc"],
                                    "average_precision": mm["average_precision"],
                                    "recall_at_5pct": mm["recall_at_5pct"]}
            log(f"D1 {cut} {name:20s} AUC={mm['roc_auc']:.4f} AP={mm['average_precision']:.4f}")
        for name in ("struct+sem", "struct+sem-scen", "struct+scen", "struct+job", "struct+remote", "struct+sem_placebo"):
            out["deltas_vs_struct"][name] = row_delta(y_sco, preds[name], preds["struct"], rid_sco)
            a = out["deltas_vs_struct"][name]["roc_auc"]
            log(f"D1 {cut} Δ {name:20s} - struct: {a['delta']:+.4f} [{a['ci_low']:+.4f},{a['ci_high']:+.4f}]")
        for rem in ("struct+sem-scen", "struct+sem-job", "struct+sem-remote"):
            out.setdefault("s5a_full_minus_removed", {})[f"struct+sem - {rem}"] = row_delta(
                y_sco, preds["struct+sem"], preds[rem], rid_sco)
        D1[cut] = out
    res["D1"] = D1

    res["runtime_s"] = round(time.time() - t_all, 1)
    (OUT / "c3_round2.json").write_text(json.dumps(_j(res), indent=1))
    log(f"wrote {OUT / 'c3_round2.json'} in {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()

"""Round-3 (C2): D1 completion + candidate search on both temporal cuts.

No oot flag (and no oot events: PathIndex is restricted to train+test paths).
Builds D1 halves for:
  baselines: B0, B1, B2b, B2c, B2ch, B2c-tuned
  candidates: all_base, all_base+hist (recomputed on halves), struct,
              struct+seed, struct+hostbag, struct+seed+hostbag,
              struct+hist_base, struct+hist_full,
              struct+seed+hist_base, struct+seed+hostbag+hist,
              B2ch+struct (union)
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb

from agentxgb import BOOTSTRAP_SEED, SEED, campaign as C, data, evaluation
from experiments.campaign import c4_baseline_freeze as C4BF
from experiments.campaign import freeze_features as FF
from experiments.campaign import model1_features as M1F
from experiments.campaign import model1_run as M1R

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "campaign" / "r3_d1.json"
BF = json.loads((ROOT / "results" / "campaign_v2_baseline_freeze.json").read_text())
TUNED = BF["b2c_tuned_params"]
XGB_FIXED = C4BF.XGB_FIXED
B_BOOT = 2000
CUTS = ("2010-06-30", "2010-04-30")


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


def _hist_split(cut: str, fit_ev: pl.DataFrame, score_ev: pl.DataFrame, vocab: list[str], ids_tr: list[str]):
    ev_half = pl.concat(
        [
            fit_ev.with_columns(pl.lit("train").alias("window")),
            score_ev.with_columns(pl.lit("test").alias("window")),
        ],
        how="vertical",
    )
    cut_dt = dt.datetime.strptime(cut, "%Y-%m-%d")
    end_dt = dt.datetime.strptime("2010-08-31", "%Y-%m-%d")
    start_dt = dt.datetime.strptime("2010-01-02", "%Y-%m-%d")
    wd = {"train": (cut_dt - start_dt).days + 1, "test": (end_dt - cut_dt).days}
    hb = FF.HistoryBuilder(
        ev_half,
        windows=("train", "test"),
        window_end={"train": cut, "test": "2010-08-31"},
        window_days=wd,
    )
    rows_h = [(u, "train") for u in ids_tr] + [(u, "test") for u in ids_tr]
    keys_h = [f"{u}::train" for u in ids_tr] + [f"{u}::test" for u in ids_tr]
    hist = hb.transform(rows_h, vocab, row_keys=keys_h)
    hist_fit = hist.loc[[f"{u}::train" for u in ids_tr]].copy()
    hist_fit.index = ids_tr
    hist_score = hist.loc[[f"{u}::test" for u in ids_tr]].copy()
    hist_score.index = ids_tr
    return hist_fit, hist_score


def _all_base_d1(fit_ev, score_ev, ids_tr, pidx, hs, pstats, st_fit, st_score):
    """Recompute Round-1 all_base blocks on D1 halves (train-fit vocab; disclosed)."""
    tmp_fit = ROOT / ".cache" / "events_train_r3d1fit.parquet"
    tmp_score = ROOT / ".cache" / "events_train_r3d1score.parquet"
    cols = ["sample_id", "ts", "host", "path"]
    fit_ev.select(cols).write_parquet(tmp_fit)
    score_ev.select(cols).write_parquet(tmp_score)
    try:
        ho_fit = M1F.host_features("train_r3d1fit", hs, pidx).reindex(ids_tr)
        ho_score = M1F.host_features("train_r3d1score", hs, pidx).reindex(ids_tr)
        pa_fit = M1F.path_features("train_r3d1fit", pstats).reindex(ids_tr)
        pa_score = M1F.path_features("train_r3d1score", pstats).reindex(ids_tr)
    finally:
        for p in (tmp_fit, tmp_score):
            if p.exists():
                p.unlink()
    se_fit = C._b1_from_events(fit_ev)
    se_fit.columns = [f"se_{c}" for c in se_fit.columns]
    se_score = C._b1_from_events(score_ev)
    se_score.columns = [f"se_{c}" for c in se_score.columns]
    se_fit = se_fit.reindex(ids_tr).fillna(0.0)
    se_score = se_score.reindex(ids_tr).fillna(0.0)
    all_fit = pd.concat([st_fit, ho_fit, pa_fit, se_fit], axis=1).astype(np.float32)
    all_score = pd.concat([st_score, ho_score, pa_score, se_score], axis=1).astype(np.float32)
    # as-of hs_: fit rows -> NaN, score rows -> history from fit half
    hs_out = M1R.build_asof_history_features({"train": all_fit, "test": all_score})
    allh_fit = all_fit.join(hs_out["train"], how="left")
    allh_score = all_score.join(hs_out["test"], how="left")
    return all_fit, all_score, allh_fit, allh_score


def main() -> None:
    t_all = time.time()
    lab = data.load_labels("train").sort("sample_id")
    ids_tr = lab["sample_id"].to_list()
    y_tr = lab["flag"].to_numpy().astype(int)

    # PathIndex without oot (no oot events read); HostStats/PathStats train-only.
    orig_splits = M1F.data.SPLITS
    M1F.data.SPLITS = ("train", "test")
    try:
        pidx = M1F.PathIndex()
    finally:
        M1F.data.SPLITS = orig_splits
    hs = M1F.HostStats()
    pstats = M1F.PathStats(pidx)
    print(f"[prep] path/host stats ready ({time.time()-t_all:.1f}s)", flush=True)

    out = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "protocol": "v2.1",
        "track": "D1 temporal proxy, cuts 2010-06-30 / 2010-04-30; no oot flag / no oot events",
        "baseline_freeze_ref": {
            "D1": BF["D1"],
            "strongest_baseline": BF["strongest_baseline"],
            "b2c_tuned_params": TUNED,
        },
        "cuts": {},
    }
    for cut in CUTS:
        t0 = time.time()
        print(f"\n[D1] cut={cut} ...", flush=True)
        d = C.temporal_proxy(cut, top_n_hosts=200)
        blocks_fit = {k: v.reindex(ids_tr).astype(np.float64) for k, v in d["blocks_fit"].items()}
        blocks_score = {k: v.reindex(ids_tr).astype(np.float64) for k, v in d["blocks_score"].items()}
        vocab = d["vocab"]
        fit_ev, score_ev = C4BF._d1_events_cols(cut, cols=("sample_id", "ts", "host", "path"))
        hist_fit, hist_score = _hist_split(cut, fit_ev, score_ev, vocab, ids_tr)

        # candidate block features
        st_fit = M1F.structural_features("train", events=fit_ev).reindex(ids_tr).astype(np.float64)
        st_score = M1F.structural_features("train", events=score_ev).reindex(ids_tr).astype(np.float64)
        b1_fit = C._b1_from_events(fit_ev).reindex(ids_tr).fillna(0.0)
        b1_score = C._b1_from_events(score_ev).reindex(ids_tr).fillna(0.0)
        bag_fit = C._host_bag_from_events(fit_ev, vocab).reindex(ids_tr).fillna(0.0)
        bag_score = C._host_bag_from_events(score_ev, vocab).reindex(ids_tr).fillna(0.0)

        hist_host_cols = [
            c for c in hist_fit.columns
            if c.startswith("hist1_hostbag_") or c.startswith("hist2_hostbag_") or c.startswith("rec_host_")
        ]
        hist_base_cols = [c for c in hist_fit.columns if c not in hist_host_cols]
        hb_fit, hb_score = hist_fit[hist_base_cols], hist_score[hist_base_cols]
        hh_fit, hh_score = hist_fit[hist_host_cols], hist_score[hist_host_cols]

        # recomputed all_base / all_base+hist
        t_ab = time.time()
        ab_fit, ab_score, abh_fit, abh_score = _all_base_d1(
            fit_ev, score_ev, ids_tr, pidx, hs, pstats, st_fit, st_score
        )
        print(f"    all_base D1 features built ({time.time()-t_ab:.1f}s)", flush=True)

        def jf(a, b):
            return pd.concat([a, b], axis=1)

        # baseline family (same construction as C4 baseline-freeze D1 track)
        b0f, b0s = blocks_fit["B0"], blocks_score["B0"]
        b1f, b1s = blocks_fit["B1"], blocks_score["B1"]
        b2bf, b2bs = blocks_fit["B2b"], blocks_score["B2b"]
        b2cf, b2cs = blocks_fit["B2c"], blocks_score["B2c"]
        b2chf, b2chs = jf(b2cf, hist_fit), jf(b2cs, hist_score)

        models = {
            "B0": (b0f, b0s, XGB_FIXED),
            "B1": (b1f, b1s, XGB_FIXED),
            "B2b": (b2bf, b2bs, XGB_FIXED),
            "B2c": (b2cf, b2cs, XGB_FIXED),
            "B2ch": (b2chf, b2chs, XGB_FIXED),
            "B2c-tuned": (b2cf, b2cs, TUNED),
            "struct": (st_fit, st_score, XGB_FIXED),
            "all_base": (ab_fit, ab_score, XGB_FIXED),
            "all_base+hist": (abh_fit, abh_score, XGB_FIXED),
            # decomposition: history base vs host-specific history
            "B2c+hist_base": (jf(b2cf, hb_fit), jf(b2cs, hb_score), XGB_FIXED),
            "B2c+hist_host": (jf(b2cf, hh_fit), jf(b2cs, hh_score), XGB_FIXED),
            # candidate combinations
            "struct+seed": (jf(st_fit, b1_fit), jf(st_score, b1_score), XGB_FIXED),
            "struct+hostbag": (jf(st_fit, bag_fit), jf(st_score, bag_score), XGB_FIXED),
            "struct+seed+hostbag": (
                jf(jf(st_fit, b1_fit), bag_fit),
                jf(jf(st_score, b1_score), bag_score),
                XGB_FIXED,
            ),
            "struct+hist_base": (jf(st_fit, hb_fit), jf(st_score, hb_score), XGB_FIXED),
            "struct+hist_full": (jf(st_fit, hist_fit), jf(st_score, hist_score), XGB_FIXED),
            "struct+seed+hist_base": (
                jf(jf(st_fit, b1_fit), hb_fit),
                jf(jf(st_score, b1_score), hb_score),
                XGB_FIXED,
            ),
            "struct+seed+hostbag+hist": (
                jf(jf(jf(st_fit, b1_fit), bag_fit), hist_fit),
                jf(jf(jf(st_score, b1_score), bag_score), hist_score),
                XGB_FIXED,
            ),
            "B2ch+struct": (jf(b2chf, st_fit), jf(b2chs, st_score), XGB_FIXED),
        }
        cut_res = {"vocab_size": len(vocab), "n_events_fit": d["n_events_fit"],
                   "n_events_score": d["n_events_score"], "models": {}, "candidate_deltas": {}}
        scores = {}
        for name, (Xf, Xs, params) in models.items():
            t = time.time()
            clf = xgb.XGBClassifier(**params)
            clf.fit(Xf.to_numpy(np.float32), y_tr)
            score = clf.predict_proba(Xs.to_numpy(np.float32))[:, 1]
            scores[name] = score
            m = evaluation.evaluate(y_tr, score, ids_tr)
            cut_res["models"][name] = {
                "n_features": int(Xf.shape[1]),
                "roc_auc": m["roc_auc"],
                "average_precision": m["average_precision"],
                "recall_at_5pct": m["recall_at_5pct"],
                "precision_at_5pct": m["precision_at_5pct"],
                "fit_predict_s": round(time.time() - t, 1),
            }
            print(f"    {cut} {name:30s} nf={Xf.shape[1]:4d} AUC={m['roc_auc']:.4f} "
                  f"AP={m['average_precision']:.4f} R@5%={m['recall_at_5pct']:.3f}", flush=True)

        # paired deltas on main cut only (B=2000)
        if cut == CUTS[0]:
            refs = ["B2c-tuned", "B2ch"]
            baseline_names = {"B0", "B1", "B2b", "B2c", "B2ch", "B2c-tuned",
                              "B2c+hist_base", "B2c+hist_host"}
            top_candidates = [
                n for n, r in cut_res["models"].items()
                if n not in baseline_names and r["roc_auc"] >= 0.90
            ]
            for name in models:
                if name in baseline_names:
                    continue
                use_refs = ["B2c-tuned"] + (["B2ch"] if name in top_candidates else [])
                for ref in use_refs:
                    pd_ = evaluation.paired_delta(
                        y_tr, scores[name], scores[ref], ids_tr, B=B_BOOT, seed=BOOTSTRAP_SEED
                    )
                    cut_res["candidate_deltas"][f"{name} - {ref}"] = {
                        "delta_auc": pd_["delta"]["roc_auc"],
                        "ci_low": pd_["ci_low"]["roc_auc"],
                        "ci_high": pd_["ci_high"]["roc_auc"],
                        "se": pd_["se"]["roc_auc"],
                        "mde80": pd_["mde80"]["roc_auc"],
                        "p_two_sided": pd_["p_two_sided"]["roc_auc"],
                        "delta_ap": pd_["delta"]["average_precision"],
                        "delta_r5": pd_["delta"]["recall_at_5pct"],
                    }
                    print(f"      Δ {name} - {ref}: {pd_['delta']['roc_auc']:+.4f} "
                          f"[{pd_['ci_low']['roc_auc']:+.4f},{pd_['ci_high']['roc_auc']:+.4f}] "
                          f"MDE80={pd_['mde80']['roc_auc']:.4f}", flush=True)
        cut_res["runtime_s"] = round(time.time() - t0, 1)
        out["cuts"][cut] = cut_res
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(_j(out), indent=2, ensure_ascii=False))
    out["runtime_s"] = round(time.time() - t_all, 1)
    OUT.write_text(json.dumps(_j(out), indent=2, ensure_ascii=False))
    print(f"\nwrote {OUT} in {out['runtime_s']}s", flush=True)


if __name__ == "__main__":
    main()

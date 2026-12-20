"""C3 Round 3 — error analysis of the ``struct`` model on U + semantic gate / blend hybrids.

Everything is on the discovery pool (train+test, 3910 rows); no oot flag, no oot events.

1. Error analysis (struct OOF, seed 42): where do the 185 positive rows sit in the
   ranking, which semantic cues do the missed positives carry, and what ``struct``
   features separate missed from caught positives.
2. Hybrids that need no refit (score-level):
   * ``gate_scen``            two-stage: leak / keylogger hit rows first, then struct score
   * ``gate_scen_night``      two-stage: leak / keylogger / after-hours (00:00-05:59) rows first
   * ``boost_scen_night``     logit(struct) + 1.0 x flag(leak / keylogger / after-hours)
   * ``blend_sem_w025``       rank(struct) + 0.25 x rank(sem-only OOF)
   * ``blend_sem_w050``       rank(struct) + 0.50 x rank(sem-only OOF)
   evaluated on U (3 seeds, user-cluster paired bootstrap) and D1 (both cuts).

Caveat carried into the report: the gate flags are predicates whose precision was
established on the same labels (train); the U / D1 numbers therefore measure how
many of *those* users struct misses, not out-of-sample value for new users.

Run: ``uv run python -m experiments.campaign.c3_round3``
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb

from agentxgb import data, evaluation
from experiments.campaign import c3_round2 as R2
from experiments.campaign import c3_round2_d1_mcw as D1M
from experiments.campaign import model1_run as MR
from experiments.campaign import semantics_v2_block as SB

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "campaign"
B = 2000
SEEDS = MR.U_SEEDS


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def night_flag(lf: pl.LazyFrame) -> pd.Series:
    """``True`` when the row's window contains any event at 00:00-05:59 (C2 EDA_1 P1-a)."""
    df = (lf.select(["sample_id", "ts"]).group_by("sample_id")
          .agg((pl.col("ts").dt.hour() < 6).any().alias("night")).collect())
    return pd.Series(df["night"].to_numpy(), index=df["sample_id"].to_list(), name="night0005")


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def rank01(s: np.ndarray) -> np.ndarray:
    return pd.Series(s).rank(method="average").to_numpy() / len(s)


def hybrids(s_struct: np.ndarray, s_sem: np.ndarray, flags: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    gate_scen = flags["leak"] | flags["keyl"]
    gate_sn = gate_scen | flags["night"]
    return {
        "gate_scen": s_struct + 10.0 * gate_scen,
        "gate_scen_night": s_struct + 10.0 * gate_sn,
        "boost_scen_night": logit(s_struct) + 1.0 * gate_sn,
        "blend_sem_w025": rank01(s_struct) + 0.25 * rank01(s_sem),
        "blend_sem_w050": rank01(s_struct) + 0.50 * rank01(s_sem),
    }


def main() -> None:
    t_all = time.time()
    st = {s: R2.load_struct(s) for s in ("train", "test")}
    sem = {s: SB.sem_split(s).reindex(st[s].index) for s in ("train", "test")}
    lab = {s: data.load_labels(s).sort("sample_id") for s in ("train", "test")}
    night = {s: night_flag(data.scan_events(s)).reindex(st[s].index).fillna(False) for s in ("train", "test")}

    U_st = pd.concat([st["train"], st["test"]], axis=0).reset_index(drop=True)
    U_sem = pd.concat([sem["train"], sem["test"]], axis=0).reset_index(drop=True)
    y = np.concatenate([lab["train"]["flag"].to_numpy(), lab["test"]["flag"].to_numpy()]).astype(int)
    users = np.concatenate([lab["train"]["sample_id"].to_numpy(), lab["test"]["sample_id"].to_numpy()])
    split = np.array(["train"] * len(st["train"]) + ["test"] * len(st["test"]))
    rid = np.array([f"{u}::{s}" for u, s in zip(users, split)])
    flags = {
        "leak": U_sem["sem_leak_hit"].to_numpy() > 0,
        "keyl": U_sem["sem_keylogger_hit"].to_numpy() > 0,
        "scen": U_sem["sem_scenario_hit"].to_numpy() > 0,
        "job": U_sem["sem_job_hit"].to_numpy() > 0,
        "night": np.concatenate([night["train"].to_numpy(), night["test"].to_numpy()]).astype(bool),
        "remote": U_sem["sem_remote_share"].notna().to_numpy(),
    }
    flags["job_late"] = flags["job"] & (U_sem["sem_job_first_pos"].to_numpy() >= 0.75)
    flags["gate_scen"] = flags["leak"] | flags["keyl"]
    flags["gate_scen_night"] = flags["gate_scen"] | flags["night"]
    folds = {seed: MR.make_folds(y, users, seed)[0] for seed in SEEDS}
    log(f"pool {len(y)} rows / {y.sum()} pos; flags: " + ", ".join(f"{k}={int(v.sum())}" for k, v in flags.items()))

    X_st, X_sem = U_st.to_numpy(np.float32), U_sem.to_numpy(np.float32)
    oof_st, oof_sem = {}, {}
    for seed in SEEDS:
        oof_st[seed] = MR.xgb_oof(X_st, y, folds[seed], MR.XGB_FIXED)
        oof_sem[seed] = MR.xgb_oof(X_sem, y, folds[seed], MR.XGB_FIXED)
    log("struct / sem OOF done; struct seed42 AUC="
        f"{evaluation.evaluate(y, oof_st[42], rid)['roc_auc']:.4f}")

    # ------------------------------------------------------------ error analysis
    s = oof_st[42]
    pct = pd.Series(s).rank(method="average").to_numpy() / len(s)          # 0..1, 1 = highest
    neg_med = float(np.median(s[y == 0]))
    pos = y == 1
    caught = pos & (pct > 0.95)
    missed = pos & (s < neg_med)
    cue_rows = []
    for k, f in flags.items():
        n, npos = int(f.sum()), int(y[f].sum())
        cue_rows.append({
            "cue": k, "rows": n, "pos_rows": npos, "precision": npos / n if n else 0.0,
            "mean_pct_all": float(pct[f].mean()) if n else None,
            "pos_mean_pct": float(pct[f & pos].mean()) if npos else None,
            "pos_in_top5pct": int((f & caught).sum()), "pos_below_neg_median": int((f & missed).sum()),
        })
    n_missed, n_caught = int(missed.sum()), int(caught.sum())
    any_cue = flags["gate_scen_night"] | flags["job"] | flags["remote"]
    err = {
        "n_pos_rows": int(pos.sum()), "n_pos_users": int(pd.DataFrame({"u": users, "y": y}).groupby("u")["y"].first().sum()),
        "recall_at_1pct": evaluation.evaluate(y, s, rid)["recall_at_1pct"],
        "recall_at_5pct": evaluation.evaluate(y, s, rid)["recall_at_5pct"],
        "caught_top5pct_rows": n_caught, "missed_below_neg_median_rows": n_missed,
        "missed_users": int(pd.Series(users[missed]).nunique()),
        "missed_with_any_cue": int((missed & any_cue).sum()),
        "missed_with_gate_flag": int((missed & flags["gate_scen_night"]).sum()),
        "missed_with_scenario_page": int((missed & flags["scen"]).sum()),
        "caught_with_scenario_page": int((caught & flags["scen"]).sum()),
        "cues": cue_rows,
    }
    # what separates missed from caught positives (struct features)
    d = (U_st[missed].mean() - U_st[caught].mean()) / U_st[pos].std().replace(0, np.nan)
    err["missed_vs_caught_struct_d"] = {k: float(v) for k, v in d.dropna().reindex(d.dropna().abs().sort_values(ascending=False).index[:10]).items()}
    # positives vs negatives on the same features (context)
    d2 = (U_st[pos].mean() - U_st[~pos].mean()) / U_st.std().replace(0, np.nan)
    err["pos_vs_neg_struct_d"] = {k: float(v) for k, v in d2.dropna().reindex(d2.dropna().abs().sort_values(ascending=False).index[:10]).items()}
    # per-window view of the positives
    err["pos_rows_by_window"] = {w: {"pos": int((pos & (split == w)).sum()),
                                     "caught_top5pct": int((caught & (split == w)).sum()),
                                     "missed": int((missed & (split == w)).sum())} for w in ("train", "test")}
    log(f"error analysis: caught(top5%)={n_caught} missed(below neg median)={n_missed} "
        f"missed_users={err['missed_users']} missed_with_any_cue={err['missed_with_any_cue']}")

    # ------------------------------------------------------------------ U hybrids
    U: dict = {"struct": {}, "sem": {}, "hybrids": {}, "deltas_vs_struct": {}}
    for seed in SEEDS:
        m = evaluation.evaluate(y, oof_st[seed], rid)
        U["struct"][str(seed)] = {"roc_auc": m["roc_auc"], "average_precision": m["average_precision"],
                                  "recall_at_5pct": m["recall_at_5pct"]}
        ms = evaluation.evaluate(y, oof_sem[seed], rid)
        U["sem"][str(seed)] = {"roc_auc": ms["roc_auc"], "average_precision": ms["average_precision"],
                               "recall_at_5pct": ms["recall_at_5pct"]}
        hs = hybrids(oof_st[seed], oof_sem[seed], flags)
        for name, sc in hs.items():
            mh = evaluation.evaluate(y, sc, rid)
            U["hybrids"].setdefault(name, {})[str(seed)] = {
                "roc_auc": mh["roc_auc"], "average_precision": mh["average_precision"],
                "recall_at_5pct": mh["recall_at_5pct"]}
            if seed == 42:
                dlt = R2.cluster_delta_metrics(y, sc, oof_st[42], users, rid)
                U["deltas_vs_struct"][name] = {k: {kk: v[kk] for kk in ("delta", "ci_low", "ci_high", "se", "mde80")}
                                               for k, v in dlt["metrics"].items()}
            else:
                dlt = MR.cluster_delta_ci(y, sc, oof_st[seed], users)
                U["deltas_vs_struct"].setdefault(name, {}).setdefault("auc_other_seeds", {})[str(seed)] = {
                    "delta": dlt["delta"], "ci_low": dlt["ci_low"], "ci_high": dlt["ci_high"], "mde80": dlt["mde80"]}
        log(f"U seed {seed}: struct={U['struct'][str(seed)]['roc_auc']:.4f} " + " ".join(
            f"{k}={v[str(seed)]['roc_auc']:.4f}" for k, v in U["hybrids"].items()))
    for name in U["hybrids"]:
        a = U["hybrids"][name]["42"]["roc_auc"]
        dl = [U["deltas_vs_struct"][name]["roc_auc"]["delta"]] + \
             [v["delta"] for v in U["deltas_vs_struct"][name].get("auc_other_seeds", {}).values()]
        U["hybrids"][name]["mean_delta_3seed"] = float(np.mean(dl))
        U["hybrids"][name]["n_seeds_positive"] = int(sum(x > 0 for x in dl))
        log(f"U Δ {name:18s} seed42 {U['deltas_vs_struct'][name]['roc_auc']['delta']:+.4f} "
            f"[{U['deltas_vs_struct'][name]['roc_auc']['ci_low']:+.4f}, {U['deltas_vs_struct'][name]['roc_auc']['ci_high']:+.4f}]"
            f"  3-seed mean {np.mean(dl):+.4f} ({sum(x > 0 for x in dl)}/3 >0)")

    # ------------------------------------------------------------------------ D1
    D1: dict = {}
    y_map = dict(zip(lab["train"]["sample_id"].to_list(), lab["train"]["flag"].to_list()))
    ev_tr = data.scan_events("train")
    for cut in ("2010-06-30", "2010-04-30"):
        fr = D1M.d1_frames(cut)
        c = pl.lit(cut).str.to_datetime("%Y-%m-%d") + pl.duration(days=1)
        n_fit = night_flag(ev_tr.filter(pl.col("ts") < c))
        n_sco = night_flag(ev_tr.filter(pl.col("ts") >= c))
        fit_ids, sco_ids = fr["st_fit"].index.to_numpy(), fr["st_sco"].index.to_numpy()
        y_fit = np.array([y_map[u] for u in fit_ids])
        y_sco = np.array([y_map[u] for u in sco_ids])
        rid_sco = np.array([f"{u}::d1" for u in sco_ids])
        m_st = xgb.XGBClassifier(**MR.XGB_FIXED).fit(fr["st_fit"].to_numpy(np.float32), y_fit)
        p_st = m_st.predict_proba(fr["st_sco"].to_numpy(np.float32))[:, 1]
        m_sem = xgb.XGBClassifier(**MR.XGB_FIXED).fit(fr["sem_fit"].to_numpy(np.float32), y_fit)
        p_sem = m_sem.predict_proba(fr["sem_sco"].to_numpy(np.float32))[:, 1]
        sem_sco = fr["sem_sco"].reindex(sco_ids)
        fl = {
            "leak": sem_sco["sem_leak_hit"].to_numpy() > 0,
            "keyl": sem_sco["sem_keylogger_hit"].to_numpy() > 0,
            "night": n_sco.reindex(sco_ids).fillna(False).to_numpy().astype(bool),
        }
        out = {"n_score": len(sco_ids), "n_score_pos": int(y_sco.sum()),
               "flag_rows": {k: int(v.sum()) for k, v in fl.items()},
               "flag_pos_rows": {k: int(y_sco[v].sum()) for k, v in fl.items()},
               "struct": {"roc_auc": evaluation.evaluate(y_sco, p_st, rid_sco)["roc_auc"]}, "hybrids": {}}
        for name, sc in hybrids(p_st, p_sem, fl).items():
            mm = evaluation.evaluate(y_sco, sc, rid_sco)
            dlt = R2.row_delta(y_sco, sc, p_st, rid_sco)
            out["hybrids"][name] = {"roc_auc": mm["roc_auc"], "average_precision": mm["average_precision"],
                                    "recall_at_5pct": mm["recall_at_5pct"], "delta_auc": dlt["roc_auc"]}
            log(f"D1 {cut} {name:18s} AUC={mm['roc_auc']:.4f} Δ={dlt['roc_auc']['delta']:+.4f} "
                f"[{dlt['roc_auc']['ci_low']:+.4f}, {dlt['roc_auc']['ci_high']:+.4f}]")
        D1[cut] = out

    res = {
        "protocol": "v2 discovery (U train+test pool, D1 train temporal proxy); no oot flag / events",
        "model": MR.XGB_FIXED, "bootstrap": {"B": B, "seed": 20261220},
        "flags_rows": {k: int(v.sum()) for k, v in flags.items()},
        "flags_pos_rows": {k: int(y[v].sum()) for k, v in flags.items()},
        "error_analysis_struct_seed42": err, "U": U, "D1": D1,
        "runtime_s": round(time.time() - t_all, 1),
    }
    (OUT / "c3_round3.json").write_text(json.dumps(R2._j(res), indent=1))
    log(f"wrote {OUT / 'c3_round3.json'} in {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()

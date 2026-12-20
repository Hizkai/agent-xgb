"""C3 Round 2 — D1 (temporal proxy) under two model settings.

D1 is the discovery stand-in for the primary T2 track (known users, later
window): features from train events <= cut (fit) score rows built from events
> cut, label = train window flag.  The fixed XGB (``min_child_weight=5``)
cannot split on the rare scenario hits, so the same comparison is repeated
with ``min_child_weight=1`` to see whether the semantic block carries signal
for the temporal track once the model can express it.

Run: ``uv run python -m experiments.campaign.c3_round2_d1_mcw``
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
from experiments.campaign import model1_features as MF
from experiments.campaign import model1_run as MR
from experiments.campaign import semantics_v2_block as SB

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "campaign"
CACHE = ROOT / ".cache" / "campaign"
CONFIGS = ("struct", "struct+sem", "struct+scen", "struct+sem_placebo")


def d1_frames(cut: str) -> dict[str, pd.DataFrame]:
    """struct + sem frames for the fit / score sub-windows of one cut (cached)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    paths = {k: CACHE / f"c3r2_d1_{cut}_{k}.parquet" for k in ("st_fit", "st_sco", "sem_fit", "sem_sco")}
    if all(p.exists() for p in paths.values()):
        return {k: pd.read_parquet(p).set_index("sample_id") for k, p in paths.items()}
    ev = data.scan_events("train")
    c = pl.lit(cut).str.to_datetime("%Y-%m-%d") + pl.duration(days=1)
    fit_ev, sco_ev = ev.filter(pl.col("ts") < c), ev.filter(pl.col("ts") >= c)
    with R2.patched_scan({"train": fit_ev}):
        st_fit = MF.structural_features("train")
    with R2.patched_scan({"train": sco_ev}):
        st_sco = MF.structural_features("train")
    frames = {"st_fit": st_fit, "st_sco": st_sco, "sem_fit": SB.sem_features(fit_ev), "sem_sco": SB.sem_features(sco_ev)}
    for k, df in frames.items():
        df.reset_index().to_parquet(paths[k], index=False)
    return frames


def main() -> None:
    t0 = time.time()
    lab = data.load_labels("train").sort("sample_id")
    y_map = dict(zip(lab["sample_id"].to_list(), lab["flag"].to_list()))
    params = {"fixed": MR.XGB_FIXED, "mcw1": {**MR.XGB_FIXED, "min_child_weight": 1}}
    res: dict = {"protocol": "v2 D1 temporal proxy (train only); label = train window flag",
                 "params": params, "cuts": {}}
    for cut in ("2010-06-30", "2010-04-30"):
        fr = d1_frames(cut)
        fit_ids, sco_ids = fr["st_fit"].index.to_numpy(), fr["st_sco"].index.to_numpy()
        y_fit = np.array([y_map[u] for u in fit_ids])
        y_sco = np.array([y_map[u] for u in sco_ids])
        rid = np.array([f"{u}::d1" for u in sco_ids])
        cfg_fit = R2.configs(fr["st_fit"], fr["sem_fit"], R2.user_permute(fr["sem_fit"], fit_ids))
        cfg_sco = R2.configs(fr["st_sco"], fr["sem_sco"], R2.user_permute(fr["sem_sco"], sco_ids))
        out = {"n_fit": len(fit_ids), "n_fit_pos": int(y_fit.sum()), "n_score": len(sco_ids),
               "n_score_pos": int(y_sco.sum()),
               "scenario_hits": {k: {"fit": int((fr["sem_fit"][k] > 0).sum()), "score": int((fr["sem_sco"][k] > 0).sum())}
                                 for k in ("sem_leak_hit", "sem_keylogger_hit", "sem_job_hit", "sem_scenario_hit")},
               "configs": {}, "deltas": {}}
        R2.log(f"D1 {cut}: fit {len(fit_ids)} rows/{y_fit.sum()} pos, score {len(sco_ids)} rows/{y_sco.sum()} pos; "
               f"hits {out['scenario_hits']}")
        preds: dict = {}
        for pname, par in params.items():
            for name in CONFIGS:
                m = xgb.XGBClassifier(**par)
                m.fit(cfg_fit[name].to_numpy(np.float32), y_fit)
                p = m.predict_proba(cfg_sco[name].to_numpy(np.float32))[:, 1]
                preds[(pname, name)] = p
                mm = evaluation.evaluate(y_sco, p, rid)
                out["configs"][f"{name}|{pname}"] = {"roc_auc": mm["roc_auc"],
                                                     "average_precision": mm["average_precision"],
                                                     "recall_at_5pct": mm["recall_at_5pct"]}
                R2.log(f"D1 {cut} {name:20s} {pname:6s} AUC={mm['roc_auc']:.4f} AP={mm['average_precision']:.4f}")
        pairs = [(pname, name, pname, "struct") for pname in params for name in CONFIGS if name != "struct"]
        pairs += [("mcw1", "struct", "fixed", "struct")]
        for pa, na, pb, nb in pairs:
            d = R2.row_delta(y_sco, preds[(pa, na)], preds[(pb, nb)], rid)
            out["deltas"][f"{na}|{pa} - {nb}|{pb}"] = d
            a = d["roc_auc"]
            R2.log(f"D1 {cut} Δ {na}|{pa} - {nb}|{pb}: {a['delta']:+.4f} [{a['ci_low']:+.4f},{a['ci_high']:+.4f}]")
        res["cuts"][cut] = out
    res["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "c3_round2_d1_mcw.json").write_text(json.dumps(R2._j(res), indent=1))
    R2.log(f"wrote {OUT / 'c3_round2_d1_mcw.json'} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

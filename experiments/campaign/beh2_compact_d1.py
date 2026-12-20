"""D1 compact-subset check (struct + beh_core / + eda_core); no oot read."""

from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path

import numpy as np
import xgboost as xgb

from agentxgb import BOOTSTRAP_SEED, data, evaluation
from experiments.campaign import beh2_eval as BE
from experiments.campaign import beh2_features as BF
from experiments.campaign import model1_run as R

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "campaign" / "beh2_compact_d1.json"

BEH_CORE = [
    "beh_frac_night0005",
    "beh_days_night0005_frac",
    "beh_frac_hour06",
    "beh_hour_hhi",
    "beh_day_last_hour_mean",
    "beh_day_cv",
    "beh_day_gini",
    "beh_last_event_pos",
    "beh_active_day_coverage",
    "beh_inner_gap_p90",
    "beh_sess_dur_mean",
    "beh_host_entropy_diff",
]
EDA_CORE = [
    "eda_night_hit",
    "eda_hour06_hit",
    "eda_wikileaks_hit",
    "eda_keylogger_hit",
    "eda_jobhunt_late",
    "eda_early_stop_heavy",
    "eda_remote_high",
]


def main() -> None:
    t0 = time.time()
    ws_tr, we_tr = BF.WINDOWS["train"]
    lab = data.load_labels("train").sort("sample_id")
    label_map = dict(zip(lab["sample_id"].to_list(), lab["flag"].to_list()))
    res = {"generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "cuts": {}}
    for cut_name, (early_end, late_start) in BF.D1_CUTS.items():
        tc = time.time()
        early_lf = BF.subset_events("train", ws_tr, early_end)
        late_lf = BF.subset_events("train", late_start, we_tr)
        e_all = BF.struct_features(early_lf).join(
            BF.behavior_and_eda_features(early_lf, ws_tr, early_end), how="outer"
        ).sort_index()
        l_all = BF.struct_features(late_lf).join(
            BF.behavior_and_eda_features(late_lf, late_start, we_tr), how="outer"
        ).sort_index()
        y_fit = np.array([label_map[u] for u in e_all.index])
        y_score = np.array([label_map[u] for u in l_all.index])
        rid_l = np.array([f"{u}::d1_compact_{cut_name}" for u in l_all.index])
        st = [c for c in e_all.columns if c.startswith("st_")]
        sets = {
            "struct": st,
            "struct+beh_core": st + BEH_CORE,
            "struct+eda_core": st + EDA_CORE,
            "struct+beh_core+eda_core": st + BEH_CORE + EDA_CORE,
        }
        scores = {}
        cut_res = {"sets": {}, "paired_deltas": {}}
        for name, cols in sets.items():
            clf = xgb.XGBClassifier(**R.XGB_FIXED)
            clf.fit(e_all[cols].to_numpy(np.float32), y_fit)
            score = clf.predict_proba(l_all[cols].to_numpy(np.float32))[:, 1]
            scores[name] = score
            m = evaluation.evaluate(y_score, score, rid_l)
            cut_res["sets"][name] = {"n_features": len(cols), "metrics": m}
            print(f"  D1[{cut_name}] {name:26s} AUC={m['roc_auc']:.4f} AP={m['average_precision']:.4f}", flush=True)
        for a, b in [("struct+beh_core", "struct"), ("struct+eda_core", "struct"),
                     ("struct+beh_core+eda_core", "struct")]:
            pd_ = evaluation.paired_delta(y_score, scores[a], scores[b], rid_l, B=2000, seed=BOOTSTRAP_SEED)
            cut_res["paired_deltas"][f"{a} - {b}"] = pd_
            print(f"  ΔD1[{cut_name}] {a} - {b}: {pd_['delta']['roc_auc']:+.4f} "
                  f"CI=[{pd_['ci_low']['roc_auc']:+.4f},{pd_['ci_high']['roc_auc']:+.4f}]", flush=True)
        cut_res["runtime_s"] = round(time.time() - tc, 1)
        res["cuts"][cut_name] = cut_res
        OUT.write_text(json.dumps(BE._j(res), indent=2, ensure_ascii=False))
    res["runtime_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(BE._j(res), indent=2, ensure_ascii=False))
    print(f"wrote {OUT} ({res['runtime_s']}s)", flush=True)


if __name__ == "__main__":
    main()

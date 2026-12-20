"""C3 Round 2 — mechanism diagnostic: is the semantic block's signal masked by
``min_child_weight``?

The protocol's fixed XGB uses ``min_child_weight=5`` (hessian sum per child).
A hit indicator with 9–12 positive rows (the leak / keylogger scenario pages)
has Σh < 5, so the fixed model *cannot* split on it at all.  This script runs
the same U protocol with two model settings:

* ``fixed``  : C4's frozen hyper-parameters (mcw = 5)
* ``mcw1``   : identical except ``min_child_weight = 1``

for ``struct`` / ``struct+sem`` / ``struct+scen`` / placebo, on all three U
seeds.  The comparison that isolates the block is **within** a model setting
(``struct+sem − struct`` under mcw1); ``struct(mcw1) − struct(fixed)`` shows
what the looser regularisation does to the baseline itself.

Run: ``uv run python -m experiments.campaign.c3_round2_mcw``
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from agentxgb import data, evaluation
from experiments.campaign import model1_run as MR
from experiments.campaign import c3_round2 as R2
from experiments.campaign import semantics_v2_block as SB

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "campaign"
CONFIGS = ("struct", "struct+sem", "struct+scen", "struct+sem_placebo", "sem")


def main() -> None:
    t0 = time.time()
    st = {s: R2.load_struct(s) for s in ("train", "test")}
    sem = {s: SB.sem_split(s).reindex(st[s].index) for s in ("train", "test")}
    lab = {s: data.load_labels(s).sort("sample_id") for s in ("train", "test")}
    U_st = pd.concat([st["train"], st["test"]], axis=0).reset_index(drop=True)
    U_sem = pd.concat([sem["train"], sem["test"]], axis=0).reset_index(drop=True)
    y = np.concatenate([lab["train"]["flag"].to_numpy(), lab["test"]["flag"].to_numpy()]).astype(int)
    users = np.concatenate([lab["train"]["sample_id"].to_numpy(), lab["test"]["sample_id"].to_numpy()])
    rid = np.array([f"{u}::{s}" for u, s in zip(users, ["train"] * len(st["train"]) + ["test"] * len(st["test"]))])
    folds = {seed: MR.make_folds(y, users, seed)[0] for seed in MR.U_SEEDS}
    cfg = R2.configs(U_st, U_sem, R2.user_permute(U_sem, users))
    params = {"fixed": MR.XGB_FIXED, "mcw1": {**MR.XGB_FIXED, "min_child_weight": 1}}

    res: dict = {"protocol": "v2 U pool (train+test), 5-fold user-grouped CV, seeds 42/20261220/7",
                 "params": params, "configs": {}, "deltas": {}}
    oofs: dict = {}
    for pname, par in params.items():
        for name in CONFIGS:
            X = cfg[name].to_numpy(np.float32)
            per = {}
            for seed in MR.U_SEEDS:
                oof = MR.xgb_oof(X, y, folds[seed], par)
                oofs[(pname, name, seed)] = oof
                m = evaluation.evaluate(y, oof, rid)
                per[str(seed)] = {"roc_auc": m["roc_auc"], "average_precision": m["average_precision"],
                                  "recall_at_5pct": m["recall_at_5pct"]}
            aucs = [per[str(s)]["roc_auc"] for s in MR.U_SEEDS]
            res["configs"][f"{name}|{pname}"] = {"n_features": int(X.shape[1]), "per_seed": per,
                                                 "mean_auc": float(np.mean(aucs)), "std_auc": float(np.std(aucs, ddof=1))}
            R2.log(f"{name:20s} {pname:6s} " + " / ".join(f"{a:.4f}" for a in aucs) + f"  mean={np.mean(aucs):.4f}")
    for pname in params:
        for name in CONFIGS:
            if name == "struct":
                continue
            per = {}
            for seed in MR.U_SEEDS:
                d = MR.cluster_delta_ci(y, oofs[(pname, name, seed)], oofs[(pname, "struct", seed)], users)
                per[str(seed)] = {"delta": d["delta"], "ci_low": d["ci_low"], "ci_high": d["ci_high"], "mde80": d["mde80"]}
            dl = [per[str(s)]["delta"] for s in MR.U_SEEDS]
            res["deltas"][f"{name} - struct | {pname}"] = {"per_seed": per, "mean_delta": float(np.mean(dl)),
                                                           "n_seeds_positive": int(sum(d > 0 for d in dl))}
            R2.log(f"Δ {name:20s} - struct | {pname:6s} " + " / ".join(f"{d:+.4f}" for d in dl)
                   + f"  mean={np.mean(dl):+.4f} ({sum(d > 0 for d in dl)}/3 >0)")
    for seed in MR.U_SEEDS:
        d = MR.cluster_delta_ci(y, oofs[("mcw1", "struct", seed)], oofs[("fixed", "struct", seed)], users)
        res["deltas"].setdefault("struct(mcw1) - struct(fixed)", {"per_seed": {}})[  "per_seed"][str(seed)] = {
            "delta": d["delta"], "ci_low": d["ci_low"], "ci_high": d["ci_high"], "mde80": d["mde80"]}
    res["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "c3_round2_mcw.json").write_text(json.dumps(R2._j(res), indent=1))
    R2.log(f"wrote {OUT / 'c3_round2_mcw.json'} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

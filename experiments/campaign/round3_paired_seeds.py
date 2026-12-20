"""Round 3 §3.2 C4 addendum: per-seed U paired cluster deltas (B=2000) for
struct - B0 and struct - B2c-tuned (both controls), all 3 fold seeds, with
guardrail metrics (AP, R@5%), using evaluation.paired_delta(groups=).

Reads cached U OOFs from .cache/campaign_v3/u_oofs.npz (round3_fill); no oot.
Writes results/campaign/round3_paired_seeds.json.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from agentxgb import BOOTSTRAP_SEED, evaluation
from experiments.campaign import c4_baseline_freeze as FZ

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE = PROJECT_ROOT / ".cache" / "campaign_v3"
OUT = PROJECT_ROOT / "results" / "campaign" / "round3_paired_seeds.json"
U_SEEDS = [42, 20261220, 7]
B_BOOT = 2000
PAIRS = [("struct", "B0"), ("struct", "B2c-tuned")]


def _j(x):
    if isinstance(x, dict):
        return {str(k): _j(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_j(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        x = x.item()
    if isinstance(x, float) and (x != x or abs(x) == float("inf")):
        return None
    return x


def main():
    t0 = time.time()
    d = np.load(CACHE / "u_oofs.npz", allow_pickle=True)
    y = d["y"]
    users = d["users"]
    keys = d["keys"]
    out = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": "v2.2 §3.2 C4 supplementation; evaluation.paired_delta(groups=) B=2000 preview",
        "B": B_BOOT, "seed_bootstrap": BOOTSTRAP_SEED, "fold_seeds": U_SEEDS,
        "pairs": {}, "multiseed": {},
    }
    for a, b in PAIRS:
        pname = f"{a} - {b}"
        per = {}
        for s in U_SEEDS:
            sa = d[f"{s}__{a}"]
            sb = d[f"{s}__{b}"]
            t = time.time()
            delta = evaluation.paired_delta(y, sa, sb, keys, B=B_BOOT,
                                            seed=BOOTSTRAP_SEED, groups=users)
            ma = evaluation.evaluate(y, sa, keys, groups=users)
            mb = evaluation.evaluate(y, sb, keys, groups=users)
            keep = ("roc_auc", "average_precision", "recall_at_5pct")
            per[str(s)] = {
                "point": {
                    "cand": {m: ma[m] for m in keep},
                    "base": {m: mb[m] for m in keep},
                },
                "delta": {m: delta["delta"][m] for m in keep},
                "ci_low": {m: delta["ci_low"][m] for m in keep},
                "ci_high": {m: delta["ci_high"][m] for m in keep},
                "se": {m: delta["se"][m] for m in keep},
                "mde80": {m: delta["mde80"][m] for m in keep},
                "p_two_sided": {m: delta["p_two_sided"][m] for m in keep},
                "n_groups": delta.get("n_groups"),
                "n_pos_groups": delta.get("n_pos_groups"),
                "n_skipped": delta["n_skipped"],
                "runtime_s": round(time.time() - t, 1),
            }
            print(f"  {pname} seed={s}: dAUC={delta['delta']['roc_auc']:+.4f} "
                  f"[{delta['ci_low']['roc_auc']:+.4f},{delta['ci_high']['roc_auc']:+.4f}] "
                  f"MDE80={delta['mde80']['roc_auc']:.4f} ({time.time()-t:.1f}s)", flush=True)
        auc_d = [per[str(s)]["delta"]["roc_auc"] for s in U_SEEDS]
        out["pairs"][pname] = per
        out["multiseed"][pname] = {
            "delta_auc_seeds": {str(s): per[str(s)]["delta"]["roc_auc"] for s in U_SEEDS},
            "mean_delta_auc": float(np.mean(auc_d)),
            "min_delta_auc": float(np.min(auc_d)),
            "max_delta_auc": float(np.max(auc_d)),
            "n_seeds_positive": int(sum(x > 0 for x in auc_d)),
            "mean_delta_ap": float(np.mean([per[str(s)]["delta"]["average_precision"] for s in U_SEEDS])),
            "mean_delta_r5": float(np.mean([per[str(s)]["delta"]["recall_at_5pct"] for s in U_SEEDS])),
            "U1_U2_read": {
                "seed42_ci_low_gt0": bool(per["42"]["ci_low"]["roc_auc"] > 0),
                "seed42_delta_ge_mde80": bool(per["42"]["delta"]["roc_auc"] >= per["42"]["mde80"]["roc_auc"]),
            },
        }
    out["runtime_seconds"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(_j(out), indent=2, ensure_ascii=False))
    print(f"wrote {OUT} ({out['runtime_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()

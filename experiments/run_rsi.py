"""Stage B · E5 RSI validation runner.

What is measurable on this single-task, user-overlapping dataset (see
docs/validation_plan.md §3.5 / §5):
- Meta-layer Boosting: leave-one-round-out ranking AUC CI + permutation test
  (`--meta-layer <proposals.json>`; concrete, uses `agentxgb.rsi.meta_layer_eval`).
- Judge-first calibration: needs >= 200 human adjudications (`--judge <file>`);
  TODO compute adjudication AUC + CI and the >=0.8 / CI_low>0.7 gate.
- Asset versioning / case library / playbook: process metrics (TODO scan W3
  loop artifacts; naming pass rate >= 30%, rejection-reason coverage, rollback drill).
- Strategy strengthening (cross-time / cross-task): FEASIBILITY ONLY here —
  one task and 100% user overlap; must not be claimed as established.

Usage
-----
    uv run python -m experiments.run_rsi status
    uv run python -m experiments.run_rsi smoke        # synthetic meta-layer wiring
    uv run python -m experiments.run_rsi meta-layer proposals.json

Writes results/rsi_*.json.  Never reads test/oot flags in stage A/B loops.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from agentxgb import BOOTSTRAP_SEED, evaluation, rsi
from experiments import common


# --------------------------------------------------------------------------
# meta-layer (concrete, once proposals exist)
# --------------------------------------------------------------------------
def _proposals_to_arrays(records: list[dict]):
    """Convert proposal records (dicts) to X, y, groups arrays.

    Expected keys per record: ``round`` (group id), ``accepted`` (0/1),
    ``features`` (dict of numeric meta-features: n_hit_users, max_overlap,
    axis_id, rule_complexity, rejection_reason_id, ...).  The caller decides
    the feature encoding (e.g. one-hot outside this function).
    """
    groups = np.array([r["round"] for r in records])
    y = np.array([int(r["accepted"]) for r in records], dtype=int)
    keys = sorted(records[0]["features"].keys())
    X = np.array([[float(r["features"][k]) for k in keys] for r in records], dtype=float)
    return X, y, groups, keys


def run_meta_layer(path: Path | None = None, synthetic: bool = False) -> dict:
    if synthetic:
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        n = 150
        X = rng.normal(size=(n, 4))
        groups = np.repeat(["r1", "r2", "r3"], 50)
        logits = 1.2 * X[:, 0] + 0.6 * X[:, 1] - 0.3 * X[:, 2] + rng.normal(scale=1.0, size=n)
        y = (logits > np.quantile(logits, 0.75)).astype(int)  # ~25% acceptance
        rec = {"meta": {"synthetic": True, "note": "SYNTHETIC wiring check, NOT RSI evidence"},
               "meta_layer": rsi.meta_layer_eval(X, y, groups, n_perm=200, seed=BOOTSTRAP_SEED)}
        print(json.dumps(rec, indent=2, default=float))
        return rec

    if path is None:
        raise SystemExit("provide --meta-layer <proposals.json> or --synthetic")
    records = json.loads(Path(path).read_text())
    if isinstance(records, dict) and "proposals" in records:
        records = records["proposals"]
    X, y, groups, keys = _proposals_to_arrays(records)
    res = rsi.meta_layer_eval(X, y, groups, seed=BOOTSTRAP_SEED)
    out = {
        "meta": {"stage": "B", "experiment": "E5 RSI meta-layer Boosting",
                 "feature_keys": keys, "seeds": {"bootstrap": BOOTSTRAP_SEED},
                 "criterion": "permutation p < 0.05 or LOO ranking AUC 95% CI lower > 0.5"},
        "meta_layer": res,
    }
    common.write_json(common.RESULTS_DIR / "rsi_meta_layer.json", out)
    return out


# --------------------------------------------------------------------------
# judge-first calibration (needs human adjudications, TODO)
# --------------------------------------------------------------------------
def run_judge_calibration(path: Path | None = None) -> dict:
    """Stage-B contract: adjudication AUC with CI; gate n>=200, AUC>=0.8, CI_low>0.7.

    TODO(stage B): load human adjudications ``[(sample_id, human_accept, judge_score)]``
    with >= 200 rows (including placebo negatives); compute
    ``evaluation.evaluate(human, judge_score, sample_id)`` + bootstrap AUC CI
    (same user-level resampling protocol) and return the gate verdict.
    Requires manual labels — if unavailable, judge is reference-only and
    every promotion still needs human sign-off (G6).
    """
    if path is None:
        return {
            "status": "not_run",
            "reason": "requires >= 200 human adjudications (judge-first calibration)",
            "gate": {"n_min": 200, "auc_min": 0.8, "ci_low_min": 0.7},
        }
    raise NotImplementedError("TODO(stage B): load human adjudications and compute AUC+CI")


# --------------------------------------------------------------------------
# process / asset metrics (TODO scan W3 loop artifacts)
# --------------------------------------------------------------------------
def run_process_metrics(artifacts_dir: Path | None = None) -> dict:
    """Process metrics for RSI artifacts (case library / playbook / versioning).

    TODO(stage B): scan W3 loop state:
      - naming pass rate (target >= 30%)
      - rejection reason -> playbook rule ID coverage (>= 80%)
      - duplicate proposal rate (per round, should decrease)
      - rollback drill success / time
      - L1-vs-L2 / proxy-metric failure rate (needs expert labels)
    """
    return {
        "status": "not_run",
        "reason": "W3 loop artifacts not available yet",
        "definitions": {
            "naming_pass_rate_target": 0.30,
            "rejection_reason_coverage_target": 0.80,
            "rollback_drill": "success 100% reproducible",
            "proxy_failure_rate_redline": 0.50,
        },
    }


def feasibility_matrix() -> dict:
    return {
        "asset_versioning_rollback": "measurable (engineering process)",
        "case_library_playbook": "measurable (process metrics)",
        "meta_layer_boosting": "testable if >= ~150 proposals (n<100 feasibility only)",
        "judge_first_calibration": "requires >= 200 human adjudications",
        "product_strengthening": "milestone only (OOT final read, budget 1 left)",
        "strategy_strengthening": "NOT establishable: single task + 100% user overlap; feasibility only",
        "we_runs": "no L3 online feedback -> semi-automatic with HITL hard gates",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="E5 RSI validation (stage B)")
    ap.add_argument("cmd", nargs="?", default="status",
                    choices=["status", "smoke", "meta-layer", "judge", "process"])
    ap.add_argument("--meta-layer", dest="meta_path", default=None)
    ap.add_argument("--judge", dest="judge_path", default=None)
    args = ap.parse_args(argv)

    if args.cmd == "status":
        print(json.dumps({
            "feasibility_matrix": feasibility_matrix(),
            "judge": run_judge_calibration(None),
            "process": run_process_metrics(None),
        }, indent=2))
        return 0
    if args.cmd == "smoke":
        run_meta_layer(synthetic=True)
        return 0
    if args.cmd == "meta-layer":
        run_meta_layer(Path(args.meta_path) if args.meta_path else None)
        return 0
    if args.cmd == "judge":
        out = run_judge_calibration(Path(args.judge_path) if args.judge_path else None)
        print(json.dumps(out, indent=2))
        return 0
    if args.cmd == "process":
        print(json.dumps(run_process_metrics(None), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())

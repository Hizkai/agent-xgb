"""Stage B mechanism-gate runner: E2 calibration + E3 semantic-vs-control.

Depends on W3 growth-core modules (``agentxgb.{taxonomy,features,scoring,miner,loop}``
and ``docs/growth.md``).  Stage A wrote the validation plan and the reusable
statistics in ``agentxgb.rsi``; this file is the stage-B skeleton with exact
contracts and TODO markers.

Usage
-----
    uv run python -m experiments.run_gates --help
    uv run python -m experiments.run_gates calibration      # E2 (needs W3)
    uv run python -m experiments.run_gates semantic-control # E3 (needs W3)
    uv run python -m experiments.run_gates smoke            # synthetic wiring check

Outputs (stage B)
-----------------
    results/gates_calibration.json  + reports/gates_calibration.md
    results/gates_semantic_control.json + reports/gates_semantic_control.md

Pre-registered criteria (docs/validation_plan.md §3.2 / §3.3, do not change):
- E2 calibration: Spearman rho(G_tag, retrain ΔAUC) > 0 and one-sided
  permutation p < 0.05 (see ``agentxgb.rsi.spearman_calibration``).
- E3 semantic vs control: ΔG = G_split − max(G_ctl, G_rand) user-level paired
  bootstrap 95% CI lower bound > 0 (B >= 2000, seed 20261220).

Stage A discipline: never read test/oot flags.  Stage B uses train OOF only;
test / OOT are milestone/evaluator reads.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from agentxgb import BOOTSTRAP_SEED, evaluation, rsi
from experiments import common

RESULTS_DIR = common.RESULTS_DIR


# --------------------------------------------------------------------------
# shared data contracts (W3 will provide these; documented for stage B)
# --------------------------------------------------------------------------
@dataclass
class CandidateSpec:
    """One candidate semantic label (produced by W3 miner / taxonomy)."""

    tag_id: str
    name: str
    hit_mask: np.ndarray          # bool [n_train_users] aligned with common.train_ids()
    residual_gain: float          # G_tag = ½·G²/(H+λ) on current main OOF residual
    meta: dict                    # coverage, axis, op, rule complexity, etc.


def _require_w3():
    """Import W3 modules lazily; raise a clear message when not landed yet."""
    missing = []
    for mod in ("taxonomy", "features", "scoring", "miner", "loop"):
        try:
            __import__(f"agentxgb.{mod}")
        except ImportError:
            missing.append(mod)
    if missing:
        raise NotImplementedError(
            "W3 growth-core modules not available yet: " + ", ".join(missing) +
            ". Stage B runs after W3 lands (see docs/growth.md).")
    return True


def check_w3_ready() -> dict:
    """Report which W3 modules are present (used by --status / --help)."""
    status = {}
    for mod in ("taxonomy", "features", "scoring", "miner", "loop"):
        try:
            __import__(f"agentxgb.{mod}")
            status[mod] = True
        except ImportError:
            status[mod] = False
    status["docs_growth_md"] = (common.PROJECT_ROOT / "docs" / "growth.md").exists()
    return status


# --------------------------------------------------------------------------
# E2 · calibration gate (Spearman residual gain <-> retrain ΔAUC)
# --------------------------------------------------------------------------
def build_calibration_candidates(n_candidates: int = 40) -> list[CandidateSpec]:
    """Stage-B contract: generate 30–50 diverse semantic candidates via W3.

    TODO(stage B, W3): replace with W3 calls, e.g.::

        from agentxgb import taxonomy, features, scoring, miner
        # 1) current main = B1 (pre-registered starting point); get train OOF
        #    scores and residuals g_i = p_i − y_i, h_i = p_i(1−p_i)
        # 2) miner.generate_candidates(main_residuals, taxonomy, K=n_candidates)
        #    -> structured proposals (hit masks + compiled matchers, coverage
        #       in [0.5%, 20%], diverse axes)
        # 3) scoring.residual_gain(g, h, hit_mask, lam=1.0) -> G_tag per candidate
        # 4) dedupe near-identical hit sets (Jaccard > 0.9) to keep the
        #    rank correlation meaningful

    The pre-registered spec says: 30–50 candidates, coverage 0.5%–20%,
    no label inspection outside train, deterministic given SEED.
    """
    _require_w3()
    raise NotImplementedError("TODO(stage B): wire W3 miner/scoring candidates here")


def calibration_retrain_deltas(
    candidates: Sequence[CandidateSpec],
    main: str = "B1",
    B: int = common.B_DEFAULT,
) -> tuple[list[float], list[float], list[dict]]:
    """Stage-B contract: for each candidate, build main+tag features, retrain
    2-fold OOF, compute paired ΔAUC(candidate − main).

    TODO(stage B, W3): replace with W3 features/taxonomy template compilation::

        ids = common.train_ids()
        _, y = common.load_train_labels()
        ids_arr = np.asarray(ids)
        folds = common.make_folds(y)
        # main OOF scores (B1 from frozen features; recompute or cache)
        # for each cand:
        #   X_cand = features.build_tag_features(cand, template_lib, window=...)
        #   X = concat([X_main, X_cand])
        #   score_cand = common.oof_predict(X, y, folds)
        #   d = evaluation.paired_delta(y, score_cand, score_main, ids_arr, B=B,
        #                               seed=BOOTSTRAP_SEED)
        #   delta_auc = d["delta"]["roc_auc"]
        # also persist per-candidate row: tag_id, residual_gain, delta_auc,
        # ci_low, ci_high, se, mde80, coverage, n_features
    """
    _require_w3()
    raise NotImplementedError("TODO(stage B): full retrain per candidate")


def run_calibration(main: str = "B1", n_candidates: int = 40, dry_run: bool = False) -> dict:
    """Execute E2 and write results/gates_calibration.json."""
    if dry_run:
        # wiring check only: synthetic monotone pairs, clearly labelled
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        gains = rng.normal(size=30)
        deltas = 0.002 * gains + rng.normal(scale=0.001, size=30)
        res = rsi.spearman_calibration(gains, deltas, seed=BOOTSTRAP_SEED)
        out = {"meta": {"dry_run": True, "note": "SYNTHETIC wiring check, NOT the E2 gate"},
               "calibration": res}
        print(json.dumps(out, indent=2, default=float))
        return out

    cands = build_calibration_candidates(n_candidates)
    gains = [c.residual_gain for c in cands]
    delta_aucs, rows = calibration_retrain_deltas(cands, main=main)
    cal = rsi.spearman_calibration(gains, delta_aucs, seed=BOOTSTRAP_SEED)
    out = {
        "meta": {"stage": "B", "experiment": "E2 calibration gate", "main": main,
                 "n_candidates": len(cands), "metrics_version": evaluation.METRICS_VERSION,
                 "seeds": {"bootstrap": BOOTSTRAP_SEED, "model": 42},
                 "splits_used": ["train"]},
        "calibration": cal,
        "candidates": rows,
        "verdict": {
            "passed": cal["passed"],
            "meaning_success": "residual gain orders retrain ΔAUC — cheap prefilter legal",
            "meaning_failure": "prefilter illegal -> expensive retrain or route A",
            "criterion": "rho > 0 and one-sided permutation p < 0.05",
        },
    }
    common.write_json(RESULTS_DIR / "gates_calibration.json", out)
    return out


# --------------------------------------------------------------------------
# E3 · semantic split vs same-cardinality non-semantic controls
# --------------------------------------------------------------------------
def run_semantic_control(parent_tag: str | None = None, dry_run: bool = False) -> dict:
    """Execute E3: G_split vs G_ctl (frequency quantile bins) / G_rand.

    Stage-B contract (TODO W3 scoring):
      1. pick parent P and candidate semantic split P -> {c_1..c_m}
         (partition: exclusive, children cover >= 1−ε of parent hits);
      2. residual = OOF residual of main with P's feature group removed
         (retrain main−P once, g_i = p_i − y_i, h_i = p_i(1−p_i));
      3. G_split = scoring.split_gain(g, h, parent_mask, child_masks, lam=1.0, gamma);
         G_ctl   = same formula with children = m quantile bins of host frequency
                   inside the parent's hit hosts (same cardinality);
         G_rand  = average / high quantile over 200 random m-way host partitions;
      4. user-level paired bootstrap (B >= 2000, seed 20261220):
         ΔG = G_split − max(G_ctl, G_rand); CI lower > 0 -> pass.
    """
    if dry_run:
        out = {"meta": {"dry_run": True, "note": "E3 skeleton; requires W3 scoring"},
               "criterion": "ΔG bootstrap 95% CI lower > 0"}
        print(json.dumps(out, indent=2))
        return out
    _require_w3()
    raise NotImplementedError("TODO(stage B): wire W3 scoring / controls")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage B mechanism gates (E2 / E3)")
    ap.add_argument("gate", choices=["calibration", "semantic-control", "smoke", "status"],
                    nargs="?", default="status")
    ap.add_argument("--main", default="B1")
    ap.add_argument("--n-candidates", type=int, default=40)
    args = ap.parse_args(argv)

    if args.gate == "status":
        print(json.dumps(check_w3_ready(), indent=2))
        return 0
    if args.gate == "smoke":
        run_calibration(dry_run=True)
        run_semantic_control(dry_run=True)
        return 0
    if args.gate == "calibration":
        run_calibration(main=args.main, n_candidates=args.n_candidates)
        return 0
    if args.gate == "semantic-control":
        run_semantic_control()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())

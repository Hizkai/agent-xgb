"""Stage B · E4 growth-loop validation (B3 vs B1 / B2b) + E6 candidate audits.

Depends on W3 growth-core outputs (``agentxgb.loop`` / ``docs/growth.md``).
The gate machinery is concrete and reuses ``agentxgb.evaluation`` +
``agentxgb.rsi.check_gates``; only loading W3 artifacts is left as TODO.

Usage
-----
    uv run python -m experiments.run_growth_validation --status
    uv run python -m experiments.run_growth_validation --pair-check <json>  # not used
    uv run python -m experiments.run_growth_validation                        # stage B

Pre-registered gates (docs/metrics.md v1 §6.2, unchanged):
  G1 select OOF ΔROC-AUC paired bootstrap 95% CI lower > 0
  G2 both folds ΔROC-AUC > 0
  G3 ΔROC-AUC >= measured MDE80 (2.8·SE_Δ) and >= 0.01
  G4 ΔRecall@5% 95% CI lower >= -0.05
  G5 ΔAP 95% CI lower >= -0.03
  G6 human sign-off (never automated)

Outputs (stage B): results/validation_growth.json, reports/validation_growth.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from agentxgb import BOOTSTRAP_SEED, SEED, evaluation, rsi
from experiments import common


def gate_report_for_pair(
    y: np.ndarray,
    score_candidate: np.ndarray,
    score_main: np.ndarray,
    ids,
    folds,
    B: int = common.B_DEFAULT,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Concrete: paired_delta + per-fold deltas + rsi.check_gates for one pair.

    Reusable for B3−B1, B3−B2b, B3−B0, candidate-vs-main shadow rounds, etc.
    Returns the full gate evaluation plus the compact metrics of both arms.
    """
    ids_arr = np.asarray(ids)
    delta = evaluation.paired_delta(y, score_candidate, score_main, ids_arr, B=B, seed=seed)
    fold_deltas = common.fold_deltas(y, score_candidate, score_main, ids_arr, folds)
    gates = rsi.check_gates(delta, fold_deltas)
    return {
        "candidate_metrics": evaluation.evaluate(y, score_candidate, ids_arr),
        "main_metrics": evaluation.evaluate(y, score_main, ids_arr),
        "paired_delta": {
            "roc_auc": {k: delta[k]["roc_auc"] for k in
                        ("delta", "ci_low", "ci_high", "se", "mde80", "p_two_sided")},
            "average_precision": {k: delta[k]["average_precision"] for k in
                                  ("delta", "ci_low", "ci_high", "se", "mde80", "p_two_sided")},
            "recall_at_5pct": {k: delta[k]["recall_at_5pct"] for k in
                               ("delta", "ci_low", "ci_high", "se", "mde80", "p_two_sided")},
            "B": delta["B"], "seed": delta["seed"], "n": delta["n"], "n_pos": delta["n_pos"],
            "metrics_version": delta["metrics_version"],
        },
        "fold_deltas": fold_deltas,
        "gates": gates,
    }


def run_gate_suite(
    y: np.ndarray,
    b3_score: np.ndarray,
    baselines_scores: dict[str, np.ndarray],
    ids,
    folds,
    B: int = common.B_DEFAULT,
) -> dict:
    """Evaluate a candidate B3 system against every baseline (B1 primary, B2b, B0)."""
    out = {}
    for name, sc in baselines_scores.items():
        out[f"B3-{name}"] = gate_report_for_pair(y, b3_score, sc, ids, folds, B=B)
    primary = out.get("B3-B1", {})
    return {
        "pairs": out,
        "primary_gates_B3_vs_B1": primary.get("gates"),
        "all_auto_passed_vs_B1": bool(primary.get("gates", {}).get("all_auto_passed", False)),
    }


def load_b3_and_baselines() -> dict[str, Any]:
    """Stage-B contract: load W3 B3 OOF scores + frozen baseline OOF scores.

    TODO(stage B, W3):
      - read the final B3 version snapshot from the W3 loop artifacts
        (``loop`` writes ``results/growth_loop.json`` / a system bundle with
        joint hash + train OOF scores per round);
      - rebuild or load train OOF scores for B1 / B2b / B0 with the frozen
        protocol (same folds, seed 42, XGB_PARAMS);
      - B4 (same-effort human baseline) OOF scores if available.
    """
    try:
        import agentxgb.loop  # noqa: F401
        import agentxgb.features  # noqa: F401
    except ImportError as e:
        raise NotImplementedError(
            "W3 growth-core modules not available yet (agentxgb.loop / features). "
            "Stage B runs after W3 lands.") from e
    raise NotImplementedError("TODO(stage B): load B3 snapshot + baseline OOF scores")


def run_audit_three_questions(b3_features: pd.DataFrame, baseline_features: pd.DataFrame,
                              hit_masks: dict[str, np.ndarray]) -> dict:
    """Stage-B contract: audit Q1–Q3 for B3 / candidate tags.

    Reuse the stage-A implementations in ``experiments.exp_robustness``:
      Q1 overlap  -> ``agentxgb.rsi.overlap_stats`` (candidate hit vs existing tags)
      Q2 heavy    -> top-1% users by n_events: eval-only and retrain drop
      Q3 window   -> features from first 50% (and 25%) train window events

    TODO(stage B): accept W3 feature frames (label-free) for each window variant
    and apply the same paired_delta / fold-direction checks.
    """
    raise NotImplementedError("TODO(stage B): wire audit three questions for B3")


def run() -> dict:
    """Execute E4 + final growth validation report."""
    data = load_b3_and_baselines()
    ids = common.train_ids()
    _, y = common.load_train_labels()
    folds = common.make_folds(y)
    suite = run_gate_suite(y, data["B3"], {k: data[k] for k in ("B1", "B2b", "B0") if k in data},
                           ids, folds)
    out = {
        "meta": {"stage": "B", "experiment": "E4 growth loop validation",
                 "metrics_version": evaluation.METRICS_VERSION,
                 "seeds": {"model": SEED, "bootstrap": BOOTSTRAP_SEED},
                 "splits_used": ["train"]},
        "suite": suite,
        "audit_three_questions": run_audit_three_questions(
            data["B3_features"], data["B1_features"], data.get("hit_masks", {})),
    }
    common.write_json(common.RESULTS_DIR / "validation_growth.json", out)
    return out


def status() -> dict:
    st = {}
    for mod in ("taxonomy", "features", "scoring", "miner", "loop"):
        try:
            __import__(f"agentxgb.{mod}")
            st[mod] = True
        except ImportError:
            st[mod] = False
    st["results_growth_loop_exists"] = (common.RESULTS_DIR / "growth_loop.json").exists()
    return st


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="E4 growth-loop validation (stage B)")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args(argv)
    if args.status:
        print(json.dumps(status(), indent=2))
        return 0
    run()
    return 0


if __name__ == "__main__":
    sys.exit(main())

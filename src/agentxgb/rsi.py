"""RSI acceptance gates and validation statistics (W4).

Pure helpers built on the frozen protocol of ``docs/metrics.md`` v1:

- :func:`check_gates` — G1–G5 auto gates from a ``paired_delta`` result plus
  per-fold deltas (G6 human sign-off is never auto-granted).
- :func:`compression_tier` — method §6.3 illustrative tiers for E1.
- :func:`overlap_stats` — audit Q1 (hit-set overlap: Jaccard / containment / φ).
- :func:`spearman_calibration` — E2 calibration gate: Spearman(残差增益, 重训
  ΔAUC) with one-sided permutation p-value and bootstrap CI.
- :func:`meta_layer_eval` — E5 RSI meta-layer: leave-one-round-out ranking AUC
  with 95% bootstrap CI + permutation test (method §5.7).

Metrics are never re-implemented here: this module delegates to
``agentxgb.evaluation`` (``evaluate`` / ``single_ci``).  All randomness comes
from explicit seeds; same input → same output.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from agentxgb import BOOTSTRAP_SEED
from agentxgb import evaluation

# Pre-registered thresholds from docs/metrics.md v1 §6.2 — DO NOT change here.
GATE_THRESHOLDS = {
    "g1_ci_low_gt": 0.0,
    "g3_target_delta": 0.01,     # thin-feature Go line (method §5.6)
    "g4_recall5_ci_low_ge": -0.05,
    "g5_ap_ci_low_ge": -0.03,
}

# method §6.3 illustrative compression-loss tiers (NOT hard thresholds)
COMPRESSION_SUCCESS_MAX_GAP = 0.005
COMPRESSION_PARTIAL_MAX_GAP = 0.02


# --------------------------------------------------------------------------
# E1: compression-loss tier
# --------------------------------------------------------------------------
def compression_tier(gap: float) -> dict:
    """Map ``gap = AUC_teacher - AUC_student`` to method §6.3 tiers.

    Tiers are illustrative target lines, not hard acceptance thresholds.
    """
    try:
        g = float(gap)
    except (TypeError, ValueError):
        return {"gap": None, "tier": "undefined", "note": "non-numeric gap"}
    if math.isnan(g):
        return {"gap": None, "tier": "undefined", "note": "NaN gap"}
    if g <= COMPRESSION_SUCCESS_MAX_GAP:
        tier = "成立"
    elif g <= COMPRESSION_PARTIAL_MAX_GAP:
        tier = "部分成立"
    else:
        tier = "不成立"
    return {
        "gap": g,
        "tier": tier,
        "thresholds": {
            "success_le": COMPRESSION_SUCCESS_MAX_GAP,
            "partial_le": COMPRESSION_PARTIAL_MAX_GAP,
        },
        "note": "method §6.3 illustrative target line, not a hard threshold",
    }


# --------------------------------------------------------------------------
# E4: RSI acceptance gates G1–G5 (docs/metrics.md §6.2)
# --------------------------------------------------------------------------
def check_gates(delta: dict, fold_deltas: dict) -> dict:
    """Evaluate G1–G5 from ``evaluation.paired_delta`` output + per-fold deltas.

    Parameters
    ----------
    delta : dict
        Output of ``agentxgb.evaluation.paired_delta`` (keys: ``delta``,
        ``ci_low``, ``mde80`` per metric).
    fold_deltas : dict
        ``{"fold0": {"roc_auc": .., "average_precision": .., "recall_at_5pct": ..}, ...}``
        (metric values may include extra keys; only ``roc_auc`` is used for G2).

    Returns
    -------
    dict with per-gate ``pass`` booleans, values, and ``all_auto_passed``.
    G6 (human sign-off) is always reported as ``pending_human`` (never auto).
    """
    d_auc = float(delta["delta"]["roc_auc"])
    ci_low_auc = float(delta["ci_low"]["roc_auc"])
    mde80_auc = float(delta["mde80"]["roc_auc"])
    ci_low_r5 = float(delta["ci_low"]["recall_at_5pct"])
    ci_low_ap = float(delta["ci_low"]["average_precision"])

    fold_aucs = {k: float(v["roc_auc"]) for k, v in fold_deltas.items()}
    n_folds = len(fold_aucs)

    def _ok(x: float, cond: bool) -> bool:
        return bool(cond) if not (isinstance(x, float) and math.isnan(x)) else False

    g1 = _ok(ci_low_auc, ci_low_auc > GATE_THRESHOLDS["g1_ci_low_gt"])
    g2 = _ok(d_auc, n_folds >= 2 and all(a > 0 for a in fold_aucs.values()))
    g3 = _ok(d_auc, (d_auc >= mde80_auc) and (d_auc >= GATE_THRESHOLDS["g3_target_delta"]))
    g4 = _ok(ci_low_r5, ci_low_r5 >= GATE_THRESHOLDS["g4_recall5_ci_low_ge"])
    g5 = _ok(ci_low_ap, ci_low_ap >= GATE_THRESHOLDS["g5_ap_ci_low_ge"])

    gates = {
        "G1": {"pass": g1, "value": ci_low_auc, "rule": "ci_low(roc_auc) > 0"},
        "G2": {"pass": g2, "value": fold_aucs, "rule": "every fold Δroc_auc > 0"},
        "G3": {
            "pass": g3,
            "value": {"delta_auc": d_auc, "mde80": mde80_auc},
            "rule": "Δroc_auc >= MDE80 and Δroc_auc >= 0.01",
        },
        "G4": {"pass": g4, "value": ci_low_r5, "rule": "ci_low(recall_at_5pct) >= -0.05"},
        "G5": {"pass": g5, "value": ci_low_ap, "rule": "ci_low(average_precision) >= -0.03"},
    }
    return {
        "gates": gates,
        "all_auto_passed": bool(g1 and g2 and g3 and g4 and g5),
        "G6": {"pass": None, "status": "pending_human", "rule": "manual sign-off required"},
        "thresholds": dict(GATE_THRESHOLDS),
        "metrics_version": delta.get("metrics_version", evaluation.METRICS_VERSION),
    }


# --------------------------------------------------------------------------
# E6/R2 Q1: hit-set overlap statistics
# --------------------------------------------------------------------------
def overlap_stats(mask_a, mask_b) -> dict:
    """Jaccard / containment / φ between two boolean hit sets."""
    a = np.asarray(mask_a).astype(bool).ravel()
    b = np.asarray(mask_b).astype(bool).ravel()
    if a.shape != b.shape:
        raise ValueError("mask_a and mask_b must have the same shape")
    n = a.size
    n11 = int(np.sum(a & b))
    n10 = int(np.sum(a & ~b))
    n01 = int(np.sum(~a & b))
    n00 = n - n11 - n10 - n01
    n_a = n11 + n10
    n_b = n11 + n01
    union = n11 + n10 + n01
    denom = math.sqrt((n11 + n10) * (n11 + n01) * (n00 + n10) * (n00 + n01))
    return {
        "n": n,
        "n_a": n_a,
        "n_b": n_b,
        "n_both": n11,
        "jaccard": (n11 / union) if union > 0 else None,
        "containment_a_in_b": (n11 / n_a) if n_a > 0 else None,
        "containment_b_in_a": (n11 / n_b) if n_b > 0 else None,
        "phi": ((n11 * n00 - n10 * n01) / denom) if denom > 0 else None,
    }


# --------------------------------------------------------------------------
# E2: calibration gate — Spearman(residual gain, retrain ΔAUC)
# --------------------------------------------------------------------------
def _spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rho on pre-ranked (or raw) arrays via Pearson on ranks."""
    rx = rankdata(x)
    ry = rankdata(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = math.sqrt(float(np.dot(rx, rx)) * float(np.dot(ry, ry)))
    if denom == 0.0:
        return float("nan")
    return float(np.dot(rx, ry) / denom)


def spearman_calibration(
    gains: Sequence[float],
    delta_aucs: Sequence[float],
    *,
    n_perm: int = 10000,
    n_boot: int = 2000,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Spearman(残差增益, 重训 ΔAUC) with permutation p and bootstrap CI.

    Pre-registered gate (docs/validation_plan.md §3.2): rho > 0 and one-sided
    permutation p < 0.05.  Strength bands are descriptive only.
    """
    x = np.asarray(gains, dtype=np.float64)
    y = np.asarray(delta_aucs, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape:
        raise ValueError("gains and delta_aucs must be 1-D of equal length")
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    n = x.size
    if n < 3:
        return {
            "rho": float("nan"), "n": int(n), "p_perm_one_sided": float("nan"),
            "p_two_sided": float("nan"), "ci_low": float("nan"),
            "ci_high": float("nan"), "n_perm": 0, "n_boot": 0,
            "seed": seed, "passed": False, "reason": "n < 3",
        }

    rho = _spearman_rho(x, y)
    p_two = float("nan")
    sp = spearmanr(x, y)
    p_two = float(getattr(sp, "pvalue", float("nan")))

    rng = np.random.default_rng(seed)
    rx = rankdata(x)
    ry = rankdata(y)
    rx_c = rx - rx.mean()
    ry_c = ry - ry.mean()
    rx_norm = math.sqrt(float(np.dot(rx_c, rx_c)))
    ry_norm = math.sqrt(float(np.dot(ry_c, ry_c)))
    # permutation: permute y ranks (rank vector is invariant to permutation)
    if n_perm > 0:
        perm_rho = np.empty(n_perm, dtype=np.float64)
        for i in range(n_perm):
            p = rng.permutation(ry_c)
            denom = rx_norm * ry_norm
            perm_rho[i] = float(np.dot(rx_c, p) / denom) if denom > 0 else np.nan
        valid = perm_rho[np.isfinite(perm_rho)]
        if valid.size == 0:
            p_one = float("nan")
        else:
            # H1: rho > 0
            p_one = float((1 + np.sum(valid >= rho)) / (valid.size + 1))
    else:
        p_one = float("nan")

    # bootstrap CI over candidates
    if n_boot > 0:
        boot = np.empty(n_boot, dtype=np.float64)
        for i in range(n_boot):
            idx = rng.integers(0, n, size=n)
            boot[i] = _spearman_rho(x[idx], y[idx])
        vb = boot[np.isfinite(boot)]
        if vb.size > 0:
            ci_low, ci_high = np.quantile(vb, [0.025, 0.975])
            ci_low, ci_high = float(ci_low), float(ci_high)
        else:
            ci_low = ci_high = float("nan")
    else:
        ci_low = ci_high = float("nan")

    if not math.isfinite(rho):
        strength = "undefined"
    elif rho >= 0.5:
        strength = "strong"
    elif rho >= 0.3:
        strength = "moderate"
    elif rho > 0:
        strength = "weak"
    else:
        strength = "non_positive"

    passed = bool(math.isfinite(rho) and rho > 0 and math.isfinite(p_one) and p_one < 0.05)
    return {
        "rho": rho,
        "n": int(n),
        "p_perm_one_sided": p_one,
        "p_two_sided": p_two,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_perm": int(n_perm),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "strength": strength,
        "passed": passed,
        "criterion": "rho > 0 and one-sided permutation p < 0.05",
    }


# --------------------------------------------------------------------------
# E5: RSI meta-layer — leave-one-round-out ranking AUC
# --------------------------------------------------------------------------
def meta_layer_eval(
    X,
    y,
    groups,
    *,
    C: float = 1.0,
    n_boot: int = 2000,
    n_perm: int = 500,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Leave-one-round-out ranking AUC for proposal accept/reject meta-model.

    Method §5.7: criterion is permutation p < 0.05 OR 95% CI lower bound of
    leave-one-round-out ranking AUC > 0.5.  With n < 100 proposals this is
    feasibility-only (SE ≈ 0.055 at n=150, 25% acceptance).
    """
    Xa = np.asarray(X, dtype=np.float64)
    ya = np.asarray(y).astype(np.int64)
    ga = np.asarray(groups)
    if Xa.ndim != 2 or Xa.shape[0] != ya.size or ga.size != ya.size:
        raise ValueError("X (n×d), y (n,) and groups (n,) must align")
    n = ya.size
    rounds = list(dict.fromkeys(ga.tolist()))

    def _loo_scores(Xm: np.ndarray, ym: np.ndarray) -> np.ndarray:
        out = np.zeros(n, dtype=np.float64)
        for g in rounds:
            te = ga == g
            tr = ~te
            if not te.any():
                continue
            y_tr = ym[tr]
            if y_tr.min() == y_tr.max():
                out[te] = float(y_tr.mean())
                continue
            sc = StandardScaler()
            Xtr = sc.fit_transform(Xm[tr])
            Xte = sc.transform(Xm[te])
            try:
                clf = LogisticRegression(alpha=1.0 / C, max_iter=1000, solver="lbfgs")
            except TypeError:  # older sklearn uses C
                clf = LogisticRegression(C=C, max_iter=1000, solver="lbfgs")
            clf.fit(Xtr, y_tr)
            out[te] = clf.predict_proba(Xte)[:, 1]
        return out

    scores = _loo_scores(Xa, ya)
    ids = np.arange(n)
    point = evaluation.evaluate(ya, scores, ids)
    rng = np.random.default_rng(seed)
    n_boot = max(2000, int(n_boot))
    boot = np.full(n_boot, np.nan, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = ya[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        boot[i] = evaluation.evaluate(yb, scores[idx], ids[idx])["roc_auc"]
    vb = boot[np.isfinite(boot)]
    if vb.size > 0:
        ci_low, ci_high = np.quantile(vb, [0.025, 0.975])
        ci_low, ci_high = float(ci_low), float(ci_high)
    else:
        ci_low = ci_high = float("nan")

    perm_aucs = np.empty(n_perm, dtype=np.float64)
    for i in range(n_perm):
        yp = ya[rng.permutation(n)]
        sp = _loo_scores(Xa, yp)
        perm_aucs[i] = evaluation.evaluate(yp, sp, ids)["roc_auc"]
    valid = perm_aucs[np.isfinite(perm_aucs)]
    obs = point["roc_auc"]
    if valid.size == 0 or not math.isfinite(obs):
        p_perm = float("nan")
    else:
        p_perm = float((1 + np.sum(valid >= obs)) / (valid.size + 1))

    passed = bool(
        (math.isfinite(p_perm) and p_perm < 0.05)
        or (math.isfinite(ci_low) and ci_low > 0.5)
    )
    return {
        "loo_auc": float(obs),
        "n": int(n),
        "n_pos": int(ya.sum()),
        "accept_rate": float(ya.mean()) if n else float("nan"),
        "n_rounds": len(rounds),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_perm": p_perm,
        "n_perm": int(n_perm),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "feasibility_only": bool(n < 100),
        "sample_note": ("feasibility_only (n < 100; SE ≈ 0.055 at n=150)"
                        if n < 100 else "testable"),
        "passed": passed,
        "criterion": "permutation p < 0.05 or LOO AUC 95% CI lower > 0.5",
    }

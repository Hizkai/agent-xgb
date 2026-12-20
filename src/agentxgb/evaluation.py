"""Frozen evaluation layer (W1) — implements docs/metrics.md v1.

Single source of truth for metrics and paired-bootstrap CIs. W3/W4 MUST
reuse this module (docs/metrics.md §8); do not re-implement metrics elsewhere.

Conventions (pre-registered):
- ROC-AUC: sklearn ``roc_auc_score`` (Mann-Whitney with tie correction).
- AP / "PR-AUC": sklearn ``average_precision_score`` — step-wise, no interpolation.
- Top-K: sort by (-score, sample_id); K = ceil(frac * n); fixed K=100 capped at n.
- KS: max|TPR - FPR| over sklearn ``roc_curve`` thresholds.
- Paired bootstrap: resample users (sample_id) with replacement, shared indices
  across metrics/models, percentile 95% CI, seed 20261220, B >= 2000.
- Degenerate (single-class) resamples are skipped and counted.
"""

from __future__ import annotations

import hashlib
import math
import warnings

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

from agentxgb import BOOTSTRAP_SEED

METRICS_VERSION = "v1"

METRICS = (
    "roc_auc",
    "average_precision",
    "recall_at_1pct",
    "recall_at_2pct",
    "recall_at_5pct",
    "recall_at_100",
    "precision_at_1pct",
    "precision_at_2pct",
    "precision_at_5pct",
    "ks",
)

K_FRACS = {"1pct": 0.01, "2pct": 0.02, "5pct": 0.05}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _as_arrays(y_true, y_score, sample_ids=None):
    y = np.asarray(y_true).astype(np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    if y.ndim != 1 or s.ndim != 1 or y.shape != s.shape:
        raise ValueError("y_true and y_score must be 1-D of equal length")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("y_true must be binary 0/1")
    if not np.isfinite(s).all():
        raise ValueError("y_score must be finite")
    n = y.size
    ids = np.arange(n) if sample_ids is None else np.asarray(sample_ids)
    if ids.shape != (n,):
        raise ValueError("sample_ids must align with y_true")
    return y, s, ids


def _prepare_groups(y: np.ndarray, groups) -> dict | None:
    """Validate cluster ids; return precomputed unique groups + row indices.

    ``groups=None`` -> None (row-level v1 behaviour, byte-identical).
    ``groups`` given (pooled multi-window rows) -> resample unique groups
    with replacement and expand to all rows of the sampled groups.
    """
    if groups is None:
        return None
    g = np.asarray(groups)
    if g.shape != y.shape:
        raise ValueError("groups must align with y_true")
    uniq = np.unique(g)
    row_idx = [np.where(g == u)[0] for u in uniq]
    n_pos_groups = int(sum(1 for idx in row_idx if int(y[idx].sum()) > 0))
    return {"uniq": uniq, "row_idx": row_idx,
            "n_groups": int(len(uniq)), "n_pos_groups": n_pos_groups}


def _draw_indices(rng, n: int, gstat: dict | None) -> np.ndarray:
    """One bootstrap draw: row-level (gstat None) or user-cluster."""
    if gstat is None:
        return rng.integers(0, n, size=n)
    draws = rng.integers(0, gstat["n_groups"], size=gstat["n_groups"])
    return np.concatenate([gstat["row_idx"][j] for j in draws])


def top_k_indices(scores: np.ndarray, ids: np.ndarray, k: int) -> np.ndarray:
    """Indices of the top-k scores; ties broken by sample_id ascending."""
    k = max(1, min(int(k), scores.size))
    order = np.lexsort((ids, -scores))
    return order[:k]


def _metric_values(y: np.ndarray, s: np.ndarray, ids: np.ndarray) -> dict[str, float]:
    """All METRICS for one (sub)sample. NaN where undefined."""
    n = y.size
    n_pos = int(y.sum())
    out: dict[str, float] = {}

    if n_pos == 0 or n_pos == n:
        out["roc_auc"] = float("nan")
        out["average_precision"] = float("nan")
        out["ks"] = float("nan")
    else:
        out["roc_auc"] = float(roc_auc_score(y, s))
        out["average_precision"] = float(average_precision_score(y, s))
        fpr, tpr, _ = roc_curve(y, s)
        out["ks"] = float(np.max(tpr - fpr))

    for name, frac in K_FRACS.items():
        k = math.ceil(frac * n)
        idx = top_k_indices(s, ids, k)
        tp = int(y[idx].sum())
        out[f"recall_at_{name}"] = tp / n_pos if n_pos > 0 else float("nan")
        out[f"precision_at_{name}"] = tp / idx.size

    idx = top_k_indices(s, ids, min(100, n))
    tp = int(y[idx].sum())
    out["recall_at_100"] = tp / n_pos if n_pos > 0 else float("nan")
    return out


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def evaluate(y_true, y_score, sample_ids=None, groups=None) -> dict:
    """Point metrics + sample composition (aggregate only).

    ``groups`` given (pooled rows, e.g. user id) adds n_groups/n_pos_groups
    cluster fields (PROTOCOL_V2 §8.2); ``groups=None`` is v1 byte-identical.
    """
    y, s, ids = _as_arrays(y_true, y_score, sample_ids)
    gstat = _prepare_groups(y, groups)
    out = _metric_values(y, s, ids)
    n = y.size
    n_pos = int(y.sum())
    out.update(
        n=n,
        n_pos=n_pos,
        n_neg=n - n_pos,
        pos_rate=n_pos / n if n else float("nan"),
        metrics_version=METRICS_VERSION,
    )
    if gstat is not None:
        out["n_groups"] = gstat["n_groups"]
        out["n_pos_groups"] = gstat["n_pos_groups"]
    return out


def paired_delta(
    y_true,
    score_a,
    score_b,
    sample_ids=None,
    B: int = 2000,
    seed: int = BOOTSTRAP_SEED,
    groups=None,
) -> dict:
    """Paired bootstrap for Δ = M(a) − M(b), all METRICS, shared resamples.

    Resampling unit = row = sample_id (v1); when ``groups`` is given (pooled
    multi-window rows), resample unique groups with replacement and expand to
    all rows of sampled groups (user-cluster bootstrap, PROTOCOL_V2 §4.2/§8.2).
    ``groups=None`` is byte-identical to v1.
    """
    if B < 2000:
        raise ValueError("B must be >= 2000 (pre-registered)")
    y, sa, ids = _as_arrays(y_true, score_a, sample_ids)
    _, sb, _ = _as_arrays(y_true, score_b, sample_ids)
    gstat = _prepare_groups(y, groups)
    n = y.size

    point_a = _metric_values(y, sa, ids)
    point_b = _metric_values(y, sb, ids)

    rng = np.random.default_rng(seed)
    deltas = np.full((B, len(METRICS)), np.nan)
    n_skipped = 0
    for b in range(B):
        idx = _draw_indices(rng, n, gstat)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            n_skipped += 1
            continue
        ma = _metric_values(yb, sa[idx], ids[idx])
        mb = _metric_values(yb, sb[idx], ids[idx])
        deltas[b] = [ma[m] - mb[m] for m in METRICS]

    if n_skipped / B > 0.01:
        warnings.warn(f"{n_skipped}/{B} bootstrap resamples skipped (single-class)")

    res = {
        "delta": {}, "ci_low": {}, "ci_high": {}, "se": {}, "mde80": {}, "p_two_sided": {},
        "B": B, "n_skipped": n_skipped, "seed": seed, "n": n,
        "n_pos": int(y.sum()), "metrics_version": METRICS_VERSION,
    }
    if gstat is not None:
        res["n_groups"] = gstat["n_groups"]
        res["n_pos_groups"] = gstat["n_pos_groups"]
    for j, m in enumerate(METRICS):
        d = deltas[:, j]
        d = d[np.isfinite(d)]
        res["delta"][m] = point_a[m] - point_b[m]
        if d.size == 0:
            res["ci_low"][m] = res["ci_high"][m] = res["se"][m] = float("nan")
            res["mde80"][m] = res["p_two_sided"][m] = float("nan")
            continue
        lo, hi = np.quantile(d, [0.025, 0.975])
        se = float(np.std(d, ddof=1))
        res["ci_low"][m] = float(lo)
        res["ci_high"][m] = float(hi)
        res["se"][m] = se
        res["mde80"][m] = 2.8 * se
        p = 2.0 * min(float(np.mean(d <= 0)), float(np.mean(d >= 0)))
        res["p_two_sided"][m] = min(1.0, p)
    return res


def single_ci(y_true, y_score, sample_ids=None, B: int = 2000, seed: int = BOOTSTRAP_SEED,
              groups=None) -> dict:
    """Non-paired percentile CI for one model's metrics (reporting aid).

    ``groups`` given -> user-cluster bootstrap (PROTOCOL_V2 §4.2/§8.2);
    ``groups=None`` is byte-identical to v1.
    """
    if B < 2000:
        raise ValueError("B must be >= 2000 (pre-registered)")
    y, s, ids = _as_arrays(y_true, y_score, sample_ids)
    gstat = _prepare_groups(y, groups)
    n = y.size
    point = _metric_values(y, s, ids)
    rng = np.random.default_rng(seed)
    vals = np.full((B, len(METRICS)), np.nan)
    n_skipped = 0
    for b in range(B):
        idx = _draw_indices(rng, n, gstat)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            n_skipped += 1
            continue
        vals[b] = [_metric_values(yb, s[idx], ids[idx])[m] for m in METRICS]
    res = {"point": point, "ci_low": {}, "ci_high": {}, "B": B, "n_skipped": n_skipped,
           "seed": seed, "metrics_version": METRICS_VERSION}
    if gstat is not None:
        res["n_groups"] = gstat["n_groups"]
        res["n_pos_groups"] = gstat["n_pos_groups"]
    for j, m in enumerate(METRICS):
        v = vals[:, j]
        v = v[np.isfinite(v)]
        if v.size:
            lo, hi = np.quantile(v, [0.025, 0.975])
            res["ci_low"][m], res["ci_high"][m] = float(lo), float(hi)
        else:
            res["ci_low"][m] = res["ci_high"][m] = float("nan")
    return res

# ==========================================================================
# Generic task evaluator (Phase 2 extension, metrics_version = "v2")
# --------------------------------------------------------------------------
# The v1 functions above are frozen and byte-identical (binary, fixed METRICS
# tuple). Phase 2 adds multi-class / accuracy / F1 support and a configurable
# primary metric without touching v1:
#   * evaluate_generic / single_ci_generic / paired_delta_generic
#   * same bootstrap conventions: resample rows (or unique groups when
#     ``groups`` is passed), shared resamples for paired deltas, percentile
#     95% CI, seed 20261220, B >= 2000, MDE80 = 2.8 * SE_delta, p_two_sided.
#   * outputs carry ``metrics_version: "v2"`` -- NOT comparable across
#     versions with v1-tagged numbers (v1 numbers stay v1; use the v1 API for
#     binary runs that must match docs/metrics.md v1 exactly).
#
# Supported primary metrics (``metric=``):
#   binary (2 declared classes): roc_auc, average_precision, accuracy, f1
#   multiclass (C classes):      accuracy, f1 / macro_f1 (macro-F1)
# Scores: 1-D probability of class index 1 for binary, or a 2-D (n, C)
# probability matrix whose columns follow ``classes`` (sorted). 1-D binary
# scores use the 0.5 threshold for accuracy/F1; 2-D matrices use argmax.
# Degenerate (single-class) binary bootstrap draws are skipped and counted,
# exactly like v1; multiclass draws are always scored over the fixed class
# set (zero_division=0; missing class contributes 0 to macro-F1).
# ==========================================================================

METRICS_VERSION_GENERIC = "v2"
GENERIC_METRICS = ("roc_auc", "average_precision", "accuracy", "f1")
_METRIC_ALIASES = {"macro_f1": "macro_f1", "f1_macro": "macro_f1"}


def _normalize_metric(metric: str) -> str:
    m = str(metric).strip().lower()
    if m in _METRIC_ALIASES:
        return _METRIC_ALIASES[m]
    if m not in GENERIC_METRICS:
        raise ValueError(
            f"unknown metric {metric!r}; supported: {(*GENERIC_METRICS, 'macro_f1')}")
    return m


def _as_generic_classes(y: np.ndarray, classes) -> np.ndarray:
    if classes is None:
        top = int(y.max()) if y.size else 0
        classes_arr = np.arange(max(top + 1, 2))
    else:
        classes_arr = np.asarray(classes)
        if classes_arr.ndim != 1 or classes_arr.size < 2:
            raise ValueError("classes must be a 1-D array with >= 2 values")
        if np.unique(classes_arr).size != classes_arr.size:
            raise ValueError("classes must be unique")
        classes_arr = np.sort(classes_arr)
    return classes_arr


def _as_generic_inputs(y_true, y_score, sample_ids, classes):
    y_raw = np.asarray(y_true)
    if y_raw.ndim != 1:
        raise ValueError("y_true must be 1-D")
    if y_raw.size == 0:
        raise ValueError("y_true must be non-empty")
    if y_raw.dtype.kind not in "biuf":
        raise ValueError("y_true must be integer-encoded class labels")
    y_raw = y_raw.astype(np.int64)
    cls = _as_generic_classes(y_raw, classes)
    pos = np.searchsorted(cls, y_raw)
    if np.any(pos >= cls.size) or np.any(cls[np.minimum(pos, cls.size - 1)] != y_raw):
        raise ValueError("y_true contains labels not present in classes")
    y = pos.astype(np.int64)
    C = cls.size

    s = np.asarray(y_score, dtype=np.float64)
    if s.ndim == 1:
        if s.shape[0] != y.shape[0]:
            raise ValueError("y_true and y_score must have equal length")
        if C != 2:
            raise ValueError("1-D scores are only valid for binary (2-class) tasks; "
                             "pass an (n, C) probability matrix for multiclass")
        if not np.isfinite(s).all():
            raise ValueError("y_score must be finite")
        s2 = np.column_stack([1.0 - s, s])
        binary_1d = True
    elif s.ndim == 2:
        if s.shape != (y.shape[0], C):
            raise ValueError(f"y_score must have shape (n, {C}), got {s.shape}")
        if not np.isfinite(s).all():
            raise ValueError("y_score must be finite")
        s2 = s
        binary_1d = False
    else:
        raise ValueError("y_score must be 1-D or 2-D")

    n = y.size
    ids = np.arange(n) if sample_ids is None else np.asarray(sample_ids)
    if ids.shape != (n,):
        raise ValueError("sample_ids must align with y_true")
    return y, s2, ids, cls, binary_1d


def _generic_predict(y: np.ndarray, s2: np.ndarray, binary_1d: bool) -> np.ndarray:
    if binary_1d:
        return (s2[:, 1] >= 0.5).astype(np.int64)
    return np.argmax(s2, axis=1).astype(np.int64)


def _generic_metric_values(y: np.ndarray, s2: np.ndarray, cls: np.ndarray,
                           binary_1d: bool) -> dict[str, float]:
    C = cls.size
    out: dict[str, float] = {}
    if C == 2:
        n_pos = int(y.sum())
        if n_pos == 0 or n_pos == y.size:
            out["roc_auc"] = float("nan")
            out["average_precision"] = float("nan")
        else:
            out["roc_auc"] = float(roc_auc_score(y, s2[:, 1]))
            out["average_precision"] = float(average_precision_score(y, s2[:, 1]))
    pred = _generic_predict(y, s2, binary_1d)
    out["accuracy"] = float(np.mean(pred == y))
    if C == 2:
        out["f1"] = float(f1_score(y, pred, labels=[0, 1], average="binary",
                                   zero_division=0))
    else:
        out["f1"] = float(f1_score(y, pred, labels=np.arange(C),
                                   average="macro", zero_division=0))
    return out


def _generic_point(y, s2, cls, binary_1d, metric):
    vals = _generic_metric_values(y, s2, cls, binary_1d)
    key = "f1" if metric in ("f1", "macro_f1") else metric
    return vals, vals[key]


def evaluate_generic(
    y_true, y_score, metric: str = "roc_auc", sample_ids=None,
    groups=None, classes=None,
) -> dict:
    """Point metrics for binary or multiclass tasks (metrics_version v2).

    Returns the primary metric under ``value`` plus every applicable metric
    under ``metrics``. Binary tasks report roc_auc / average_precision /
    accuracy / f1 (positive class); multiclass tasks report accuracy and
    macro-F1, plus per-class F1 and support.
    """
    m = _normalize_metric(metric)
    y, s2, ids, cls, binary_1d = _as_generic_inputs(y_true, y_score, sample_ids, classes)
    C = cls.size
    if m in ("roc_auc", "average_precision") and C != 2:
        raise ValueError(f"metric {m!r} is binary-only; use accuracy or macro_f1 "
                         "for multiclass tasks")
    vals, value = _generic_point(y, s2, cls, binary_1d, m)
    gstat = _prepare_groups(y, groups)
    pred = _generic_predict(y, s2, binary_1d)
    per_class_f1 = f1_score(y, pred, labels=np.arange(C), average=None, zero_division=0)
    out = {
        "metrics_version": METRICS_VERSION_GENERIC,
        "metric": m,
        "value": value,
        "metrics": vals,
        "n": int(y.size),
        "n_classes": int(C),
        "classes": cls.tolist(),
        "per_class_f1": {str(cls[i]): float(per_class_f1[i]) for i in range(C)},
        "support": {str(cls[i]): int((y == i).sum()) for i in range(C)},
    }
    if C == 2:
        out["n_pos"] = int(y.sum())
        out["n_neg"] = int(y.size - y.sum())
        out["pos_rate"] = float(y.sum() / y.size)
    if gstat is not None:
        out["n_groups"] = gstat["n_groups"]
        if C == 2:
            out["n_pos_groups"] = gstat["n_pos_groups"]
    return out


def _generic_bootstrap_values(y, s2, cls, binary_1d, metric, gstat, B, seed):
    C = cls.size
    key = "f1" if metric in ("f1", "macro_f1") else metric
    n = y.size
    rng = np.random.default_rng(seed)
    vals = np.full(B, np.nan)
    n_skipped = 0
    for b in range(B):
        idx = _draw_indices(rng, n, gstat)
        yb = y[idx]
        if C == 2 and (yb.sum() == 0 or yb.sum() == len(yb)):
            n_skipped += 1
            continue
        vals[b] = _generic_metric_values(yb, s2[idx], cls, binary_1d)[key]
    return vals, n_skipped


def single_ci_generic(
    y_true, y_score, metric: str = "roc_auc", sample_ids=None, groups=None,
    B: int = 2000, seed: int = BOOTSTRAP_SEED, classes=None,
) -> dict:
    """Non-paired percentile CI for one model's primary metric (v2)."""
    if B < 2000:
        raise ValueError("B must be >= 2000 (pre-registered)")
    m = _normalize_metric(metric)
    y, s2, ids, cls, binary_1d = _as_generic_inputs(y_true, y_score, sample_ids, classes)
    C = cls.size
    if m in ("roc_auc", "average_precision") and C != 2:
        raise ValueError(f"metric {m!r} is binary-only")
    point = evaluate_generic(y_true, y_score, metric=m, sample_ids=ids,
                             groups=groups, classes=cls)
    gstat = _prepare_groups(y, groups)
    vals, n_skipped = _generic_bootstrap_values(y, s2, cls, binary_1d, m, gstat, B, seed)
    v = vals[np.isfinite(vals)]
    if v.size:
        lo, hi = np.quantile(v, [0.025, 0.975])
    else:
        lo = hi = float("nan")
    out = {
        "metrics_version": METRICS_VERSION_GENERIC,
        "metric": m,
        "value": point["value"],
        "ci_low": float(lo),
        "ci_high": float(hi),
        "B": int(B),
        "n_skipped": int(n_skipped),
        "seed": int(seed),
        "n": int(y.size),
        "point": point,
    }
    if gstat is not None:
        out["n_groups"] = gstat["n_groups"]
        if C == 2:
            out["n_pos_groups"] = gstat["n_pos_groups"]
    return out


def paired_delta_generic(
    y_true, score_a, score_b, metric: str = "roc_auc", sample_ids=None,
    groups=None, B: int = 2000, seed: int = BOOTSTRAP_SEED, classes=None,
) -> dict:
    """Paired bootstrap for Δ = M(a) − M(b) on one configurable metric (v2)."""
    if B < 2000:
        raise ValueError("B must be >= 2000 (pre-registered)")
    m = _normalize_metric(metric)
    y, sa, ids, cls, binary_1d = _as_generic_inputs(y_true, score_a, sample_ids, classes)
    _, sb, _, _, _ = _as_generic_inputs(y_true, score_b, sample_ids, classes)
    C = cls.size
    if m in ("roc_auc", "average_precision") and C != 2:
        raise ValueError(f"metric {m!r} is binary-only")
    gstat = _prepare_groups(y, groups)

    _, point_a = _generic_point(y, sa, cls, binary_1d, m)
    _, point_b = _generic_point(y, sb, cls, binary_1d, m)
    key = "f1" if m in ("f1", "macro_f1") else m

    rng = np.random.default_rng(seed)
    deltas = np.full(B, np.nan)
    n_skipped = 0
    for b in range(B):
        idx = _draw_indices(rng, y.size, gstat)
        yb = y[idx]
        if C == 2 and (yb.sum() == 0 or yb.sum() == len(yb)):
            n_skipped += 1
            continue
        va = _generic_metric_values(yb, sa[idx], cls, binary_1d)[key]
        vb = _generic_metric_values(yb, sb[idx], cls, binary_1d)[key]
        deltas[b] = va - vb
    if n_skipped / B > 0.01:
        warnings.warn(f"{n_skipped}/{B} bootstrap resamples skipped (single-class)")

    d = deltas[np.isfinite(deltas)]
    out = {
        "metrics_version": METRICS_VERSION_GENERIC,
        "metric": m,
        "delta": float(point_a - point_b),
        "value_a": float(point_a),
        "value_b": float(point_b),
        "B": int(B),
        "n_skipped": int(n_skipped),
        "seed": int(seed),
        "n": int(y.size),
        "n_classes": int(C),
    }
    if gstat is not None:
        out["n_groups"] = gstat["n_groups"]
        if C == 2:
            out["n_pos_groups"] = gstat["n_pos_groups"]
    if d.size == 0:
        out.update(ci_low=float("nan"), ci_high=float("nan"), se=float("nan"),
                   mde80=float("nan"), p_two_sided=float("nan"))
        return out
    lo, hi = np.quantile(d, [0.025, 0.975])
    se = float(np.std(d, ddof=1))
    p = 2.0 * min(float(np.mean(d <= 0)), float(np.mean(d >= 0)))
    out.update(
        ci_low=float(lo), ci_high=float(hi), se=se, mde80=2.8 * se,
        p_two_sided=min(1.0, p),
    )
    return out


# Public alias for callers that validate a metric name before running folds.
normalize_metric = _normalize_metric


# ==========================================================================
# Multi-label evaluator (Phase 2 / Curlie annex A, metrics_version = "v2")
# --------------------------------------------------------------------------
# 14 independent OvR binary labels; scores are an (n, C) probability matrix.
# Primary metric: macro-F1 at per-class thresholds (selected on validation by
# maximising per-class F1 over grid {0.05..0.95}, ties -> smallest threshold;
# threshold vector hash is reported). Auxiliary metrics: micro_f1, mAP
# (sklearn step-wise AP averaged over classes), macro_auc (OvR ROC-AUC mean),
# exact_match, hamming_accuracy, per-class precision/recall/F1/AP/AUC/support.
#
# Bootstrap: resample rows (domain; entity-disjoint in Curlie) or unique
# groups when groups= is given, shared resamples across models and metrics,
# percentile 95% CI, seed 20261220, B >= 2000, SE_delta / MDE80 = 2.8*SE_delta,
# p_two_sided. Resampling is done through integer row multiplicities W so all
# threshold metrics are exact linear statistics of W (fast), while mAP /
# macro-AUC use a weighted sorted-score algorithm that is exactly equivalent
# to recomputing sklearn AP / ROC-AUC on the resampled rows (including ties).
# ==========================================================================

MULTILABEL_METRICS = (
    "macro_f1", "micro_f1", "mAP", "macro_auc", "exact_match", "hamming_accuracy",
)
THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)


def threshold_vector_hash(thresholds) -> str:
    """Stable sha256 of a threshold vector (2-decimal canonical form)."""
    t = np.asarray(thresholds, dtype=np.float64)
    if t.ndim != 1:
        raise ValueError("thresholds must be 1-D")
    payload = ",".join(f"{float(x):.2f}" for x in t)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _validate_ml_arrays(y_true, prob):
    y = np.asarray(y_true)
    if y.ndim != 2:
        raise ValueError("y_true must be a 2-D (n, C) binary matrix")
    if y.dtype.kind not in "biuf":
        raise ValueError("y_true must be numeric binary 0/1")
    if y.size == 0:
        raise ValueError("y_true must be non-empty")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("y_true must contain only 0/1")
    p = np.asarray(prob, dtype=np.float64)
    if p.shape != y.shape:
        raise ValueError(f"prob must have shape {y.shape}, got {p.shape}")
    if not np.isfinite(p).all():
        raise ValueError("prob must be finite")
    return y.astype(np.int8), p


def _validate_ml_thresholds(thresholds, n_labels):
    t = np.asarray(thresholds, dtype=np.float64)
    if t.shape != (n_labels,):
        raise ValueError(f"thresholds must have shape ({n_labels},), got {t.shape}")
    if not np.isfinite(t).all() or ((t < 0) | (t > 1)).any():
        raise ValueError("thresholds must be finite and within [0, 1]")
    return t


def select_thresholds_multilabel(y_true, prob, grid=None) -> np.ndarray:
    """Per-class F1-maximising thresholds on the given (validation) data.

    Grid defaults to {0.05, 0.10, ..., 0.95}; ties -> smallest threshold.
    """
    y, p = _validate_ml_arrays(y_true, prob)
    grid_arr = np.asarray(THRESHOLD_GRID if grid is None else grid, dtype=np.float64)
    if grid_arr.ndim != 1 or grid_arr.size == 0:
        raise ValueError("grid must be a non-empty 1-D array")
    if not np.isfinite(grid_arr).all() or ((grid_arr < 0) | (grid_arr > 1)).any():
        raise ValueError("grid values must be within [0, 1]")
    grid_arr = np.sort(grid_arr)
    n, C = y.shape
    yb = y.astype(bool)
    pos_counts = yb.sum(axis=0).astype(np.float64)
    out = np.empty(C, dtype=np.float64)
    for j in range(C):
        yj = yb[:, j]
        pj = p[:, j]
        best_f1, best_t = -1.0, float(grid_arr[0])
        for t in grid_arr:
            pred = pj >= t
            tp = np.count_nonzero(pred & yj)
            denom = float(pred.sum()) + pos_counts[j]
            f1 = (2.0 * tp / denom) if denom > 0 else 0.0
            if f1 > best_f1 + 1e-12:
                best_f1, best_t = f1, float(t)
        out[j] = best_t
    return out


def _prepare_groups_ml(y, groups):
    if groups is None:
        return None
    g = np.asarray(groups)
    if g.shape != (y.shape[0],):
        raise ValueError("groups must align with y_true rows")
    uniq, inv = np.unique(g, return_inverse=True)
    return {"n_groups": int(uniq.size), "group_id": inv.astype(np.int64)}


def _draw_ml_weights(rng, n, gstat, batch):
    """Bootstrap row-multiplicity matrix W (batch, n). Row- or group-resampling."""
    if gstat is None:
        W = np.empty((batch, n), dtype=np.float64)
        for b in range(batch):
            idx = rng.integers(0, n, size=n)
            W[b] = np.bincount(idx, minlength=n)
        return W
    G = gstat["n_groups"]
    gid = gstat["group_id"]
    Wg = np.empty((batch, G), dtype=np.float64)
    for b in range(batch):
        idx = rng.integers(0, G, size=G)
        Wg[b] = np.bincount(idx, minlength=G)
    return Wg[:, gid]


def _nanmean_rows(M):
    finite = np.isfinite(M)
    cnt = finite.sum(axis=1)
    sums = np.where(finite, M, 0.0).sum(axis=1)
    out = np.full(M.shape[0], np.nan)
    mask = cnt > 0
    out[mask] = sums[mask] / cnt[mask]
    return out


class _MultiLabelContext:
    """Precomputed sufficient statistics for exact weighted batch evaluation."""

    def __init__(self, y, prob, thresholds, y_single=None, include_rank=True):
        self.n, self.C = y.shape
        self.yb = y.astype(bool)
        self.prob = prob
        self.thresholds = thresholds
        self.pred = prob >= thresholds[None, :]
        self.tp_mat = (self.pred & self.yb).astype(np.float64)
        self.fp_mat = (self.pred & ~self.yb).astype(np.float64)
        self.fn_mat = (~self.pred & self.yb).astype(np.float64)
        self.match_row = np.all(self.pred == self.yb, axis=1).astype(np.float64)
        self.correct_row = (self.pred == self.yb).sum(axis=1).astype(np.float64)
        self.y_single = None
        if y_single is not None:
            ys = np.asarray(y_single)
            if ys.shape != (self.n,):
                raise ValueError("y_single must align with y_true rows")
            single_mask = self.yb.sum(axis=1) == 1
            argmax = np.argmax(prob, axis=1)
            self.y_single = {
                "mask": single_mask.astype(np.float64),
                "argmax_correct": (single_mask & (argmax == ys)).astype(np.float64),
                "match": (single_mask & (self.match_row > 0.5)).astype(np.float64),
            }
        self.include_rank = bool(include_rank)
        self.rank_orders, self.rank_starts, self.rank_y = [], [], []
        if include_rank:
            for j in range(self.C):
                order = np.argsort(-prob[:, j], kind="mergesort")
                s = prob[order, j]
                starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1].astype(np.int64)
                self.rank_orders.append(order)
                self.rank_starts.append(starts)
                self.rank_y.append(self.yb[order, j].astype(np.float64))

    def _rank_metrics_batch(self, W):
        B = W.shape[0]
        C = self.C
        auc = np.full((B, C), np.nan)
        ap = np.full((B, C), np.nan)
        for j in range(C):
            order = self.rank_orders[j]
            Ws = W[:, order]
            yv = self.rank_y[j]
            wp = Ws * yv
            wn = Ws - wp
            starts = self.rank_starts[j]
            Pg = np.add.reduceat(wp, starts, axis=1)
            Ng = np.add.reduceat(wn, starts, axis=1)
            totalP = Pg.sum(axis=1)
            totalN = Ng.sum(axis=1)
            cumN = np.cumsum(Ng, axis=1)
            cumP = np.cumsum(Pg, axis=1)
            neg_below = totalN[:, None] - cumN
            auc_num = (Pg * (neg_below + 0.5 * Ng)).sum(axis=1)
            denom = totalP * totalN
            with np.errstate(invalid="ignore", divide="ignore"):
                auc[:, j] = np.where(denom > 0, auc_num / denom, np.nan)
                cumAll = cumP + cumN
                ratio = np.zeros_like(cumP)
                nz = cumAll > 0
                ratio[nz] = cumP[nz] / cumAll[nz]
                ap_num = (Pg * ratio).sum(axis=1)
                ap[:, j] = np.where(totalP > 0, ap_num / totalP, np.nan)
        return auc, ap

    def weight_metrics(self, W, include_rank=None):
        """Metrics for a batch of weight vectors W (b, n). Returns dict of arrays."""
        W = np.asarray(W, dtype=np.float64)
        if W.ndim == 1:
            W = W[None, :]
        b = W.shape[0]
        tp = W @ self.tp_mat
        fp = W @ self.fp_mat
        fn = W @ self.fn_mat
        denom_c = 2.0 * tp + fp + fn
        f1_c = np.divide(2.0 * tp, denom_c, out=np.zeros_like(tp), where=denom_c > 0)
        prec_c = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        rec_c = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
        TP, FP, FN = tp.sum(axis=1), fp.sum(axis=1), fn.sum(axis=1)
        micro_den = 2.0 * TP + FP + FN
        micro_f1 = np.divide(2.0 * TP, micro_den, out=np.zeros(b), where=micro_den > 0)
        n_draw = W.sum(axis=1)
        exact = np.divide(W @ self.match_row, n_draw, out=np.zeros(b), where=n_draw > 0)
        hamming = np.divide(W @ self.correct_row, n_draw * self.C,
                            out=np.zeros(b), where=n_draw > 0)
        out = {
            "macro_f1": f1_c.mean(axis=1),
            "micro_f1": micro_f1,
            "exact_match": exact,
            "hamming_accuracy": hamming,
            "_per_class_f1": f1_c,
            "_per_class_precision": prec_c,
            "_per_class_recall": rec_c,
        }
        if self.y_single is not None:
            sm = W @ self.y_single["mask"]
            out["single_label_argmax_accuracy"] = np.divide(
                W @ self.y_single["argmax_correct"], sm,
                out=np.full(b, np.nan), where=sm > 0)
            out["single_label_exact_match"] = np.divide(
                W @ self.y_single["match"], sm,
                out=np.full(b, np.nan), where=sm > 0)
        need_rank = self.include_rank if include_rank is None else include_rank
        if need_rank and self.include_rank:
            auc_m, ap_m = self._rank_metrics_batch(W)
            out["macro_auc"] = _nanmean_rows(auc_m)
            out["mAP"] = _nanmean_rows(ap_m)
            out["_per_class_auc"] = auc_m
            out["_per_class_ap"] = ap_m
        return out


def _ml_labels(labels, n_labels):
    if labels is None:
        return [str(i) for i in range(n_labels)]
    labels = [str(x) for x in labels]
    if len(labels) != n_labels:
        raise ValueError(f"labels must have length {n_labels}")
    return labels


def evaluate_multilabel(
    y_true, prob, thresholds=None, sample_ids=None, groups=None,
    y_single=None, labels=None,
) -> dict:
    """Point metrics for multi-label predictions (metrics_version v2)."""
    y, p = _validate_ml_arrays(y_true, prob)
    n, C = y.shape
    t = (select_thresholds_multilabel(y, p) if thresholds is None
         else _validate_ml_thresholds(thresholds, C))
    if sample_ids is not None and np.asarray(sample_ids).shape != (n,):
        raise ValueError("sample_ids must align with y_true")
    gstat = _prepare_groups_ml(y, groups)
    ctx = _MultiLabelContext(y, p, t, y_single=y_single, include_rank=True)
    vals = ctx.weight_metrics(np.ones((1, n)))
    label_names = _ml_labels(labels, C)
    out = {
        "metrics_version": METRICS_VERSION_GENERIC,
        "task": "multilabel",
        "n": int(n),
        "n_labels": int(C),
        "label_names": label_names,
        "thresholds": [float(x) for x in t],
        "thresholds_hash": threshold_vector_hash(t),
        "metrics": {m: float(vals[m][0]) for m in MULTILABEL_METRICS},
        "per_class_f1": {label_names[j]: float(vals["_per_class_f1"][0, j]) for j in range(C)},
        "per_class_precision": {label_names[j]: float(vals["_per_class_precision"][0, j])
                                for j in range(C)},
        "per_class_recall": {label_names[j]: float(vals["_per_class_recall"][0, j])
                             for j in range(C)},
        "per_class_support": {label_names[j]: int(y[:, j].sum()) for j in range(C)},
        "per_class_ap": {label_names[j]: float(vals["_per_class_ap"][0, j]) for j in range(C)},
        "per_class_auc": {label_names[j]: float(vals["_per_class_auc"][0, j]) for j in range(C)},
        "n_pos_total": int(y.sum()),
        "n_multi_label_rows": int((y.sum(axis=1) > 1).sum()),
    }
    if y_single is not None:
        out["single_label_argmax_accuracy"] = float(
            vals["single_label_argmax_accuracy"][0])
        out["single_label_exact_match"] = float(vals["single_label_exact_match"][0])
    if gstat is not None:
        out["n_groups"] = gstat["n_groups"]
    return out


def _ml_metric_selection(metrics, primary="macro_f1"):
    if metrics is None:
        sel = list(MULTILABEL_METRICS)
    else:
        sel = [str(m) for m in metrics]
    bad = [m for m in sel if m not in MULTILABEL_METRICS]
    if bad:
        raise ValueError(f"unknown multilabel metrics {bad}; supported {MULTILABEL_METRICS}")
    if primary not in MULTILABEL_METRICS:
        raise ValueError(f"unknown primary metric {primary!r}")
    if primary not in sel:
        sel = [primary, *sel]
    return sel, primary


def single_ci_multilabel(
    y_true, prob, thresholds=None, sample_ids=None, groups=None,
    y_single=None, labels=None, metrics=None, B: int = 2000,
    seed: int = BOOTSTRAP_SEED, batch_size: int = 64,
) -> dict:
    """Bootstrapped percentile CIs for all multi-label metrics of one model."""
    if B < 2000:
        raise ValueError("B must be >= 2000 (pre-registered)")
    y, p = _validate_ml_arrays(y_true, prob)
    n, C = y.shape
    t = (select_thresholds_multilabel(y, p) if thresholds is None
         else _validate_ml_thresholds(thresholds, C))
    if sample_ids is not None and np.asarray(sample_ids).shape != (n,):
        raise ValueError("sample_ids must align with y_true")
    sel, _ = _ml_metric_selection(metrics)
    need_rank = any(m in ("mAP", "macro_auc") for m in sel)
    gstat = _prepare_groups_ml(y, groups)
    ctx = _MultiLabelContext(y, p, t, y_single=y_single, include_rank=need_rank)
    point = evaluate_multilabel(y, p, thresholds=t, sample_ids=sample_ids,
                                groups=groups, y_single=y_single, labels=labels)
    label_names = point["label_names"]
    vals = {m: np.empty(B, dtype=np.float64) for m in sel}
    f1_c = np.empty((B, C), dtype=np.float64)
    rng = np.random.default_rng(seed)
    pos = 0
    while pos < B:
        b = min(batch_size, B - pos)
        W = _draw_ml_weights(rng, n, gstat, b)
        out = ctx.weight_metrics(W, include_rank=need_rank)
        for m in sel:
            vals[m][pos:pos + b] = out[m]
        f1_c[pos:pos + b] = out["_per_class_f1"]
        pos += b
    ci_low, ci_high, n_valid = {}, {}, {}
    for m in sel:
        v = vals[m][np.isfinite(vals[m])]
        n_valid[m] = int(v.size)
        if v.size:
            lo, hi = np.quantile(v, [0.025, 0.975])
            ci_low[m], ci_high[m] = float(lo), float(hi)
        else:
            ci_low[m] = ci_high[m] = float("nan")
    pc_lo = np.nanquantile(f1_c, 0.025, axis=0)
    pc_hi = np.nanquantile(f1_c, 0.975, axis=0)
    out = {
        "metrics_version": METRICS_VERSION_GENERIC,
        "task": "multilabel",
        "point": point,
        "metrics": sel,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_valid": n_valid,
        "per_class_f1_ci_low": {label_names[j]: float(pc_lo[j]) for j in range(C)},
        "per_class_f1_ci_high": {label_names[j]: float(pc_hi[j]) for j in range(C)},
        "thresholds": [float(x) for x in t],
        "thresholds_hash": threshold_vector_hash(t),
        "B": int(B), "n_skipped": 0, "seed": int(seed), "n": int(n),
        "n_labels": int(C),
    }
    if gstat is not None:
        out["n_groups"] = gstat["n_groups"]
    return out


def paired_delta_multilabel(
    y_true, prob_a, prob_b, thresholds_a=None, thresholds_b=None,
    metric: str = "macro_f1", metrics=None, sample_ids=None, groups=None,
    y_single=None, labels=None, B: int = 2000, seed: int = BOOTSTRAP_SEED,
    batch_size: int = 64,
) -> dict:
    """Paired bootstrap for Δ = M(a) − M(b) across multi-label metrics.

    Each model keeps its own (frozen/selected) threshold vector; shared
    bootstrap resamples are used for every metric and both models.
    """
    if B < 2000:
        raise ValueError("B must be >= 2000 (pre-registered)")
    ya, pa = _validate_ml_arrays(y_true, prob_a)
    _, pb = _validate_ml_arrays(y_true, prob_b)
    n, C = ya.shape
    ta = (select_thresholds_multilabel(ya, pa) if thresholds_a is None
          else _validate_ml_thresholds(thresholds_a, C))
    tb = (select_thresholds_multilabel(ya, pb) if thresholds_b is None
          else _validate_ml_thresholds(thresholds_b, C))
    if sample_ids is not None and np.asarray(sample_ids).shape != (n,):
        raise ValueError("sample_ids must align with y_true")
    sel, primary = _ml_metric_selection(metrics, primary=metric)
    need_rank = any(m in ("mAP", "macro_auc") for m in sel)
    gstat = _prepare_groups_ml(ya, groups)
    ctx_a = _MultiLabelContext(ya, pa, ta, y_single=y_single, include_rank=need_rank)
    ctx_b = _MultiLabelContext(ya, pb, tb, y_single=y_single, include_rank=need_rank)
    point_a = evaluate_multilabel(ya, pa, thresholds=ta, sample_ids=sample_ids,
                                  groups=groups, y_single=y_single, labels=labels)
    point_b = evaluate_multilabel(ya, pb, thresholds=tb, sample_ids=sample_ids,
                                  groups=groups, y_single=y_single, labels=labels)
    labels = point_a["label_names"]

    deltas = {m: np.empty(B, dtype=np.float64) for m in MULTILABEL_METRICS}
    f1_delta = np.empty((B, C), dtype=np.float64)
    rng = np.random.default_rng(seed)
    pos = 0
    ones = np.ones((1, n), dtype=np.float64)
    while pos < B:
        b = min(batch_size, B - pos)
        W = _draw_ml_weights(rng, n, gstat, b)
        oa = ctx_a.weight_metrics(W, include_rank=need_rank)
        ob = ctx_b.weight_metrics(W, include_rank=need_rank)
        for m in MULTILABEL_METRICS:
            if m in oa and m in ob:
                deltas[m][pos:pos + b] = oa[m] - ob[m]
        f1_delta[pos:pos + b] = oa["_per_class_f1"] - ob["_per_class_f1"]
        pos += b
    delta, ci_low, ci_high, se, mde80, p_two = {}, {}, {}, {}, {}, {}
    n_valid = {}
    for m in sel:
        d = deltas[m][np.isfinite(deltas[m])]
        n_valid[m] = int(d.size)
        val_a = point_a["metrics"][m]
        val_b = point_b["metrics"][m]
        delta[m] = float(val_a - val_b)
        if d.size == 0:
            ci_low[m] = ci_high[m] = se[m] = mde80[m] = p_two[m] = float("nan")
            continue
        lo, hi = np.quantile(d, [0.025, 0.975])
        sd = float(np.std(d, ddof=1))
        p = 2.0 * min(float(np.mean(d <= 0)), float(np.mean(d >= 0)))
        ci_low[m], ci_high[m] = float(lo), float(hi)
        se[m] = sd
        mde80[m] = 2.8 * sd
        p_two[m] = min(1.0, p)
    pc_delta = np.nanmean(f1_delta, axis=0)
    pc_lo = np.nanquantile(f1_delta, 0.025, axis=0)
    pc_hi = np.nanquantile(f1_delta, 0.975, axis=0)
    out = {
        "metrics_version": METRICS_VERSION_GENERIC,
        "task": "multilabel",
        "primary_metric": primary,
        "metrics": sel,
        "value_a": {m: float(point_a["metrics"][m]) for m in sel},
        "value_b": {m: float(point_b["metrics"][m]) for m in sel},
        "delta": delta,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "se": se,
        "mde80": mde80,
        "p_two_sided": p_two,
        "n_valid": n_valid,
        "per_class_f1_delta": {labels[j]: float(pc_delta[j]) for j in range(C)},
        "per_class_f1_ci_low": {labels[j]: float(pc_lo[j]) for j in range(C)},
        "per_class_f1_ci_high": {labels[j]: float(pc_hi[j]) for j in range(C)},
        "thresholds_a": [float(x) for x in ta],
        "thresholds_b": [float(x) for x in tb],
        "thresholds_a_hash": threshold_vector_hash(ta),
        "thresholds_b_hash": threshold_vector_hash(tb),
        "B": int(B), "n_skipped": 0, "seed": int(seed), "n": int(n),
        "n_labels": int(C),
    }
    if y_single is not None:
        out["single_label_argmax_accuracy_a"] = point_a["single_label_argmax_accuracy"]
        out["single_label_argmax_accuracy_b"] = point_b["single_label_argmax_accuracy"]
        out["single_label_exact_match_a"] = point_a["single_label_exact_match"]
        out["single_label_exact_match_b"] = point_b["single_label_exact_match"]
    if gstat is not None:
        out["n_groups"] = gstat["n_groups"]
    return out

"""Residuals, gains, placebo and same-cardinality controls (W3) — method.md §5.4.

Everything here is a *cheap pre-screen on the select side* (train OOF
residuals).  It ranks and filters candidates; it never promotes one.  The
promotion machine is the paired OOF retrain of docs/metrics.md §6.2, which
lives in :mod:`agentxgb.evaluation` and :mod:`agentxgb.loop`.

Formulas (binary logloss, ``p_i = σ(F(x_i))``)::

    g_i = p_i − y_i                      h_i = p_i (1 − p_i)
    G_k = Σ_{i∈S_k} g_i                  H_k = Σ_{i∈S_k} h_i
    w_k* = −G_k / (H_k + λ)              Gain_k = ½ G_k² / (H_k + λ) − γ
    Gain(split P → c₁..c_m) = Σ_c ½ G_c²/(H_c+λ) − ½ G_P²/(H_P+λ) − γ (m − 1)

The split gain is only meaningful on residuals of a model **without the parent
tag's feature group** (method §5.4) — the caller is responsible for that
retrain; :func:`split_gain` does not hide it.

Hit sets may be boolean or soft weights ``a_ik ∈ [0, 1]`` (expected hits; the
"λ-shrinkage of soft membership" of method §5.4).
"""

from __future__ import annotations

import math
from typing import Callable, Mapping, Sequence

import numpy as np

from agentxgb import BOOTSTRAP_SEED

DEFAULT_LAM = 1.0  # docs/validation_plan.md §3.2 (E2): λ = 1.0
DEFAULT_N_PERM = 200  # method §5.6: placebo ×200
DEFAULT_N_BOOT = 2000  # docs/metrics.md §5.1: B ≥ 2000


# --------------------------------------------------------------------------
# residuals
# --------------------------------------------------------------------------
def residuals(y_true, p, eps: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """``(g, h)`` from true labels and predicted probabilities."""
    y = np.asarray(y_true, dtype=float)
    pr = np.asarray(p, dtype=float)
    if y.ndim != 1 or pr.ndim != 1 or y.shape != pr.shape:
        raise ValueError("y_true and p must be 1-D arrays of equal length")
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("y_true must be binary 0/1")
    if not np.isfinite(pr).all():
        raise ValueError("p must be finite")
    pr = np.clip(pr, eps, 1.0 - eps)
    return pr - y, pr * (1.0 - pr)


def _weights(hits) -> np.ndarray:
    a = np.asarray(hits, dtype=float)
    if a.ndim != 1:
        raise ValueError("hits must be a 1-D array")
    if not np.isfinite(a).all():
        raise ValueError("hits must be finite")
    if (a < -1e-9).any() or (a > 1 + 1e-9).any():
        raise ValueError("hits must lie in [0, 1] (boolean or soft weights)")
    return np.clip(a, 0.0, 1.0)


def _check_gh(g, h, n: int) -> tuple[np.ndarray, np.ndarray]:
    g = np.asarray(g, dtype=float)
    h = np.asarray(h, dtype=float)
    if g.ndim != 1 or h.ndim != 1 or g.shape != (n,) or h.shape != (n,):
        raise ValueError(f"g and h must be 1-D arrays of length {n}")
    if not (np.isfinite(g).all() and np.isfinite(h).all()):
        raise ValueError("g and h must be finite")
    if (h < -1e-12).any():
        raise ValueError("h must be non-negative (h = p(1-p))")
    return g, h


def _validate_reg(lam: float, gamma: float) -> None:
    if not (math.isfinite(lam) and lam > 0):
        raise ValueError("lam must be a positive finite number")
    if not math.isfinite(gamma):
        raise ValueError("gamma must be finite")


# --------------------------------------------------------------------------
# tag stump / split gain
# --------------------------------------------------------------------------
def residual_gain_for_hits(hits, g, h, lam: float = DEFAULT_LAM, gamma: float = 0.0) -> dict:
    """Tag-stump ledger for one hit set: ``G, H, n, w*, score, gain``.

    ``gain = ½ G²/(H+λ) − γ`` is the XGBoost leaf gain of a stump on this tag.
    """
    a = _weights(hits)
    g, h = _check_gh(g, h, a.size)
    _validate_reg(lam, gamma)
    G = float(a @ g)
    H = float(a @ h)
    n = float(a.sum())
    score = 0.5 * G * G / (H + lam)
    return {"G": G, "H": H, "n": n, "w": -G / (H + lam), "score": score, "gain": score - gamma,
            "lam": float(lam), "gamma": float(gamma)}


def split_gain(parent_hits, children_hits: Sequence, g, h, lam: float = DEFAULT_LAM,
               gamma: float = 0.0) -> dict:
    """Split gain of ``P → {c₁..c_m}`` (method §5.4).

    ``g`` / ``h`` must be the residuals of the model **with the parent tag's
    feature group removed**; otherwise the gain is the (much smaller) gain of
    adding children next to a parent that already explains the same signal.
    """
    pw = _weights(parent_hits)
    g, h = _check_gh(g, h, pw.size)
    _validate_reg(lam, gamma)
    if len(children_hits) < 2:
        raise ValueError("a split needs at least two children")
    parent = residual_gain_for_hits(pw, g, h, lam, 0.0)
    children = [residual_gain_for_hits(c, g, h, lam, 0.0) for c in children_hits]
    m = len(children)
    children_score = float(sum(c["score"] for c in children))
    gain = children_score - parent["score"] - gamma * (m - 1)
    covered = float(sum(c["n"] for c in children))
    return {"gain": gain, "children_score": children_score, "parent_score": parent["score"],
            "parent": parent, "children": children, "m": m, "n_leaves_added": m - 1,
            "coverage": covered / parent["n"] if parent["n"] > 0 else float("nan"),
            "lam": float(lam), "gamma": float(gamma)}


def partition_gain(groups: Sequence, g, h, lam: float = DEFAULT_LAM, gamma: float = 0.0) -> dict:
    """Gain of a partition whose "parent" is the union of its own groups.

    For ``m = 1`` this is the tag-stump gain; for ``m ≥ 2`` it is the split gain
    with ``P = ∪ c``.  Used for the non-semantic controls, where no external
    parent exists.
    """
    ws = [_weights(x) for x in groups]
    if not ws:
        raise ValueError("at least one group is required")
    n = ws[0].size
    if any(w.size != n for w in ws):
        raise ValueError("all groups must have the same length")
    g, h = _check_gh(g, h, n)
    _validate_reg(lam, gamma)
    m = len(ws)
    stats = [residual_gain_for_hits(w, g, h, lam, 0.0) for w in ws]
    union = np.clip(np.sum(ws, axis=0), 0.0, 1.0)
    u = residual_gain_for_hits(union, g, h, lam, 0.0)
    children_score = float(sum(s["score"] for s in stats))
    parent_score = u["score"] if m >= 2 else 0.0
    penalty = gamma * (m - 1) if m >= 2 else gamma
    return {"gain": children_score - parent_score - penalty, "children_score": children_score,
            "parent_score": parent_score, "children": stats, "m": m, "lam": float(lam), "gamma": float(gamma)}


# --------------------------------------------------------------------------
# placebo
# --------------------------------------------------------------------------
def placebo_gain(hits, g, h, lam: float = DEFAULT_LAM, gamma: float = 0.0, n_perm: int = DEFAULT_N_PERM,
                 seed: int = BOOTSTRAP_SEED, alpha: float = 0.05, n_tests: int = 1,
                 return_null: bool = False) -> dict:
    """Permutation null of the stump gain: the hit vector is randomly permuted
    across users ``n_perm`` times (same cardinality), giving the noise floor.

    ``q_corr`` is the ``1 − α/(K·T)`` quantile (multiple-comparison correction
    over ``n_tests = K·T`` attempts, method §5.4); ``p_value`` is the exact
    permutation p-value ``(1 + #{null ≥ obs}) / (n_perm + 1)``.
    """
    a = _weights(hits)
    g, h = _check_gh(g, h, a.size)
    _validate_reg(lam, gamma)
    if n_perm < 1:
        raise ValueError("n_perm must be >= 1")
    if n_tests < 1:
        raise ValueError("n_tests must be >= 1")
    obs = residual_gain_for_hits(a, g, h, lam, gamma)["gain"]
    rng = np.random.default_rng(seed)
    G = np.empty(n_perm)
    H = np.empty(n_perm)
    step = max(1, int(2_000_000 // max(a.size, 1)))
    for start in range(0, n_perm, step):
        stop = min(n_perm, start + step)
        perm = rng.permuted(np.broadcast_to(a, (stop - start, a.size)), axis=1)
        G[start:stop] = perm @ g
        H[start:stop] = perm @ h
    null = 0.5 * G * G / (H + lam) - gamma
    q_corr = float(np.quantile(null, 1.0 - alpha / n_tests))
    out = {
        "gain": obs, "null_mean": float(null.mean()), "null_std": float(null.std(ddof=1)) if n_perm > 1 else 0.0,
        "null_q95": float(np.quantile(null, 0.95)), "null_q_corr": q_corr, "p_value": float((1 + (null >= obs).sum()) / (n_perm + 1)),
        "n_perm": int(n_perm), "seed": int(seed), "alpha": float(alpha), "n_tests": int(n_tests),
        "lam": float(lam), "gamma": float(gamma),
    }
    if return_null:
        out["null"] = null
    return out


def placebo_split_gain(parent_hits, children_hits: Sequence, g, h, lam: float = DEFAULT_LAM, gamma: float = 0.0,
                       n_perm: int = DEFAULT_N_PERM, seed: int = BOOTSTRAP_SEED, alpha: float = 0.05,
                       n_tests: int = 1, return_null: bool = False) -> dict:
    """Permutation null of the split gain: the child labels are permuted among
    the parent's hit users (group sizes preserved)."""
    pw = _weights(parent_hits)
    g, h = _check_gh(g, h, pw.size)
    _validate_reg(lam, gamma)
    cw = [_weights(c) for c in children_hits]
    if len(cw) < 2 or any(c.size != pw.size for c in cw):
        raise ValueError("children must be at least two 1-D arrays aligned with the parent")
    if n_perm < 1:
        raise ValueError("n_perm must be >= 1")
    obs = split_gain(pw, cw, g, h, lam, gamma)
    idx = np.flatnonzero(pw > 0)
    gp, hp = g[idx], h[idx]
    sizes = [int(round(float(c[idx].sum()))) for c in cw]
    m = len(cw)
    parent_score = 0.5 * float(gp.sum()) ** 2 / (float(hp.sum()) + lam)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(int)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    if idx.size == 0 or sum(sizes) == 0:
        null[:] = -gamma * (m - 1)
    else:
        for b in range(n_perm):
            perm = rng.permutation(idx.size)
            gperm, hperm = gp[perm], hp[perm]
            Gc = np.array([gperm[s:s + sz].sum() for s, sz in zip(starts, sizes)])
            Hc = np.array([hperm[s:s + sz].sum() for s, sz in zip(starts, sizes)])
            null[b] = float(np.sum(0.5 * Gc * Gc / (Hc + lam))) - parent_score - gamma * (m - 1)
    q_corr = float(np.quantile(null, 1.0 - alpha / n_tests))
    out = {
        "gain": obs["gain"], "null_mean": float(null.mean()),
        "null_std": float(null.std(ddof=1)) if n_perm > 1 else 0.0,
        "null_q95": float(np.quantile(null, 0.95)), "null_q_corr": q_corr,
        "p_value": float((1 + (null >= obs["gain"]).sum()) / (n_perm + 1)),
        "n_perm": int(n_perm), "seed": int(seed), "alpha": float(alpha), "n_tests": int(n_tests),
        "lam": float(lam), "gamma": float(gamma),
    }
    if return_null:
        out["null"] = null
    return out


# --------------------------------------------------------------------------
# same-cardinality non-semantic controls (method §5.6 step 4)
# --------------------------------------------------------------------------
def _union_count(X: np.ndarray, cols: Sequence[int]) -> np.ndarray:
    return X[:, list(cols)].any(axis=1) if len(cols) else np.zeros(X.shape[0], dtype=bool)


def _closest_block(X: np.ndarray, candidates: Sequence[int], target: int) -> list[int]:
    """Contiguous block of hosts (in the given order) whose union user count is
    closest to ``target``.  Ties go to the earlier (higher-frequency) block."""
    if not candidates or target <= 0:
        return []
    best: tuple[int, int, list[int]] | None = None  # (abs diff, start, cols)
    cand = list(candidates)
    for i in range(len(cand)):
        union = np.zeros(X.shape[0], dtype=bool)
        for j in range(i, len(cand)):
            union |= X[:, cand[j]]
            cnt = int(union.sum())
            diff = abs(cnt - target)
            if best is None or diff < best[0]:
                best = (diff, i, cand[i:j + 1])
            if cnt >= target:
                break
    return best[2] if best is not None else []


def _greedy_prefix(X: np.ndarray, order: Sequence[int], target: int) -> list[int]:
    """Random host group of about ``target`` users.

    Hosts are visited in random order and added while the union stays within
    ``target``; if the target is not reached, the host that overshoots it least
    is added last.  (Taking the first host that crosses the target would let a
    single popular host blow the cardinality up, which is exactly what the
    same-cardinality requirement rules out.)
    """
    cols: list[int] = []
    union = np.zeros(X.shape[0], dtype=bool)
    best: tuple[int, int] | None = None  # (overshoot, host)
    for c in order:
        after = int((union | X[:, c]).sum())
        if after <= target:
            cols.append(int(c))
            union = union | X[:, c]
            if after == target:
                break
        elif best is None or after - target < best[0]:
            best = (after - target, int(c))
    if int(union.sum()) < target and best is not None:
        cols.append(best[1])
    return cols


def _freq_order(X: np.ndarray, pool: Sequence[int], host_names: Sequence[str]) -> list[int]:
    """Pool hosts by user frequency (desc), ties by host name (asc): deterministic."""
    counts = X[:, list(pool)].sum(axis=0)
    pairs = sorted(zip(counts.tolist(), [host_names[c] for c in pool], pool), key=lambda t: (-t[0], t[1]))
    return [c for _, _, c in pairs]


def _gain_from_scores(S_groups: np.ndarray, S_union: np.ndarray | None, m: int, gamma: float,
                      axis: int = 0) -> np.ndarray:
    """Gain of every partition along the last axis, mirroring
    :func:`partition_gain`: ``Σ s_c − s_union − γ(m−1)`` for ``m ≥ 2``;
    ``s_1 − γ`` for a single tag.  ``axis`` is the group axis of ``S_groups``."""
    children = S_groups.sum(axis=axis, keepdims=True)
    if m >= 2 and S_union is not None:
        union = S_union[:, None, :] if (axis == 1 and S_union.ndim == 2) else S_union
        return np.squeeze(children - union - gamma * (m - 1), axis=axis)
    return np.squeeze(children - gamma, axis=axis)


def same_cardinality_controls(
    hits,
    g,
    h,
    incidence: np.ndarray,
    host_names: Sequence[str] | None = None,
    pool_hosts: Sequence[str] | None = None,
    children_hits: Sequence | None = None,
    lam: float = DEFAULT_LAM,
    gamma: float = 0.0,
    n_reps: int = DEFAULT_N_PERM,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = 0.05,
    return_controls: bool = False,
) -> dict:
    """Compare a candidate with two non-semantic controls of the same shape.

    * ``G_ctl`` — hosts of the pool sorted by user frequency, cut into ``m``
      contiguous frequency-quantile blocks whose hit-user cardinalities match
      the candidate's groups as closely as possible ("父标签内 host 频次分位分桶").
    * ``G_rand`` — ``n_reps`` random host groups (hosts drawn in random order
      until the cardinality is reached); reported as mean / q95 / max.

    ``m = 1`` is a single candidate (derive); ``m ≥ 2`` is a split (pass
    ``children_hits``).  Controls are scored with :func:`partition_gain`, i.e.
    each partition is compared with *its own* union.

    The read-out is ``ΔG = G_cand − max(G_ctl, G_rand)`` with a user-level
    bootstrap percentile CI (the same resample for all three gains); the
    method's criterion is ``ci_low > 0``.

    Parameters
    ----------
    incidence:
        ``(n_users, n_hosts)`` boolean user × host visit matrix.
    pool_hosts:
        Hosts the controls are drawn from (the parent tag's hosts for a split;
        default: every host).
    """
    X = np.asarray(incidence)
    if X.ndim != 2:
        raise ValueError("incidence must be a 2-D (n_users, n_hosts) array")
    X = X.astype(bool, copy=False)
    n_users, n_hosts = X.shape
    host_names = list(host_names) if host_names is not None else [f"h{i}" for i in range(n_hosts)]
    if len(host_names) != n_hosts:
        raise ValueError("host_names must align with the columns of incidence")
    g, h = _check_gh(g, h, n_users)
    _validate_reg(lam, gamma)
    if n_reps < 1 or n_boot < 1:
        raise ValueError("n_reps and n_boot must be >= 1")

    if children_hits is None:
        groups = [_weights(hits)]
    else:
        groups = [_weights(c) for c in children_hits]
    if len(groups) == 0 or any(w.size != n_users for w in groups):
        raise ValueError("hits / children_hits must be 1-D arrays of length n_users")
    m = len(groups)
    targets = [int(round(float(w.sum()))) for w in groups]

    if pool_hosts is None:
        pool = list(range(n_hosts))
    else:
        lookup = {nm: i for i, nm in enumerate(host_names)}
        missing = [nm for nm in pool_hosts if nm not in lookup]
        if missing:
            raise ValueError(f"pool hosts not in incidence: {missing[:5]}")
        pool = sorted({lookup[nm] for nm in pool_hosts})
    if not pool:
        raise ValueError("the control pool is empty")

    # --- G_ctl: frequency-quantile blocks with matched cardinality ---------
    order = _freq_order(X, pool, host_names)
    ctl_cols: list[list[int]] = []
    remaining = list(order)
    for target in targets:
        block = _closest_block(X, remaining, target)
        ctl_cols.append(block)
        used = set(block)
        remaining = [c for c in remaining if c not in used]
    ctl_groups = [_union_count(X, cols).astype(float) for cols in ctl_cols]

    # --- G_rand: random host groups with matched cardinality ---------------
    rng = np.random.default_rng(seed)
    rand_cols: list[list[list[int]]] = []
    for _ in range(n_reps):
        perm = rng.permutation(pool).tolist()
        rep: list[list[int]] = []
        for target in targets:
            cols = _greedy_prefix(X, perm, target)
            rep.append(cols)
            used = set(cols)
            perm = [c for c in perm if c not in used]
        rand_cols.append(rep)

    def stack(group_list: Sequence) -> tuple[np.ndarray, np.ndarray]:
        W = np.asarray(group_list, dtype=float).reshape(-1, n_users)  # (k*m, n_users)
        unions = np.clip(W.reshape(len(group_list), m, n_users).sum(axis=1), 0.0, 1.0)  # (k, n_users)
        return W, unions

    W_c, U_c = stack([groups])
    W_ctl, U_ctl = stack([ctl_groups])
    W_rand, U_rand = stack([[_union_count(X, cols).astype(float) for cols in rep] for rep in rand_cols])

    # --- point estimates ---------------------------------------------------
    def point(W: np.ndarray, U: np.ndarray) -> np.ndarray:
        S = 0.5 * (W @ g) ** 2 / (W @ h + lam)  # (k*m,)
        Su = 0.5 * (U @ g) ** 2 / (U @ h + lam)  # (k,)
        return _gain_from_scores(S.reshape(-1, m).T, Su[None, :], m, gamma)

    cand_gain = float(point(W_c, U_c)[0])
    ctl_gain = float(point(W_ctl, U_ctl)[0])
    rand_gains = point(W_rand, U_rand)
    rand_mean = float(rand_gains.mean())

    # --- user-level bootstrap (shared resamples) ----------------------------
    W_all = np.vstack([W_c, U_c, W_ctl, U_ctl, W_rand, U_rand])
    M = rng.multinomial(n_users, np.full(n_users, 1.0 / n_users), size=n_boot).T.astype(float)  # (n_users, B)
    G = W_all @ (g[:, None] * M)
    H = W_all @ (h[:, None] * M)
    S = 0.5 * G * G / (H + lam)
    i0 = 0
    cand_g = _gain_from_scores(S[i0:i0 + m], S[i0 + m:i0 + m + 1], m, gamma)
    i0 += m + 1
    ctl_g = _gain_from_scores(S[i0:i0 + m], S[i0 + m:i0 + m + 1], m, gamma)
    i0 += m + 1
    S_rand = S[i0:].reshape(n_reps, m + 1, n_boot)
    rand_g = _gain_from_scores(S_rand[:, :m, :], S_rand[:, m, :], m, gamma, axis=1).mean(axis=0)
    delta = cand_g - np.maximum(ctl_g, rand_g)
    lo, hi = np.quantile(delta, [alpha / 2, 1.0 - alpha / 2])
    se = float(np.std(delta, ddof=1)) if n_boot > 1 else 0.0
    z = 1.959963984540054 if abs(alpha - 0.05) < 1e-12 else float(
        __import__("scipy.stats", fromlist=["norm"]).norm.ppf(1.0 - alpha / 2))

    out = {
        "gain": cand_gain, "G_ctl": ctl_gain, "G_rand": rand_mean,
        "G_rand_q95": float(np.quantile(rand_gains, 0.95)), "G_rand_max": float(rand_gains.max()),
        "p_rand": float((1 + (rand_gains >= cand_gain).sum()) / (n_reps + 1)),
        "delta": cand_gain - max(ctl_gain, rand_mean),
        # percentile CI (docs/metrics.md §5.1 convention).  The gain ½G²/(H+λ) is
        # convex in G, so its bootstrap distribution is shifted upward and the
        # percentile interval need not contain the point estimate; the normal
        # approximation δ ± z·SE is centred on it.  ``ci_low_gate`` is the lower
        # of the two: a candidate must clear both to count as "better than the
        # controls" (method §5.6 step 4).
        "ci_low": float(lo), "ci_high": float(hi), "se": se,
        "normal_ci_low": cand_gain - max(ctl_gain, rand_mean) - z * se,
        "normal_ci_high": cand_gain - max(ctl_gain, rand_mean) + z * se,
        "ci_low_gate": float(min(lo, cand_gain - max(ctl_gain, rand_mean) - z * se)),
        "n_boot": int(n_boot), "n_reps": int(n_reps), "seed": int(seed), "alpha": float(alpha),
        "m": m, "lam": float(lam), "gamma": float(gamma), "pool_size": len(pool),
        "cardinality": {"candidate": targets,
                        "ctl": [int(w.sum()) for w in ctl_groups],
                        "rand_mean": [float(v) for v in np.mean(
                            [[_union_count(X, cols).sum() for cols in rep] for rep in rand_cols], axis=0)]},
        "ctl_hosts": [[host_names[c] for c in cols] for cols in ctl_cols],
    }
    if return_controls:
        out["rand_hosts"] = [[[host_names[c] for c in cols] for cols in rep] for rep in rand_cols]
        out["ctl_groups"] = ctl_groups
    return out


# --------------------------------------------------------------------------
# maintenance: grouped permutation importance / group Shapley (Owen, reference)
# --------------------------------------------------------------------------
def _default_metric(y, scores) -> float:
    from agentxgb import evaluation  # frozen metric implementation (W1)

    return float(evaluation.evaluate(y, scores)["roc_auc"])


def group_permutation_importance(predict_fn: Callable, X, y, groups: Mapping[str, Sequence[str]],
                                 n_repeats: int = 5, seed: int = BOOTSTRAP_SEED,
                                 metric: Callable | None = None) -> dict:
    """Grouped permutation importance: all columns of a tag are permuted with
    **one shared permutation** per repeat; the importance is the metric drop.

    This is the primary maintenance signal (method §5.4); naive SHAP sums over
    collinear tag features are biased and are deliberately not provided.
    """
    import pandas as pd

    metric = metric or _default_metric
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame")
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    base = float(metric(y, predict_fn(X)))
    out: dict[str, dict] = {"_base": {"metric": base, "n_repeats": 0}}
    for name, cols in groups.items():
        cols = [c for c in cols if c in X.columns]
        if not cols:
            continue
        drops = []
        for _ in range(n_repeats):
            perm = rng.permutation(len(X))
            Xp = X.copy()
            Xp[cols] = X[cols].to_numpy()[perm]
            drops.append(base - float(metric(y, predict_fn(Xp))))
        out[name] = {"mean": float(np.mean(drops)), "std": float(np.std(drops, ddof=1)) if n_repeats > 1 else 0.0,
                     "n_repeats": int(n_repeats), "n_columns": len(cols)}
    return out


def group_shapley_values(predict_fn: Callable, X, y, groups: Mapping[str, Sequence[str]],
                         n_permutations: int = 16, seed: int = BOOTSTRAP_SEED,
                         metric: Callable | None = None, max_evaluations: int = 2000) -> dict:
    """Sampled group-Shapley (Owen values with a trivial inner structure) over
    tag groups — a *reference* reading only (method §5.4: Owen alone is biased
    for retirement under collinearity).

    ``v(S)`` = metric of the fixed model when the columns outside ``S`` are
    masked to NaN (XGBoost's missing-value default direction).  Evaluations are
    capped by ``max_evaluations``; ``n_evaluations`` is reported.
    """
    import pandas as pd

    metric = metric or _default_metric
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame")
    y = np.asarray(y)
    names = [n for n, cols in groups.items() if any(c in X.columns for c in cols)]
    if not names:
        return {"values": {}, "n_evaluations": 0}
    budget = max(1, min(n_permutations, max_evaluations // (len(names) + 1)))
    cols_of = {n: [c for c in groups[n] if c in X.columns] for n in names}
    rng = np.random.default_rng(seed)
    values = {n: 0.0 for n in names}
    n_eval = 0

    def v(active: set[str]) -> float:
        nonlocal n_eval
        Xm = X.copy()
        keep = [c for n in active for c in cols_of[n]]
        drop = [c for c in X.columns if c not in set(keep)]
        if drop:
            Xm[drop] = np.nan
        n_eval += 1
        return float(metric(y, predict_fn(Xm)))

    for _ in range(budget):
        order = rng.permutation(len(names))
        active: set[str] = set()
        prev = v(set())
        for idx in order:
            name = names[idx]
            active.add(name)
            cur = v(active)
            values[name] += cur - prev
            prev = cur
    return {"values": {n: values[n] / budget for n in names}, "n_permutations": int(budget),
            "n_evaluations": int(n_eval), "seed": int(seed)}


# --------------------------------------------------------------------------
# small statistical helpers for the stats ledger
# --------------------------------------------------------------------------
def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (blind-review precision)."""
    if n <= 0:
        return (float("nan"), float("nan"))
    if abs(alpha - 0.05) < 1e-12:
        z = 1.959963984540054
    else:
        from scipy.stats import norm

        z = float(norm.ppf(1 - alpha / 2))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def shrunk_precision(tp: float, n: float, prior: float, lam: float = 1.0) -> float:
    """Precision shrunk toward ``prior``: ``(tp + λ·prior) / (n + λ)`` (method §5.4)."""
    return (tp + lam * prior) / (n + lam) if (n + lam) > 0 else float("nan")


def psi(expected, actual, bins: int = 10, eps: float = 1e-6) -> float:
    """Population Stability Index of ``actual`` against the ``expected`` baseline."""
    e = np.asarray(expected, dtype=float)
    a = np.asarray(actual, dtype=float)
    e = e[np.isfinite(e)]
    a = a[np.isfinite(a)]
    if e.size == 0 or a.size == 0:
        return float("nan")
    qs = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if qs.size < 2:
        return 0.0
    edges = qs.copy()
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, bins=edges)[0] / e.size
    pa = np.histogram(a, bins=edges)[0] / a.size
    pe = np.clip(pe, eps, None)
    pa = np.clip(pa, eps, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))

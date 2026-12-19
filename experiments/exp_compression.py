"""E1 · Compression-loss gate (readable substitute) — stage A, train-only.

Teacher : W1 B2b XGB (B0 structural + Top-200 train host count bag, frozen
          hyperparameters) -> train OOF scores (frozen protocol; must match
          reports/baseline.md train OOF AUC 0.5500).
Student : label-stub additive model
              F(u) = b + Σ_k w_k · 1[hit_k(u)]
          (PURE stubs, no interactions, no continuous structural features;
          weights fit by Newton/IRLS on the logistic loss with L2 λ=1.0).
Labels  : pre-registered deterministic candidate dictionary (no flags used):
            15 seed labels = 5 B1 categories × {hit>=1, >=3, >=10 events}
           100 host-presence labels = "visited host h" for train top-100 hosts
          forward greedy selection by residual gain ½·G_k²/(H_k+λ) on soft
          residual g_i = p_i − t_i, h_i = p_i(1−p_i), target t_i = teacher
          T_f in-sample probability on the training fold (fold-clean: the
          held-out fold never enters student fitting).

Writes results/gates_compression.json (+ prints summary).
Human report: reports/gates_compression.md

Never reads test/oot flags.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import spearmanr

from agentxgb import BOOTSTRAP_SEED, SEED, baselines as B, evaluation, rsi
from experiments import common, features as F

MODELS = ("B0", "B1", "B2b")
COUNTS = (5, 10, 15, 20, 25, 30, 35, 40)
BOOT_COUNTS = (10, 20, 30, 40)
L2 = 1.0  # frozen XGB reg_lambda / method λ


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _compact_delta(d: dict) -> dict:
    out = {}
    for m in ("roc_auc", "average_precision", "recall_at_5pct"):
        out[m] = {
            "delta": d["delta"][m], "ci_low": d["ci_low"][m],
            "ci_high": d["ci_high"][m], "se": d["se"][m], "mde80": d["mde80"][m],
        }
    out["B"] = d["B"]
    out["n"] = d["n"]
    out["n_pos"] = d["n_pos"]
    return out


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_newton(L: np.ndarray, t: np.ndarray, l2: float = L2, max_iter: int = 60,
               tol: float = 1e-9) -> np.ndarray:
    """Logistic regression with binary design L (n×m) + intercept, L2 on weights only.

    Newton / IRLS with a simple step-halving line search.  Returns weights
    ``[intercept, w_1..w_m]``.  This is the additive label-stub model fit
    (method §5.4 Newton step w* = −G/(H+λ) is the one-step version of this).
    """
    n, m = L.shape
    X = np.column_stack([np.ones(n, dtype=np.float64), L.astype(np.float64)])
    pen = np.ones(m + 1, dtype=np.float64)
    pen[0] = 0.0  # do not penalise the intercept
    w = np.zeros(m + 1, dtype=np.float64)
    pbar = float(np.clip(t.mean(), 1e-6, 1 - 1e-6))
    w[0] = math.log(pbar / (1 - pbar))

    def loss(p: np.ndarray, ww: np.ndarray) -> float:
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return float(-np.sum(t * np.log(p) + (1 - t) * np.log(1 - p))
                     + 0.5 * l2 * np.sum(pen * ww * ww))

    for _ in range(max_iter):
        z = X @ w
        p = sigmoid(z)
        grad = X.T @ (p - t) + l2 * pen * w
        W = p * (1 - p)
        H = (X * W[:, None]).T @ X + l2 * np.diag(pen) + 1e-10 * np.eye(m + 1)
        try:
            delta = np.linalg.solve(H, -grad)
        except np.linalg.LinAlgError:
            delta = np.linalg.lstsq(H, -grad, rcond=None)[0]
        if float(np.max(np.abs(delta))) < tol:
            w = w + delta
            break
        l0 = loss(p, w)
        step = 1.0
        for _ls in range(12):
            w_new = w + step * delta
            p_new = sigmoid(X @ w_new)
            l1 = loss(p_new, w_new)
            if l1 <= l0 + 1e-12:
                w = w_new
                break
            step *= 0.5
        else:
            w = w + step * delta
        if float(np.max(np.abs(step * delta))) < tol:
            break
    return w


def build_candidate_labels(ids: list[str], b1: pd.DataFrame, hc: pl.DataFrame,
                           top_hosts: int = 100) -> tuple[list[str], np.ndarray, list[dict]]:
    """Pre-registered candidate binary label dictionary (no flags).

    Returns (names, L bool [n_users × n_labels], meta rows).
    """
    names: list[str] = []
    cols: list[np.ndarray] = []
    meta: list[dict] = []

    # 1) seed categories × thresholds
    cats = list(B.B1_CATEGORIES.keys())
    for c in cats:
        cnt = b1[f"{c}_n_events"].to_numpy(dtype=float)
        for thr in (1, 3, 10):
            mk = cnt >= thr
            names.append(f"seed:{c}:n_events>={thr}")
            cols.append(mk)
            meta.append({"family": "seed", "category": c, "threshold": thr,
                         "n_hit": int(mk.sum())})

    # 2) host presence labels: train top-100 hosts by user frequency
    hr = (
        hc.group_by("host")
        .agg(pl.len().alias("n_users"), pl.col("n_events").sum().alias("n_events"))
        .sort(["n_users", "n_events", "host"], descending=[True, True, False])
        .head(top_hosts)
        .to_dicts()
    )
    sel_hosts = [r["host"] for r in hr]
    hc_pres = (
        hc.filter(pl.col("host").is_in(sel_hosts))
        .select(["sample_id", "host", "n_events"])
        .to_pandas()
    )
    piv = (
        hc_pres.assign(present=1)
        .pivot_table(index="sample_id", columns="host", values="present", aggfunc="max")
        .reindex(ids)
        .fillna(0.0)
    )
    for r in hr:
        h = r["host"]
        mk = (piv[h].to_numpy(dtype=float) > 0) if h in piv.columns else np.zeros(len(ids), bool)
        names.append(f"host:{h}")
        cols.append(mk)
        meta.append({"family": "host", "host": h, "host_rank": r["n_users"],
                     "n_hit": int(mk.sum())})
    L = np.column_stack(cols) if cols else np.zeros((len(ids), 0), dtype=bool)
    return names, L, meta


def run(rebuild: bool = False) -> dict:
    t0 = time.time()
    ids = common.train_ids()
    _, y = common.load_train_labels()
    ids_arr = np.asarray(ids)
    folds = common.make_folds(y)
    vocab = json.loads((common.RESULTS_DIR / "baseline.json").read_text())["vocab"]

    feats = None if rebuild else common.load_features("full")
    if feats is None:
        log("full feature cache missing -> building ...")
        ev = common.events_variant("full")
        feats = F.build_features_from_events(ev, vocab, ids)
        common.save_features("full", feats)

    X_teacher = feats["B2b"].reindex(ids)
    b1 = feats["B1"].reindex(ids)
    hc = common.host_user_counts_train()

    names, L, cand_meta = build_candidate_labels(ids, b1, hc, top_hosts=100)
    log(f"candidate labels: {len(names)} (seeded 15 + hosts 100)")

    # ---- teacher fold fits + student fold fits -----------------------------
    teacher_oof = np.zeros(len(y))
    teacher_insample = np.zeros(len(y))
    student_oof = {c: np.zeros(len(y)) for c in COUNTS}
    student_insample = {c: np.zeros(len(y)) for c in COUNTS}
    per_fold_teacher = {}
    per_fold_student = {c: {} for c in COUNTS}
    selected_order: dict[str, list[str]] = {}
    selected_weights: dict[str, list] = {}

    for k, (tr, va) in enumerate(folds):
        # teacher T_f trained ONLY on train fold
        p_tr = common.fit_predict(X_teacher.iloc[tr], y[tr], X_teacher.iloc[tr])
        p_va = common.fit_predict(X_teacher.iloc[tr], y[tr], X_teacher.iloc[va])
        teacher_oof[va] = p_va
        teacher_insample[tr] = p_tr
        per_fold_teacher[f"fold{k}"] = {
            "n_va": int(va.size), "n_pos_va": int(y[va].sum()),
            "oof_auc": evaluation.evaluate(y[va], p_va, ids_arr[va])["roc_auc"],
            "in_sample_auc_tr": evaluation.evaluate(y[tr], p_tr, ids_arr[tr])["roc_auc"],
        }

        target = np.clip(p_tr, 1e-6, 1 - 1e-6)
        L_tr, L_va = L[tr], L[va]
        y_tr, y_va = y[tr], y[va]
        ids_tr, ids_va = ids_arr[tr], ids_arr[va]

        # greedy forward selection on the training fold
        selected: list[int] = []
        sel_bool = np.zeros(L.shape[1], dtype=bool)
        w = np.zeros(1)
        fold_order: list[str] = []
        fold_weights: list[dict] = []

        for m in range(1, max(COUNTS) + 1):
            # residuals of current student model on the training fold
            if m == 1:
                p_cur = np.full(tr.size, float(np.clip(target.mean(), 1e-6, 1 - 1e-6)))
            else:
                z = w[0] + L_tr[:, selected].astype(float) @ w[1:]
                p_cur = sigmoid(z)
            g = p_cur - target
            h = p_cur * (1 - p_cur)
            # candidate gains: vectorised over remaining candidates
            G = L_tr.T @ g  # (K,)
            H = L_tr.T @ h  # (K,)
            score = np.where(H > 0, 0.5 * G ** 2 / (H + L2), -np.inf)
            score[sel_bool] = -np.inf
            best = int(np.argmax(score))
            if not np.isfinite(score[best]):
                # no candidate with positive Hessian mass left
                break
            selected.append(best)
            sel_bool[best] = True
            fold_order.append(names[best])
            w = fit_newton(L_tr[:, selected], target, l2=L2)
            if m in COUNTS:
                # held-out fold score (student_f never saw fold va labels/targets)
                z_va = w[0] + L_va[:, selected].astype(float) @ w[1:]
                s_va = sigmoid(z_va)
                student_oof[m][va] = s_va
                # in-sample score on training fold
                s_tr = sigmoid(w[0] + L_tr[:, selected].astype(float) @ w[1:])
                student_insample[m][tr] = s_tr
                per_fold_student[m][f"fold{k}"] = {
                    "oof_auc": evaluation.evaluate(y_va, s_va, ids_va)["roc_auc"],
                    "in_sample_auc_tr": evaluation.evaluate(y_tr, s_tr, ids_tr)["roc_auc"],
                }
                fold_weights.append({"m": m, "weights": w.tolist(),
                                     "selected": [names[j] for j in selected]})
        selected_order[f"fold{k}"] = fold_order
        selected_weights[f"fold{k}"] = fold_weights
        log(f"fold{k}: teacher OOF AUC={per_fold_teacher[f'fold{k}']['oof_auc']:.4f}; "
            f"student@40 OOF AUC={per_fold_student[40][f'fold{k}']['oof_auc']:.4f}")

    # ---- pooled metrics ----------------------------------------------------
    teacher_point = evaluation.evaluate(y, teacher_oof, ids_arr)
    teacher_in_point = evaluation.evaluate(y, teacher_insample, ids_arr)
    curve = []
    for m in COUNTS:
        sp = evaluation.evaluate(y, student_oof[m], ids_arr)
        si = evaluation.evaluate(y, student_insample[m], ids_arr)
        gap = teacher_point["roc_auc"] - sp["roc_auc"]
        row = {
            "m_labels": m,
            "student_oof_auc": sp["roc_auc"],
            "student_oof_ap": sp["average_precision"],
            "student_oof_recall_at_5pct": sp["recall_at_5pct"],
            "teacher_oof_auc": teacher_point["roc_auc"],
            "gap_teacher_minus_student": gap,
            "student_in_sample_auc_pooled": si["roc_auc"],
            "teacher_in_sample_auc_pooled": teacher_in_point["roc_auc"],
            "in_sample_gap_teacher_minus_student": (
                teacher_in_point["roc_auc"] - si["roc_auc"]),
            "per_fold_student_oof_auc": per_fold_student[m],
        }
        if m in BOOT_COUNTS:
            d = evaluation.paired_delta(y, student_oof[m], teacher_oof, ids_arr,
                                        B=common.B_DEFAULT, seed=BOOTSTRAP_SEED)
            row["paired_delta_student_minus_teacher"] = _compact_delta(d)
            row["gap_ci_from_delta"] = {
                "gap_point": -d["delta"]["roc_auc"],
                "ci_low": -d["ci_high"]["roc_auc"],
                "ci_high": -d["ci_low"]["roc_auc"],
            }
        curve.append(row)

    # rank correlation between student@40 and teacher OOF (diagnostic)
    rho_teacher_student = float(spearmanr(student_oof[40], teacher_oof).statistic)

    gap40 = teacher_point["roc_auc"] - evaluation.evaluate(y, student_oof[40], ids_arr)["roc_auc"]
    tier = rsi.compression_tier(gap40)

    base_xcheck = None
    bpath = common.RESULTS_DIR / "baseline.json"
    if bpath.exists():
        base = json.loads(bpath.read_text())
        ref = base["splits"]["train_oof"]["models"]["B2b"]["roc_auc"]
        base_xcheck = {"baseline_json_B2b_oof_auc": ref,
                       "recomputed_teacher_oof_auc": teacher_point["roc_auc"],
                       "abs_diff": abs(ref - teacher_point["roc_auc"])}

    out = {
        "meta": {
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "stage": "A",
            "experiment": "E1 compression-loss gate (readable substitute)",
            "metrics_version": evaluation.METRICS_VERSION,
            "seeds": {"model": SEED, "bootstrap": BOOTSTRAP_SEED, "fold": SEED},
            "splits_used": ["train"],
            "oot_reads_stage_a": 0,
            "test_reads_stage_a": 0,
            "n": int(len(y)), "n_pos": int(y.sum()),
            "protocol": (
                "fold-clean distillation: for each of the 2 train OOF folds, teacher T_f "
                "is fit on train\\f; student (label-stub additive model) is fit on train\\f "
                "with soft target = T_f in-sample probability on train\\f; evaluated on held-out "
                "fold f. Student OOF scores pooled across folds."),
            "teacher": "W1 B2b XGB (B0 structural + Top-200 train host bag, frozen params)",
            "student": "F(u)=b+sum_k w_k*1[hit_k(u)], pure stubs, Newton/IRLS logistic, "
                       f"L2 lambda={L2}, no interactions, no structural features",
            "candidate_dictionary": {
                "seed_labels": 15, "host_presence_labels": 100, "total": len(names),
                "seed_detail": "5 B1 categories x {n_events>=1, >=3, >=10}",
                "host_detail": "top-100 train hosts by user frequency, presence (visited>=1)",
            },
            "counts": list(COUNTS),
            "bootstrap": {"B": common.B_DEFAULT, "seed": BOOTSTRAP_SEED},
        },
        "teacher": {
            "oof_auc_pooled": teacher_point["roc_auc"],
            "oof_ap_pooled": teacher_point["average_precision"],
            "oof_recall_at_5pct": teacher_point["recall_at_5pct"],
            "in_sample_auc_pooled": teacher_in_point["roc_auc"],
            "per_fold": per_fold_teacher,
            "baseline_crosscheck": base_xcheck,
        },
        "curve": curve,
        "selected_labels": selected_order,
        "selected_weights": selected_weights,
        "diagnostics": {
            "spearman_student40_vs_teacher_oof": rho_teacher_student,
            "candidate_meta_summary": {
                "n_seed": sum(1 for m in cand_meta if m["family"] == "seed"),
                "n_host": sum(1 for m in cand_meta if m["family"] == "host"),
                "n_hit_min": min(m["n_hit"] for m in cand_meta),
                "n_hit_max": max(m["n_hit"] for m in cand_meta),
            },
            "candidate_meta": cand_meta,
        },
        "tier_at_40": tier,
        "honesty_note": (
            "The method §6.3 tiers (<=0.005 success / 0.005-0.02 partial / >0.02 fail) are "
            "illustrative target lines, not hard thresholds. CRITICAL: the B2b teacher's train "
            "OOF AUC is near random (0.5500, unseen users); a small OOF gap is therefore a "
            "degenerate pass and does NOT by itself establish a useful readable substitute. "
            "The in-sample teacher-fidelity gap (teacher ~1.0 vs student) is the informative "
            "diagnostic about whether 40 additive stubs can represent the teacher's function."),
        "runtime_seconds": None,
    }
    out["meta"]["runtime_seconds"] = round(time.time() - t0, 1)

    path = common.RESULTS_DIR / "gates_compression.json"
    common.write_json(path, out)
    log(f"wrote {path} ({out['meta']['runtime_seconds']}s)")
    log(f"teacher OOF AUC={teacher_point['roc_auc']:.4f} (baseline check {base_xcheck})")
    for row in curve:
        log(f"  m={row['m_labels']:2d}: student OOF {row['student_oof_auc']:.4f} "
            f"gap {row['gap_teacher_minus_student']:+.4f} "
            f"| in-sample student {row['student_in_sample_auc_pooled']:.4f} "
            f"vs teacher {row['teacher_in_sample_auc_pooled']:.4f}")
    log(f"tier at 40 labels: {tier['tier']} (gap {tier['gap']:+.4f})")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="E1 compression-loss gate (train-only)")
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    run(rebuild=args.rebuild)


if __name__ == "__main__":
    main()

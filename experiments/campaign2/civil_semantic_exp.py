"""Civil Comments semantic predicates v1 (C3', Round 4): residual-stage increment, ablations,
same-budget lexical control and placebos.  train200k -> dedup validation; test is never read.

Base = C2's frozen `B_charword_sgd` (val probabilities cached by C2; train base_margin = 3-fold OOF,
C2' file when present, otherwise the C3' fallback in `civil_semantic_base.py`).  Residual stage /
evaluation = C4's `curlie_harness.ResidualStage` and `agentxgb.evaluation` (multilabel v2).

Blocks (every residual block has the same column budget = len(SEMANTIC_COLUMNS) = 59 unless noted):
  resid_A           a-priori semantic block (all 59 predicates; nothing selected by label statistics)
  resid_A_frames    ablation: the 28 frame / composition / context columns only
  resid_A_lexicons  ablation: the 31 lexicon / aggregate columns only
  resid_C_lexical   same-budget lexical control: top-59 word 1-2 gram / char_wb 3-5 gram features by
                    train base-OOF residual gain (same procedure as Curlie v2 block C; provenance = mined)
  resid_struct      non-semantic structural block (8 columns, separate from the semantic budget)
  placebo_shuffled  resid_A with the train rows of the semantic block permuted
  placebo_samesupport  one random lexical feature per semantic column, matched on train support
  A_alone           semantic block WITHOUT the base (no base_margin): readable-surrogate reading

Run: ``.venv/bin/python -m experiments.campaign2.civil_semantic_exp``
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from agentxgb import BOOTSTRAP_SEED, evaluation as ev  # noqa: E402
from experiments.campaign2 import civil_baselines as base  # noqa: E402
from experiments.campaign2 import civil_semantic as cs  # noqa: E402
from experiments.campaign2 import civil_semantic_base as sb  # noqa: E402
from experiments.campaign2 import curlie_harness as H  # noqa: E402

DIR = base.DIR
OUT = ROOT / "results" / "campaign2" / "civil_semantic_v1.json"
LOG = ROOT / "results" / "campaign2" / "civil_semantic_v1.log"
PRED_MD = ROOT / "results" / "campaign2" / "civil_semantic_v1_predicates.md"
TARGETS, PRIMARY, TARGET_IDX = sb.TARGETS, sb.PRIMARY, sb.TARGET_IDX
N_MIN, LAM, W_MAX, JACC = 30, 1.0, 3.0, 0.8
BUDGET = len(cs.SEMANTIC_COLUMNS)
B = 2000
N_JOBS = 6
RESID_CONFIG = {"n_estimators": 200}


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


# ------------------------------------------------------------------ features
def cached_features(tag: str, texts, n_jobs: int = N_JOBS) -> pd.DataFrame:
    h = cs.module_hash()[:12]
    path = DIR / f"c3_semantic_{tag}_{h}.npy"
    if path.exists():
        X = np.load(path)
        if X.shape == (len(texts), BUDGET):
            return pd.DataFrame(X, columns=cs.SEMANTIC_COLUMNS)
    t0 = time.time()
    F = cs.semantic_features(texts, n_jobs=n_jobs)
    np.save(path, F.to_numpy(np.float32))
    log(f"semantic features {tag}: {F.shape} in {time.time() - t0:.1f}s")
    return F


def gains(M: sp.csr_matrix, g: np.ndarray, h: np.ndarray):
    G = np.asarray(M.T @ g, dtype=np.float64)
    Hh = np.asarray(M.T @ h, dtype=np.float64)
    n = np.asarray(M.sum(0)).ravel()
    score = 0.5 * G ** 2 / (Hh + LAM)
    w = G / (Hh + LAM)
    return G, Hh, n, score, w


def select(M: sp.csr_matrix, G, Hh, n, score, w, budget: int):
    """Top-`budget` columns by per-class residual gain, de-duplicated by hit-set Jaccard (Curlie v2)."""
    cand: list[tuple[float, int, int]] = []
    for c in range(score.shape[1]):
        ok = (n >= N_MIN) & (np.abs(w[:, c]) <= W_MAX)
        idx = np.flatnonzero(ok)
        order = idx[np.argsort(-score[idx, c])][:150]
        cand += [(float(score[i, c]), c, int(i)) for i in order]
    cand.sort(reverse=True)
    pool = sorted({i for _, _, i in cand})
    Mp = M[:, pool].astype(np.float32)
    inter = (Mp.T @ Mp).toarray()
    nn = np.asarray(Mp.sum(0)).ravel()
    pos = {i: k for k, i in enumerate(pool)}
    chosen: list[tuple[float, int, int]] = []
    for sc, c, i in cand:
        k = pos[i]
        dup = False
        for _, _, j in chosen:
            kj = pos[j]
            jac = inter[k, kj] / max(nn[k] + nn[kj] - inter[k, kj], 1.0)
            if jac >= JACC:
                dup = True
                break
        if not dup:
            chosen.append((sc, c, i))
        if len(chosen) >= budget:
            break
    return chosen


# ------------------------------------------------------------------ evaluation
def _pick(d: dict, m: str) -> dict:
    return {k: d[k][m] for k in ("delta", "ci_low", "ci_high", "se", "mde80", "p_two_sided")}


def _compare(job):
    name, y4, pa, pb = job
    t0 = time.time()
    da = ev.paired_delta_multilabel(y4, pa[:, :4], pb[:, :4], metrics=["mAP", "macro_f1"],
                                    labels=PRIMARY, B=B, seed=BOOTSTRAP_SEED)
    dt = ev.paired_delta_multilabel(y4[:, [0]], pa[:, [0]], pb[:, [0]], metrics=["mAP"],
                                    labels=["toxicity"], B=B, seed=BOOTSTRAP_SEED)
    return name, {
        "tox_ap": _pick(dt, "mAP"), "macro_ap4": _pick(da, "mAP"), "macro_f1": _pick(da, "macro_f1"),
        "per_task_f1_delta": da["per_class_f1_delta"],
        "per_task_f1_ci_low": da["per_class_f1_ci_low"],
        "per_task_f1_ci_high": da["per_class_f1_ci_high"],
        "thresholds_a": da["thresholds_a"], "thresholds_b": da["thresholds_b"],
        "runtime_s": round(time.time() - t0, 1),
    }


def write_predicate_table(stats: list[dict]) -> None:
    """Markdown table of every predicate: id, targets, definition, matcher, train support / precision."""
    def esc(x: str) -> str:
        return str(x).replace("|", "\\|")

    lines = ["| id | target (direction) | kind | definition | matcher | train support | precision on first target (train) | lift |",
             "|---|---|---|---|---|---:|---:|---:|"]
    for meta, st in zip(cs.PREDICATE_META, stats):
        tg = ", ".join(f"{k} ({'+' if d > 0 else '-'})" for k, d in meta["targets"].items())
        first = next(iter(meta["targets"]))
        t = st["targets"].get(first, {})
        prec = f"{t.get('precision'):.4f}" if t.get("precision") is not None else "—"
        lift = f"{t.get('lift'):.2f}" if t.get("lift") is not None else "—"
        lines.append(f"| `{meta['id']}` | {tg} | {meta['kind']} | {esc(meta['definition'])} | {esc(meta['matcher'])} | "
                     f"{st['support']} | {prec} | {lift} |")
    PRED_MD.write_text("\n".join(lines) + "\n")


def main() -> None:
    t_all = time.time()
    LOG.write_text("")
    # -------------------------------------------------------------- data
    tr = pd.read_parquet(DIR / "train200k.parquet", columns=["text", *[f"y_{c}" for c in TARGETS]])
    va = pd.read_parquet(DIR / "validation_dedup.parquet", columns=["text", *[f"y_{c}" for c in TARGETS]])
    tr_text, va_text = tr["text"].astype(str).to_numpy(), va["text"].astype(str).to_numpy()
    y_tr = tr[[f"y_{c}" for c in TARGETS]].to_numpy(np.int8)
    y_va = va[[f"y_{c}" for c in TARGETS]].to_numpy(np.int8)
    y4 = np.ascontiguousarray(y_va[:, :4])
    del tr, va
    n_tr, n_va = len(tr_text), len(va_text)
    log(f"train {n_tr} val {n_va}; targets {TARGETS}; positives train {y_tr.sum(0).tolist()} val {y_va.sum(0).tolist()}")

    val_prob = np.load(DIR / "val_prob_charword_sgd.npy")[:, TARGET_IDX].astype(np.float64)
    val_logits = H.prob_to_logit(val_prob)
    official = DIR / "train200k_oof_prob_charword_sgd.npy"
    if official.exists():
        oof_prob = np.load(official)[:, TARGET_IDX].astype(np.float64)
        oof_source = "C2' civil_oof.py: train200k_oof_prob_charword_sgd.npy (3-fold)"
        if (DIR / "train200k_rowkey.npy").exists():
            rk = np.load(DIR / "train200k_rowkey.npy")
            assert np.array_equal(rk, np.arange(n_tr)), "C2' rowkey is not the physical row order"
    else:
        oof_prob = np.load(sb.OUT).astype(np.float64)
        oof_source = "C3' fallback civil_semantic_base.py (C2' OOF file not on disk at run time)"
    oof_logits = H.prob_to_logit(oof_prob)
    p_oof = H.logit_to_prob(oof_logits)
    log(f"base OOF source: {oof_source}; train OOF AP {dict(zip(TARGETS, np.round([average_precision_score(y_tr[:, j], p_oof[:, j]) for j in range(5)], 4).tolist()))}")

    # -------------------------------------------------------------- semantic block
    F_tr = cached_features("train", tr_text)
    F_va = cached_features("val", va_text)
    X_tr, X_va = F_tr.to_numpy(np.float32), F_va.to_numpy(np.float32)
    stats = cs.predicate_stats(F_tr, y_tr, TARGETS)
    sup = {s["id"]: s["support"] for s in stats}
    log(f"semantic block: {X_tr.shape[1]} columns; train support min {min(sup.values())} / median {int(np.median(list(sup.values())))} / max {max(sup.values())}; "
        f"columns with zero train support: {[k for k, v in sup.items() if v == 0]}")

    # -------------------------------------------------------------- predicate table (aggregate only)
    write_predicate_table(stats)

    # -------------------------------------------------------------- lexical control (mined, same budget)
    t0 = time.time()
    wv = CountVectorizer(analyzer="word", ngram_range=(1, 2), min_df=N_MIN, binary=True,
                         token_pattern=r"(?u)\b\w+\b", strip_accents="unicode", dtype=np.float32)
    Xw_tr, Xw_va = wv.fit_transform(tr_text), wv.transform(va_text)
    cv = CountVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=100, binary=True,
                         strip_accents="unicode", dtype=np.float32)
    Xc_tr, Xc_va = cv.fit_transform(tr_text), cv.transform(va_text)
    vocab = list(wv.get_feature_names_out()) + [f"char:{f}" for f in cv.get_feature_names_out()]
    M_tr = sp.hstack([Xw_tr, Xc_tr], format="csr")
    M_va = sp.hstack([Xw_va, Xc_va], format="csr")
    n_cand = M_tr.shape[1]
    del Xw_tr, Xc_tr, Xw_va, Xc_va
    g = (p_oof - y_tr).astype(np.float32)
    h = (p_oof * (1 - p_oof)).astype(np.float32)
    G, Hh, n_sup, score, w = gains(M_tr, g, h)
    chosen = select(M_tr, G, Hh, n_sup, score, w, BUDGET)
    lex_cols = [i for _, _, i in chosen]
    C_tr = M_tr[:, lex_cols].toarray().astype(np.float32)
    C_va = M_va[:, lex_cols].toarray().astype(np.float32)
    lex_meta = [{"gloss": vocab[i], "target": TARGETS[c], "score": round(float(sc), 3), "support_train": int(n_sup[i])}
                for sc, c, i in chosen]
    log(f"lexical control: {n_cand} candidates (word 1-2g df>=30 + char_wb 3-5g df>=100) -> {len(lex_cols)} columns in {time.time() - t0:.1f}s; "
        f"top: {[m['gloss'] for m in lex_meta[:8]]}")

    # same-support random control: one random lexical candidate per semantic column
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sup_arr = np.asarray((X_tr > 0).sum(0)).ravel()
    used: set[int] = set()
    rand_cols = []
    for j in range(BUDGET):
        s = float(sup_arr[j])
        idx = np.flatnonzero((n_sup >= 0.8 * s) & (n_sup <= 1.25 * s))
        if idx.size == 0:
            idx = np.array([int(np.argmin(np.abs(n_sup - s)))])
        free = np.array([i for i in idx if i not in used])
        pick = int(rng.choice(free if free.size else idx))
        used.add(pick)
        rand_cols.append(pick)
    R_tr = M_tr[:, rand_cols].toarray().astype(np.float32)
    R_va = M_va[:, rand_cols].toarray().astype(np.float32)
    rand_meta = [{"semantic_col": cs.SEMANTIC_COLUMNS[j], "gloss": vocab[i], "support_train": int(n_sup[i]),
                  "semantic_support_train": int(sup_arr[j])} for j, i in enumerate(rand_cols)]
    del M_tr, M_va
    perm = np.random.default_rng(BOOTSTRAP_SEED + 1).permutation(n_tr)
    S_tr = cs.structural_features(tr_text).to_numpy(np.float32)
    S_va = cs.structural_features(va_text).to_numpy(np.float32)
    log(f"controls built: same-support random {len(rand_cols)} cols; shuffled permutation; struct {S_tr.shape[1]} cols")

    # -------------------------------------------------------------- residual stage
    def resid(Xtr: np.ndarray, Xva: np.ndarray, names: list[str], base_tr=oof_logits, base_va=val_logits):
        t0 = time.time()
        stage = H.ResidualStage(dict(RESID_CONFIG))
        stage.fit(pd.DataFrame(Xtr, columns=names), y_tr, base_tr)
        _, prob = stage.predict_components(pd.DataFrame(Xva, columns=names), base_va)
        return prob.astype(np.float64), round(time.time() - t0, 1)

    sem, fram, lexc = cs.SEMANTIC_COLUMNS, cs.FRAME_COLUMNS, cs.LEXICON_COLUMNS
    blocks = {
        "resid_A": (X_tr, X_va, sem),
        "resid_A_frames": (X_tr[:, [sem.index(c) for c in fram]], X_va[:, [sem.index(c) for c in fram]], fram),
        "resid_A_lexicons": (X_tr[:, [sem.index(c) for c in lexc]], X_va[:, [sem.index(c) for c in lexc]], lexc),
        "resid_C_lexical": (C_tr, C_va, [f"lex::{k}" for k in range(len(lex_cols))]),
        "resid_struct": (S_tr, S_va, cs.STRUCT_COLUMNS),
        "placebo_shuffled": (X_tr[perm], X_va, sem),
        "placebo_samesupport": (R_tr, R_va, [f"rand::{k}" for k in range(len(rand_cols))]),
        "A_alone": (X_tr, X_va, sem),
    }
    probs: dict[str, np.ndarray] = {"base": val_prob}
    fit_s: dict[str, float] = {}
    for name, (Xtr, Xva, names) in blocks.items():
        if name == "A_alone":
            prob, secs = resid(Xtr, Xva, names, np.zeros_like(oof_logits), np.zeros_like(val_logits))
        else:
            prob, secs = resid(Xtr, Xva, names)
        probs[name] = prob
        fit_s[name] = secs
        log(f"{name}: {len(names)} cols fitted in {secs}s")

    # -------------------------------------------------------------- metrics
    def evaluate(prob: np.ndarray) -> dict:
        th = ev.select_thresholds_multilabel(y4, prob[:, :4])
        res = ev.evaluate_multilabel(y4, prob[:, :4], thresholds=th, labels=PRIMARY)
        return {
            "tox_ap": float(res["per_class_ap"]["toxicity"]),
            "macro_ap4": float(res["metrics"]["mAP"]),
            "macro_f1": float(res["metrics"]["macro_f1"]),
            "macro_auc4": float(res["metrics"]["macro_auc"]),
            "macro_f1_at_0.5": float(ev.evaluate_multilabel(y4, prob[:, :4], thresholds=np.full(4, 0.5), labels=PRIMARY)["metrics"]["macro_f1"]),
            "thresholds": th.tolist(),
            "per_task_ap": res["per_class_ap"], "per_task_f1": res["per_class_f1"],
            "threat_ap_descriptive": float(average_precision_score(y_va[:, 4], prob[:, 4])),
        }

    models = {}
    for name, prob in probs.items():
        models[name] = evaluate(prob)
        if name in fit_s:
            models[name]["fit_s"] = fit_s[name]
        m = models[name]
        log(f"{name}: tox AP {m['tox_ap']:.4f} | macro-AP4 {m['macro_ap4']:.4f} | macro-F1 {m['macro_f1']:.4f} | threat AP {m['threat_ap_descriptive']:.4f}")
    np.save(DIR / "c3_semantic_v1_val_prob_resid_A.npy", probs["resid_A"].astype(np.float32))
    np.save(DIR / "c3_semantic_v1_val_prob_resid_C.npy", probs["resid_C_lexical"].astype(np.float32))

    # -------------------------------------------------------------- paired bootstrap deltas (shared resamples)
    pairs = [
        ("resid_A - base", "resid_A", "base"),
        ("resid_C_lexical - base", "resid_C_lexical", "base"),
        ("resid_A - resid_C_lexical (semantic vs same-budget lexical)", "resid_A", "resid_C_lexical"),
        ("resid_A_frames - base", "resid_A_frames", "base"),
        ("resid_A_lexicons - base", "resid_A_lexicons", "base"),
        ("resid_A_frames - resid_A_lexicons", "resid_A_frames", "resid_A_lexicons"),
        ("resid_A - resid_A_frames", "resid_A", "resid_A_frames"),
        ("resid_A - resid_A_lexicons", "resid_A", "resid_A_lexicons"),
        ("resid_struct - base", "resid_struct", "base"),
        ("resid_A - resid_struct", "resid_A", "resid_struct"),
        ("placebo_shuffled - base", "placebo_shuffled", "base"),
        ("placebo_samesupport - base", "placebo_samesupport", "base"),
        ("resid_A - placebo_samesupport", "resid_A", "placebo_samesupport"),
        ("A_alone - base", "A_alone", "base"),
    ]
    t0 = time.time()
    jobs = [(nm, y4, probs[a], probs[b]) for nm, a, b in pairs]
    deltas: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=N_JOBS) as ex:
        for nm, d in ex.map(_compare, jobs):
            deltas[nm] = d
            log(f"Δ {nm}: tox AP {d['tox_ap']['delta']:+.4f} [{d['tox_ap']['ci_low']:+.4f},{d['tox_ap']['ci_high']:+.4f}] MDE80 {d['tox_ap']['mde80']:.4f} | "
                f"macro-AP4 {d['macro_ap4']['delta']:+.4f} [{d['macro_ap4']['ci_low']:+.4f},{d['macro_ap4']['ci_high']:+.4f}] | "
                f"macro-F1 {d['macro_f1']['delta']:+.4f} [{d['macro_f1']['ci_low']:+.4f},{d['macro_f1']['ci_high']:+.4f}]")
    log(f"paired bootstrap ({len(pairs)} comparisons, B={B}) in {time.time() - t0:.1f}s")

    # -------------------------------------------------------------- results
    results = {
        "schema": "campaign2.civil.semantic_v1.v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "semantic_module": {"version": cs.VERSION, "module_hash": cs.module_hash(), "n_cols": BUDGET,
                            "n_frame": len(fram), "n_lexicon": len(lexc), "anchor_self_test": cs.self_test()},
        "data": {"train_rows": n_tr, "val_rows": n_va, "targets": TARGETS, "primary": PRIMARY,
                 "train_positives": dict(zip(TARGETS, y_tr.sum(0).tolist())),
                 "val_positives": dict(zip(TARGETS, y_va.sum(0).tolist())),
                 "test_read": False, "test_downloaded": False},
        "base": {"id": "B_charword_sgd", "val_prob_source": "C2 cached val_prob_charword_sgd.npy",
                 "train_oof_source": oof_source,
                 "train_oof_ap": dict(zip(TARGETS, [round(float(average_precision_score(y_tr[:, j], p_oof[:, j])), 6) for j in range(5)]))},
        "residual_stage": {"harness": "curlie_harness.ResidualStage", "config": {**H.RESIDUAL_DEFAULTS, **RESID_CONFIG},
                           "base_margin": "logit(3-fold OOF) on train; logit(C2 full-train base prob) on val"},
        "evaluation": {"harness": "agentxgb.evaluation multilabel v2", "B": B, "seed": BOOTSTRAP_SEED,
                       "primary_metric": "toxicity PR-AUC (AP)", "threshold_policy": "per-task val F1 max over 0.05..0.95"},
        "models": models,
        "deltas": deltas,
        "predicate_stats_train": stats,
        "lexical_control": {"provenance": "mined (train OOF residual gain; selection bias in its favour)",
                            "candidate_space": "word 1-2 gram (df>=30) + char_wb 3-5 gram (df>=100), binary presence",
                            "n_candidates": int(n_cand), "procedure": f"gain 0.5*G^2/(H+{LAM}), |w|<={W_MAX}, Jaccard<{JACC} dedup, top-{BUDGET}",
                            "features": lex_meta},
        "placebo_samesupport": {"provenance": "random lexical candidate per semantic column, train support within [0.8x, 1.25x]",
                                "features": rand_meta},
        "runtime_s": round(time.time() - t_all, 1),
    }
    OUT.write_text(json.dumps(results, indent=1, ensure_ascii=False, default=float))
    log(f"wrote {OUT} in {results['runtime_s']}s")


if __name__ == "__main__":
    main()

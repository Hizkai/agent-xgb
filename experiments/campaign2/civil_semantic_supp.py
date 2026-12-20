"""Civil Comments semantic v1 — P3/P4 support (C3', Round 4 supplement).  train200k -> dedup val; test is never read.

1. Nested lexical selection: the same-budget lexical control's vocabulary AND top-N are chosen inside
   each outer fold (inner rows only: vectorizers, residual gains, selection, residual fit), so no part
   of the selection sees the held rows or val.  The a-priori semantic block is run through the
   identical fold scheme (same inner rows, same averaging) for an apples-to-apples comparison.
   Outer folds = the 3 folds of C2' OOF (StratifiedKFold(3, shuffle, random_state=42) on y_toxicity).
   Readouts: nested OOF on train (outer estimate) and val (mean of the 3 fold models' logits).
2. Same-support random control: 10 draws (one random lexical candidate per semantic column, train
   support within [0.8x, 1.25x]); plus 5 row-shuffled placebo draws.  Each: delta vs base and
   semantic - placebo on val, paired bootstrap CI (toxicity AP).
3. Seeds {42,43,44} of the semantic block and of the lexical control (full-train v1 procedure).

Run: ``.venv/bin/python -m experiments.campaign2.civil_semantic_supp``
"""

from __future__ import annotations

import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import expit
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from agentxgb import BOOTSTRAP_SEED, evaluation as ev  # noqa: E402
from experiments.campaign2 import civil_baselines as base  # noqa: E402
from experiments.campaign2 import civil_semantic as cs  # noqa: E402
from experiments.campaign2 import civil_semantic_exp as ex  # noqa: E402
from experiments.campaign2 import curlie_harness as H  # noqa: E402

DIR = base.DIR
OUT = ROOT / "results" / "campaign2" / "civil_semantic_v1_supp.json"
LOG = ROOT / "results" / "campaign2" / "civil_semantic_v1_supp.log"
TARGETS, PRIMARY, TARGET_IDX = ex.TARGETS, ex.PRIMARY, ex.TARGET_IDX
BUDGET = len(cs.SEMANTIC_COLUMNS)
N_MIN, CHAR_MIN_DF = 30, 100
B = 2000
N_JOBS = 8
SEEDS = [42, 43, 44]
SS_SEEDS = list(range(1, 11))
SH_SEEDS = list(range(1, 6))
V1_SS_SEED, V1_SH_SEED = BOOTSTRAP_SEED, BOOTSTRAP_SEED + 1


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def word_vec() -> CountVectorizer:
    return CountVectorizer(analyzer="word", ngram_range=(1, 2), min_df=N_MIN, binary=True,
                           token_pattern=r"(?u)\b\w+\b", strip_accents="unicode", dtype=np.float32)


def char_vec() -> CountVectorizer:
    return CountVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=CHAR_MIN_DF, binary=True,
                           strip_accents="unicode", dtype=np.float32)


def lex_matrices(fit_text, *others):
    wv, cv = word_vec(), char_vec()
    wf = wv.fit_transform(fit_text)
    cf = cv.fit_transform(fit_text)
    vocab = list(wv.get_feature_names_out()) + [f"char:{f}" for f in cv.get_feature_names_out()]
    Mf = sp.hstack([wf, cf], format="csr")          # column order = vocab order (word, then char)
    del cf, wf
    Ms = []
    for t in others:
        w, c = wv.transform(t), cv.transform(t)
        Ms.append(sp.hstack([w, c], format="csr"))
        del w, c
    return vocab, Mf, Ms


def resid_fit_predict(Xf, yf, base_f, Xs, bases, names, seed: int):
    stage = H.ResidualStage({"n_estimators": 200, "seed": int(seed)})
    stage.fit(pd.DataFrame(Xf, columns=names), yf, base_f)
    return [stage.predict_components(pd.DataFrame(X, columns=names), b)[0] for X, b in zip(Xs, bases)]


# ------------------------------------------------------------------ nested fold worker
_S: dict = {}


def _init_shared(d: dict) -> None:
    _S.update(d)


def _nested_fold(job):
    k, fit, held = job
    S = _S
    t0 = time.time()
    vocab, Mf, (Mh, Mv) = lex_matrices(S["text"][fit], S["text"][held], S["val_text"])
    n_cand = Mf.shape[1]
    p = expit(S["oof_logits"][fit])
    g = (p - S["y"][fit]).astype(np.float32)
    h = (p * (1 - p)).astype(np.float32)
    G, Hh, n, score, w = ex.gains(Mf, g, h)
    chosen = ex.select(Mf, G, Hh, n, score, w, BUDGET)
    cols = [i for _, _, i in chosen]
    Xf, Xh, Xv = (M[:, cols].toarray().astype(np.float32) for M in (Mf, Mh, Mv))
    del Mf, Mh, Mv
    names = [f"lex::{j}" for j in range(len(cols))]
    lh, lv = resid_fit_predict(Xf, S["y"][fit], S["oof_logits"][fit], [Xh, Xv],
                               [S["oof_logits"][held], S["val_logits"]], names, 42)
    sem = cs.SEMANTIC_COLUMNS
    sh, sv = resid_fit_predict(S["F_tr"][fit], S["y"][fit], S["oof_logits"][fit],
                               [S["F_tr"][held], S["F_va"]], [S["oof_logits"][held], S["val_logits"]], sem, 42)
    return k, held, lh, lv, sh, sv, [vocab[i] for _, _, i in chosen], int(n_cand), round(time.time() - t0, 1)


# ------------------------------------------------------------------ bootstrap workers
def _pick(d: dict, m: str) -> dict:
    return {k: d[k][m] for k in ("delta", "ci_low", "ci_high", "se", "mde80", "p_two_sided")}


def _compare(job):
    name, y4, pa, pb, full = job
    t0 = time.time()
    dt = ev.paired_delta_multilabel(y4[:, [0]], pa[:, [0]], pb[:, [0]], metrics=["mAP"],
                                    labels=["toxicity"], B=B, seed=BOOTSTRAP_SEED)
    out = {"tox_ap": _pick(dt, "mAP")}
    if full:
        da = ev.paired_delta_multilabel(y4, pa[:, :4], pb[:, :4], metrics=["mAP", "macro_f1"],
                                        labels=PRIMARY, B=B, seed=BOOTSTRAP_SEED)
        out["macro_ap4"] = _pick(da, "mAP")
        out["macro_f1"] = _pick(da, "macro_f1")
        out["per_task_f1_delta"] = da["per_class_f1_delta"]
    out["runtime_s"] = round(time.time() - t0, 1)
    return name, out


def parse_log_deltas(text: str) -> dict:
    """Recover the paired-bootstrap deltas from a previous run's log (point + percentile CI only).

    Used by ``--reuse-log`` when a run computed every comparison but failed before writing the JSON:
    the fits are recomputed, the bootstrap is not.  SE / MDE80 / p were not logged; MDE80 is
    approximated from the CI width (2.8 * (hi - lo) / 3.92) and flagged as such.
    """
    pat = re.compile(r"Δ (?P<name>.+?): tox AP (?P<d>[+-]\d+\.\d+) \[(?P<lo>[+-]\d+\.\d+),(?P<hi>[+-]\d+\.\d+)\]"
                     r"(?: \| macro-AP4 (?P<d2>[+-]\d+\.\d+) \[(?P<lo2>[+-]\d+\.\d+),(?P<hi2>[+-]\d+\.\d+)\]"
                     r" \| macro-F1 (?P<d3>[+-]\d+\.\d+) \[(?P<lo3>[+-]\d+\.\d+),(?P<hi3>[+-]\d+\.\d+)\])?")

    def entry(d, lo, hi):
        d, lo, hi = float(d), float(lo), float(hi)
        return {"delta": d, "ci_low": lo, "ci_high": hi, "se": None, "mde80": None, "p_two_sided": None,
                "mde80_approx_from_ci": round(2.8 * (hi - lo) / 3.92, 6), "source": "log"}

    out = {}
    for m in pat.finditer(text):
        rec = {"tox_ap": entry(m["d"], m["lo"], m["hi"])}
        if m["d2"]:
            rec["macro_ap4"] = entry(m["d2"], m["lo2"], m["hi2"])
            rec["macro_f1"] = entry(m["d3"], m["lo3"], m["hi3"])
        out[m["name"]] = rec
    return out


def evaluate(prob: np.ndarray, y: np.ndarray) -> dict:
    y4 = np.ascontiguousarray(y[:, :4])
    th = ev.select_thresholds_multilabel(y4, prob[:, :4])
    res = ev.evaluate_multilabel(y4, prob[:, :4], thresholds=th, labels=PRIMARY)
    return {"tox_ap": float(res["per_class_ap"]["toxicity"]), "macro_ap4": float(res["metrics"]["mAP"]),
            "macro_f1": float(res["metrics"]["macro_f1"]), "per_task_ap": res["per_class_ap"],
            "threat_ap_descriptive": float(average_precision_score(y[:, 4], prob[:, 4]))}


def main() -> None:
    t_all = time.time()
    reuse = "--reuse-log" in sys.argv
    old_log = LOG.read_text() if LOG.exists() else ""
    log_deltas = parse_log_deltas(old_log) if reuse else {}
    if reuse:
        LOG.write_text(old_log + f"\n# --- rerun --reuse-log {time.strftime('%H:%M:%S')}: fits recomputed, "
                                 "deltas parsed from the log above (bootstrap skipped) ---\n")
    else:
        LOG.write_text("")
    tr = pd.read_parquet(DIR / "train200k.parquet", columns=["text", *[f"y_{c}" for c in TARGETS]])
    va = pd.read_parquet(DIR / "validation_dedup.parquet", columns=["text", *[f"y_{c}" for c in TARGETS]])
    tr_text, va_text = tr["text"].astype(str).to_numpy(), va["text"].astype(str).to_numpy()
    y_tr = tr[[f"y_{c}" for c in TARGETS]].to_numpy(np.int8)
    y_va = va[[f"y_{c}" for c in TARGETS]].to_numpy(np.int8)
    y4 = np.ascontiguousarray(y_va[:, :4])
    y4_tr = np.ascontiguousarray(y_tr[:, :4])
    del tr, va
    n_tr, n_va = len(tr_text), len(va_text)
    val_prob = np.load(DIR / "val_prob_charword_sgd.npy")[:, TARGET_IDX].astype(np.float64)
    val_logits = H.prob_to_logit(val_prob)
    oof_logits = H.prob_to_logit(np.load(DIR / "train200k_oof_prob_charword_sgd.npy")[:, TARGET_IDX].astype(np.float64))
    oof_prob = H.logit_to_prob(oof_logits)
    h = cs.module_hash()[:12]
    F_tr = np.load(DIR / f"c3_semantic_train_{h}.npy")
    F_va = np.load(DIR / f"c3_semantic_val_{h}.npy")
    assert F_tr.shape == (n_tr, BUDGET) and F_va.shape == (n_va, BUDGET), "semantic cache does not match module hash"
    log(f"train {n_tr} val {n_va}; semantic module {cs.module_hash()[:16]}")

    # ================================================================ 1. nested fold-local selection
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=base.SEED)
    jobs = [(k, fit, held) for k, (fit, held) in enumerate(cv.split(np.arange(n_tr), y_tr[:, 0]))]
    shared = {"text": tr_text, "val_text": va_text, "y": y_tr, "oof_logits": oof_logits, "val_logits": val_logits,
              "F_tr": F_tr, "F_va": F_va}
    lex_oof = np.zeros((n_tr, 5))
    sem_oof = np.zeros((n_tr, 5))
    lex_val_l, sem_val_l = [], []
    folds = [None] * 3
    with ProcessPoolExecutor(max_workers=3, initializer=_init_shared, initargs=(shared,)) as pool:
        for k, held, lh, lv, sh, sv, feats, n_cand, secs in pool.map(_nested_fold, jobs):
            lex_oof[held], sem_oof[held] = lh, sh
            lex_val_l.append(lv)
            sem_val_l.append(sv)
            folds[k] = {"fold": k + 1, "fit_rows": int(len(jobs[k][1])), "held_rows": int(len(held)),
                        "n_candidates": n_cand, "selected": feats, "runtime_s": secs}
            log(f"nested fold {k + 1}: {n_cand} candidates -> {len(feats)} fold-local lexical columns in {secs}s")
    del shared
    lex_val = H.logit_to_prob(np.mean(lex_val_l, axis=0))
    sem_val = H.logit_to_prob(np.mean(sem_val_l, axis=0))
    lex_oof_p, sem_oof_p = H.logit_to_prob(lex_oof), H.logit_to_prob(sem_oof)
    v1 = json.loads((ROOT / "results" / "campaign2" / "civil_semantic_v1.json").read_text())
    full_top = {f["gloss"] for f in v1["lexical_control"]["features"]}
    for f in folds:
        f["overlap_with_full_train_top59"] = len(set(f["selected"]) & full_top)
    log(f"nested: overlap of fold-local top-59 with full-train top-59: {[f['overlap_with_full_train_top59'] for f in folds]}")

    # ================================================================ 2. full-train lexical block (seeds, same-support)
    t0 = time.time()
    vocab, M_tr, (M_va,) = lex_matrices(tr_text, va_text)
    p = oof_prob
    G, Hh, n_sup, score, w = ex.gains(M_tr, (p - y_tr).astype(np.float32), (p * (1 - p)).astype(np.float32))
    chosen = ex.select(M_tr, G, Hh, n_sup, score, w, BUDGET)
    cols = [i for _, _, i in chosen]
    assert {vocab[i] for i in cols} == full_top, "full-train lexical selection differs from v1 (non-deterministic?)"
    C_tr, C_va = M_tr[:, cols].toarray().astype(np.float32), M_va[:, cols].toarray().astype(np.float32)
    names = [f"lex::{j}" for j in range(len(cols))]
    probs = {"base": val_prob}
    pA = DIR / "c3_semantic_v1_val_prob_resid_A.npy"
    pC = DIR / "c3_semantic_v1_val_prob_resid_C.npy"
    probs["sem_s42"] = np.load(pA).astype(np.float64) if pA.exists() else \
        H.logit_to_prob(resid_fit_predict(F_tr, y_tr, oof_logits, [F_va], [val_logits], cs.SEMANTIC_COLUMNS, 42)[0])
    probs["lex_s42"] = np.load(pC).astype(np.float64) if pC.exists() else \
        H.logit_to_prob(resid_fit_predict(C_tr, y_tr, oof_logits, [C_va], [val_logits], names, 42)[0])
    for s in (43, 44):
        probs[f"sem_s{s}"] = H.logit_to_prob(resid_fit_predict(F_tr, y_tr, oof_logits, [F_va], [val_logits],
                                                               cs.SEMANTIC_COLUMNS, s)[0])
        probs[f"lex_s{s}"] = H.logit_to_prob(resid_fit_predict(C_tr, y_tr, oof_logits, [C_va], [val_logits], names, s)[0])
    log(f"full-train lexical block ({M_tr.shape[1]} candidates) + seeds {SEEDS} fitted in {time.time() - t0:.1f}s")

    # same-support random draws
    t0 = time.time()
    sup_arr = np.asarray((F_tr > 0).sum(0)).ravel()
    placebo_meta = {"same_support": [], "shuffled": []}
    for s in SS_SEEDS:
        rng = np.random.default_rng(s)
        used: set[int] = set()
        rc = []
        for j in range(BUDGET):
            sj = float(sup_arr[j])
            idx = np.flatnonzero((n_sup >= 0.8 * sj) & (n_sup <= 1.25 * sj))
            if idx.size == 0:
                idx = np.array([int(np.argmin(np.abs(n_sup - sj)))])
            free = np.array([i for i in idx if i not in used])
            pick = int(rng.choice(free if free.size else idx))
            used.add(pick)
            rc.append(pick)
        Xtr, Xva = M_tr[:, rc].toarray().astype(np.float32), M_va[:, rc].toarray().astype(np.float32)
        probs[f"ss{s}"] = H.logit_to_prob(resid_fit_predict(Xtr, y_tr, oof_logits, [Xva], [val_logits],
                                                           [f"rand::{j}" for j in range(BUDGET)], 42)[0])
        placebo_meta["same_support"].append({"seed": s, "features": [vocab[i] for i in rc]})
    for s in SH_SEEDS:
        perm = np.random.default_rng(s).permutation(n_tr)
        probs[f"sh{s}"] = H.logit_to_prob(resid_fit_predict(F_tr[perm], y_tr, oof_logits, [F_va], [val_logits],
                                                           cs.SEMANTIC_COLUMNS, 42)[0])
        placebo_meta["shuffled"].append({"seed": s})
    log(f"placebos: {len(SS_SEEDS)} same-support draws + {len(SH_SEEDS)} shuffled draws fitted in {time.time() - t0:.1f}s")
    del M_tr, M_va

    # ================================================================ 3. paired bootstrap
    nested_probs = {"nested_semantic": sem_val, "nested_lexical": lex_val}
    jobs = [
        ("nested_semantic - base (val)", y4, sem_val, val_prob, True),
        ("nested_lexical - base (val)", y4, lex_val, val_prob, True),
        ("nested_semantic - nested_lexical (val)", y4, sem_val, lex_val, True),
        ("nested_semantic_oof - base_oof (train)", y4_tr, sem_oof_p, oof_prob, False),
        ("nested_lexical_oof - base_oof (train)", y4_tr, lex_oof_p, oof_prob, False),
        ("nested_semantic_oof - nested_lexical_oof (train)", y4_tr, sem_oof_p, lex_oof_p, False),
        ("sem_s43 - base", y4, probs["sem_s43"], val_prob, True),
        ("sem_s44 - base", y4, probs["sem_s44"], val_prob, True),
    ]
    for s in SEEDS:
        jobs.append((f"sem_s{s} - lex_s{s}", y4, probs[f"sem_s{s}"], probs[f"lex_s{s}"], False))
        if s != 42:
            jobs.append((f"lex_s{s} - base", y4, probs[f"lex_s{s}"], val_prob, False))
    for s in SS_SEEDS:
        jobs.append((f"ss{s} - base", y4, probs[f"ss{s}"], val_prob, False))
        jobs.append((f"sem_s42 - ss{s}", y4, probs["sem_s42"], probs[f"ss{s}"], False))
    for s in SH_SEEDS:
        jobs.append((f"sh{s} - base", y4, probs[f"sh{s}"], val_prob, False))
        jobs.append((f"sem_s42 - sh{s}", y4, probs["sem_s42"], probs[f"sh{s}"], False))
    t0 = time.time()
    deltas: dict[str, dict] = {}
    missing = [nm for nm, *_ in jobs if nm not in log_deltas]
    if reuse and not missing:
        deltas = {nm: log_deltas[nm] for nm, *_ in jobs}
        log(f"--reuse-log: {len(deltas)} deltas parsed from the previous run log; bootstrap skipped")
    else:
        if reuse:
            log(f"--reuse-log: {len(missing)} comparisons missing from the log -> full bootstrap")
        with ProcessPoolExecutor(max_workers=N_JOBS) as pool:
            for name, d in pool.map(_compare, jobs):
                d["tox_ap"]["source"] = "bootstrap"
                deltas[name] = d
                extra = f" | macro-AP4 {d['macro_ap4']['delta']:+.4f} [{d['macro_ap4']['ci_low']:+.4f},{d['macro_ap4']['ci_high']:+.4f}] | macro-F1 {d['macro_f1']['delta']:+.4f} [{d['macro_f1']['ci_low']:+.4f},{d['macro_f1']['ci_high']:+.4f}]" if "macro_ap4" in d else ""
                log(f"Δ {name}: tox AP {d['tox_ap']['delta']:+.4f} [{d['tox_ap']['ci_low']:+.4f},{d['tox_ap']['ci_high']:+.4f}]{extra}")
        log(f"paired bootstrap ({len(jobs)} comparisons, B={B}) in {time.time() - t0:.1f}s")

    # ================================================================ 4. results
    def D(name):
        return deltas[name]["tox_ap"]["delta"]

    sem_seed_d = {str(s): D(f"sem_s{s} - base") if s != 42 else v1["deltas"]["resid_A - base"]["tox_ap"]["delta"] for s in SEEDS}
    lex_seed_d = {str(s): D(f"lex_s{s} - base") if s != 42 else v1["deltas"]["resid_C_lexical - base"]["tox_ap"]["delta"] for s in SEEDS}
    gap_seed_d = {str(s): D(f"sem_s{s} - lex_s{s}") for s in SEEDS}
    ss_base = [D(f"ss{s} - base") for s in SS_SEEDS] + [v1["deltas"]["placebo_samesupport - base"]["tox_ap"]["delta"]]
    ss_sem = [D(f"sem_s42 - ss{s}") for s in SS_SEEDS] + [v1["deltas"]["resid_A - placebo_samesupport"]["tox_ap"]["delta"]]
    sh_base = [D(f"sh{s} - base") for s in SH_SEEDS] + [v1["deltas"]["placebo_shuffled - base"]["tox_ap"]["delta"]]
    sh_sem = [D(f"sem_s42 - sh{s}") for s in SH_SEEDS]          # v1 has no semantic - shuffled comparison
    results = {
        "schema": "campaign2.civil.semantic_v1.supp.v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "semantic_module_hash": cs.module_hash(),
        "base": {"id": "B_charword_sgd", "train_oof_source": "C2' train200k_oof_prob_charword_sgd.npy (3-fold)",
                 "outer_folds": "StratifiedKFold(3, shuffle, random_state=42) on y_toxicity (same as C2' OOF)"},
        "data": {"train_rows": n_tr, "val_rows": n_va, "test_read": False, "test_downloaded": False},
        "evaluation": {"B": B, "seed": BOOTSTRAP_SEED, "primary_metric": "toxicity PR-AUC (AP)",
                       "bootstrap_source": ("log of the first run (point + percentile CI; SE / MDE80 / p not logged; "
                                            "mde80_approx_from_ci = 2.8 * CI width / 3.92)" if reuse and not missing else "computed in this run")},
        "nested": {
            "procedure": "per outer fold: CountVectorizers (word 1-2g df>=30, char_wb 3-5g df>=100, binary), residual gains, "
                         "top-59 selection and residual fit use the inner rows only; held rows and val are only scored. "
                         "Semantic block: same folds / inner rows / averaging, no selection.",
            "val_prediction": "mean of the 3 fold models' final logits",
            "folds": folds,
            "val_models": {k: evaluate(v, y_va) for k, v in nested_probs.items()},
            "train_oof_models": {"base_oof": evaluate(oof_prob, y_tr), "nested_semantic": evaluate(sem_oof_p, y_tr),
                                 "nested_lexical": evaluate(lex_oof_p, y_tr)},
        },
        "seeds": {
            "semantic": {str(s): evaluate(probs[f"sem_s{s}"], y_va) for s in SEEDS},
            "lexical": {str(s): evaluate(probs[f"lex_s{s}"], y_va) for s in SEEDS},
            "delta_tox_ap_semantic_vs_base": sem_seed_d,
            "delta_tox_ap_lexical_vs_base": lex_seed_d,
            "delta_tox_ap_semantic_minus_lexical": gap_seed_d,
            "p4_semantic": {"n_positive": int(sum(v > 0 for v in sem_seed_d.values())),
                            "mean_delta": float(np.mean(list(sem_seed_d.values())))},
            "p4_semantic_minus_lexical": {"n_positive": int(sum(v > 0 for v in gap_seed_d.values())),
                                          "mean_delta": float(np.mean(list(gap_seed_d.values())))},
        },
        "placebos": {
            "same_support": {"new_draws": placebo_meta["same_support"], "v1_draw_seed": V1_SS_SEED,
                             "delta_vs_base": ss_base, "semantic_minus_placebo": ss_sem},
            "shuffled": {"new_draws": placebo_meta["shuffled"], "v1_draw_seed": V1_SH_SEED,
                         "delta_vs_base": sh_base, "semantic_minus_placebo": sh_sem},
        },
        "deltas": deltas,
        "runtime_s": round(time.time() - t_all, 1),
    }
    OUT.write_text(json.dumps(results, indent=1, ensure_ascii=False, default=float))
    log(f"wrote {OUT} in {results['runtime_s']}s")


if __name__ == "__main__":
    main()

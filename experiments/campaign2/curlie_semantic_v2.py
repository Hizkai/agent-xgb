"""Curlie semantic predicates v2: composition predicates mined on the base residual,
a-priori top-60, a same-budget lexical control, residual stage vs concatenation.

All on train -> val; the test split is never read.  Base = C2's strongest classic
baseline `B_char_lr` (char_wb 2-5 TF-IDF <=50k, min_df=3, sublinear + OvR LR liblinear,
alpha=0.1 == C=10).  Evaluation / residual stage / rule layer = C4's harness
(`experiments.campaign2.curlie_harness`, `agentxgb.evaluation` multi-label v2).

Blocks (each <= 60 columns, selected on TRAIN base-OOF residuals by
gain = 0.5 * G^2 / (H + 1), G = sum(p - y), H = sum(p(1-p)), |w| <= 3, support >= 30,
greedy de-duplication at hit-set Jaccard >= 0.8):
  A  a-priori top-60      : the v1.1 predicate set (115), budget-compliant subset
  B  composition top-60    : token pairs + TLD x token (things an additive char model cannot express)
  C  lexical control top-60: single tokens + within-token char bigrams (same procedure, same budget)
Provenance of B and C is ``mined`` (train labels; selection bias) and of A ``a_priori``
(written before any label statistic; the subset selection is mined).

Run: ``uv run python -I experiments/campaign2/curlie_semantic_v2.py``
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ["CURLIE_SEM_VERSION"] = "v1.1"
from agentxgb import evaluation as ev  # noqa: E402
from experiments.campaign2 import curlie_baselines as c2  # noqa: E402
from experiments.campaign2 import curlie_harness as H  # noqa: E402
from experiments.campaign2 import curlie_semantic as cs  # noqa: E402

CACHE = ROOT / ".cache" / "campaign2" / "curlie"
OUT = ROOT / "results" / "campaign2" / "curlie_semantic_v2.json"
N_MIN, BUDGET, LAM, W_MAX, JACC = 30, 60, 1.0, 3.0, 0.8
RESID_TREES = 120
NAMES = cs.CLASS_NAMES
TOK = re.compile(r"[a-z]+")


_W: dict = {}


def _init_worker(X, y, alpha: float) -> None:
    _W["X"], _W["y"], _W["alpha"] = X, y, alpha


def _fit_one(j: int):
    clf = LogisticRegression(alpha=_W["alpha"], solver="liblinear", max_iter=300, random_state=42)
    clf.fit(_W["X"], _W["y"][:, j])
    return j, clf


def fit_ovr_parallel(X, y, alpha: float = 0.1, workers: int = 4) -> dict:
    """14 independent liblinear binary fits in separate processes (same per-class models as
    OneVsRestClassifier).  sklearn's joblib backend either memmaps the sparse matrix read-only
    (loky -> liblinear 'WRITEBACKIFCOPY base is read-only') or races on in-place index sorting
    (threading), so the parallelism is done here; each worker receives X once."""
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(X, y, alpha)) as ex:
        return dict(ex.map(_fit_one, range(y.shape[1])))


def predict_ovr(models: dict, X) -> np.ndarray:
    P = np.zeros((X.shape[0], len(models)), dtype=np.float64)
    for j, m in models.items():
        P[:, j] = m.predict_proba(X)[:, 1]
    return P


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def tokenize(domains) -> tuple[list[tuple[str, ...]], list[str]]:
    rows, tlds = [], []
    for d in domains:
        tld, sld, subs = cs.parse_domain(d)
        toks = TOK.findall(sld)
        for s in subs:
            if s != "www":
                toks += TOK.findall(s)
        rows.append(tuple(dict.fromkeys(toks)))
        tlds.append(tld.split(".")[-1])
    return rows, tlds


def row_items(toks: tuple[str, ...], tld: str):
    for t in toks:
        yield ("t", t)
        yield ("tt", tld, t)
        if len(t) >= 3:
            for k in range(len(t) - 1):
                yield ("b", t[k:k + 2])
    n = len(toks)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = toks[i], toks[j]
            yield ("p", a, b) if a < b else ("p", b, a)


def build_family(tok_rows, tld_rows, fams: set[str], vocabs: tuple[dict, dict] | None = None):
    """Count items of the given families; return (vocab, M, rare_vocab, M_rare).

    ``vocab`` holds items with support >= N_MIN (tree-feature candidates); ``rare_vocab``
    holds single tokens / token pairs with 5 <= support < N_MIN (rule-layer candidates)."""
    if vocabs is None:
        cnt: Counter = Counter()
        for toks, tld in zip(tok_rows, tld_rows):
            cnt.update(it for it in row_items(toks, tld) if it[0] in fams)
        vocab = {k: i for i, k in enumerate(k for k, v in cnt.items() if v >= N_MIN)}
        rare_vocab = {k: i for i, k in enumerate(k for k, v in cnt.items() if 5 <= v < N_MIN and k[0] in ("t", "p"))}
    else:
        vocab, rare_vocab = vocabs
    idx, ind, ridx, rind = [], [], [], []
    for r, (toks, tld) in enumerate(zip(tok_rows, tld_rows)):
        for it in row_items(toks, tld):
            if it[0] not in fams:
                continue
            j = vocab.get(it)
            if j is not None:
                idx.append(r)
                ind.append(j)
            else:
                jr = rare_vocab.get(it)
                if jr is not None:
                    ridx.append(r)
                    rind.append(jr)
    M = sp.csr_matrix((np.ones(len(idx), dtype=np.float32), (idx, ind)), shape=(len(tok_rows), len(vocab)))
    M.data[:] = 1.0
    Mr = sp.csr_matrix((np.ones(len(ridx), dtype=np.float32), (ridx, rind)), shape=(len(tok_rows), len(rare_vocab)))
    Mr.data[:] = 1.0
    return vocab, M, rare_vocab, Mr


def gains(M: sp.csr_matrix, g: np.ndarray, h: np.ndarray):
    G = np.asarray(M.T @ g, dtype=np.float64)
    Hh = np.asarray(M.T @ h, dtype=np.float64)
    n = np.asarray(M.sum(0)).ravel()
    score = 0.5 * G ** 2 / (Hh + LAM)
    w = G / (Hh + LAM)
    return G, Hh, n, score, w


def select(M: sp.csr_matrix, G, Hh, n, score, w, budget: int = BUDGET):
    """Top-`budget` columns by per-class residual gain, de-duplicated by hit-set Jaccard."""
    cand: list[tuple[float, int, int]] = []
    for c in range(14):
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


_PRED_MEANING = {m["id"]: m["meaning"] for m in cs.PREDICATE_META}


def gloss(item) -> str:
    if item[0] == "pred":
        return f"{item[1]}（{_PRED_MEANING.get(item[1], '')}）"
    if item[0] == "t":
        return f"token '{item[1]}'"
    if item[0] == "tt":
        return f"TLD .{item[1]} + token '{item[2]}'"
    if item[0] == "p":
        return f"tokens '{item[1]}' + '{item[2]}'"
    if item[0] == "b":
        return f"char bigram '{item[1]}'"
    return str(item)


def main() -> None:
    t_all = time.time()
    dom_tr, dom_va, ytr, yva, ys_tr, ys_va = c2.load_data()
    base_val_c2 = np.load(CACHE / "val_prob_char_lr.npy")
    log(f"train {ytr.shape} val {yva.shape}; C2 val prob {base_val_c2.shape}")

    # ---------------------------------------------------------------- base
    def base_fit_predict(tr_dom, y_tr, ev_dom):
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=50000, min_df=3, sublinear_tf=True)
        Xtr = vec.fit_transform(tr_dom)
        Xev = vec.transform(ev_dom)
        return predict_ovr(fit_ovr_parallel(Xtr, y_tr), Xev)

    oof_path, val_path = CACHE / "c3_v2_oof_logits.npy", CACHE / "c3_v2_base_val_mine.npy"
    if oof_path.exists() and val_path.exists() and "--refit-base" not in sys.argv:
        oof_logits = np.load(oof_path)
        base_val_mine = np.load(val_path)
        folds = [{"fold": k, "note": "cached"} for k in range(2)]
        log("base OOF logits / val probs loaded from cache")
    else:
        t0 = time.time()
        oof_logits, folds = H.fit_base_oof_logits(dom_tr, ytr, base_fit_predict, n_splits=2, seed=42)
        log(f"base OOF logits done in {time.time() - t0:.1f}s folds={folds}")
        t0 = time.time()
        base_val_mine = base_fit_predict(dom_tr, ytr, dom_va)
        np.save(oof_path, oof_logits)
        np.save(val_path, base_val_mine)
        log(f"full-train base -> val in {time.time() - t0:.1f}s (cached)")
    diff = float(np.abs(base_val_mine - base_val_c2).max())
    log(f"max|my base val prob - C2 cached prob| = {diff:.2e}")
    base_val_logits = H.prob_to_logit(base_val_mine)

    p_oof = 1.0 / (1.0 + np.exp(-oof_logits))
    g = (p_oof - ytr).astype(np.float32)
    h = (p_oof * (1 - p_oof)).astype(np.float32)

    # ------------------------------------------------------- candidate blocks
    tok_tr, tld_tr = tokenize(dom_tr)
    tok_va, tld_va = tokenize(dom_va)
    log("tokenized")
    blocks: dict[str, dict] = {}

    def add_block(name: str, provenance: str, vocab: dict, M_tr, M_va, chosen, desc):
        items = list(vocab.keys())
        cols = [items[i] for _, _, i in chosen]
        tr_df = pd.DataFrame(M_tr[:, [i for _, _, i in chosen]].toarray().astype(np.float32),
                             columns=[f"{name}::{k}" for k in range(len(cols))])
        va_df = pd.DataFrame(M_va[:, [i for _, _, i in chosen]].toarray().astype(np.float32),
                             columns=tr_df.columns)
        blocks[name] = {"provenance": provenance, "desc": desc, "tr": tr_df, "va": va_df, "cols": cols,
                        "meta": [{"col": f"{name}::{k}", "gloss": gloss(it), "target_class": int(c),
                                  "score": float(sc), "support_train": int(M_tr[:, i].sum())}
                                 for k, (sc, c, i) in enumerate(chosen) for it in [cols[k]]]}
        log(f"block {name}: {len(cols)} columns ({desc})")

    # A: a-priori predicates (v1.1), same selection procedure
    F_tr = cs.semantic_features(list(dom_tr))[cs.SEMANTIC_COLUMNS]
    F_va = cs.semantic_features(list(dom_va))[cs.SEMANTIC_COLUMNS]
    Ma = sp.csr_matrix(F_tr.to_numpy(np.float32))
    Mav = sp.csr_matrix(F_va.to_numpy(np.float32))
    Ga, Ha, na, sa, wa = gains(Ma, g, h)
    ch = select(Ma, Ga, Ha, na, sa, wa)
    vA = {("pred", c): j for j, c in enumerate(F_tr.columns)}
    items = list(vA.keys())
    add_block("A", "a_priori_subset", vA, Ma, Mav, ch, "a-priori v1.1 predicates, top-60 by base residual gain")

    # B: composition (token pairs + TLD x token); C: lexical control (tokens + char bigrams)
    vB, MB, rB_voc, rB_M = build_family(tok_tr, tld_tr, {"p", "tt"})
    _, MBv, _, rB_Mv = build_family(tok_va, tld_va, {"p", "tt"}, (vB, rB_voc))
    Gb, Hb, nb, sb, wb = gains(MB, g, h)
    ch = select(MB, Gb, Hb, nb, sb, wb)
    add_block("B", "mined_composition", vB, MB, MBv, ch, "token pairs + TLD x token, top-60 by base residual gain")

    vC, MC, rC_voc, rC_M = build_family(tok_tr, tld_tr, {"t", "b"})
    _, MCv, _, rC_Mv = build_family(tok_va, tld_va, {"t", "b"}, (vC, rC_voc))
    Gc, Hc, nc, sc_, wc = gains(MC, g, h)
    ch = select(MC, Gc, Hc, nc, sc_, wc)
    add_block("C", "lexical_control", vC, MC, MCv, ch, "single tokens + within-token char bigrams, same budget and procedure")
    log(f"candidate spaces: pairs+tldtok {len(vB)}, tokens+bigrams {len(vC)}; rare (5..29): {len(rB_voc)} + {len(rC_voc)}")

    # ------------------------------------------------------------ evaluation
    def evaluate(prob: np.ndarray) -> tuple[np.ndarray, dict]:
        th = ev.select_thresholds_multilabel(yva, prob)
        res = ev.evaluate_multilabel(yva, prob, thresholds=th, y_single=ys_va)
        return th, res

    th_base, res_base = evaluate(base_val_c2)
    log(f"B_char_lr (C2 val prob): macro-F1 {res_base['metrics']['macro_f1']:.4f} micro {res_base['metrics']['micro_f1']:.4f} mAP {res_base['metrics']['mAP']:.4f}")
    results: dict = {"models": {"B_char_lr": {"thresholds": th_base.tolist(), "metrics": res_base["metrics"],
                                              "per_class_f1": res_base["per_class_f1"]}},
                     "deltas": {}, "blocks": {k: {"provenance": v["provenance"], "desc": v["desc"], "features": v["meta"]}
                                              for k, v in blocks.items()}}
    probs: dict[str, np.ndarray] = {}

    def delta(name: str, a: np.ndarray, tha, b: np.ndarray, thb):
        d = ev.paired_delta_multilabel(yva, a, b, thresholds_a=tha, thresholds_b=thb, metrics=["macro_f1", "micro_f1"], B=2000)
        dd_ = {k: {kk: d[kk][k] for kk in ("delta", "ci_low", "ci_high", "se", "mde80", "p_two_sided")}
               for k in ("macro_f1", "micro_f1")}
        dd_["per_class_f1_delta"] = d["per_class_f1_delta"]
        dd_["per_class_f1_ci_low"] = d["per_class_f1_ci_low"]
        dd_["per_class_f1_ci_high"] = d["per_class_f1_ci_high"]
        results["deltas"][name] = dd_
        log(f"Δ {name}: macro-F1 {dd_['macro_f1']['delta']:+.4f} [{dd_['macro_f1']['ci_low']:+.4f},{dd_['macro_f1']['ci_high']:+.4f}] "
            f"micro-F1 {dd_['micro_f1']['delta']:+.4f} [{dd_['micro_f1']['ci_low']:+.4f},{dd_['micro_f1']['ci_high']:+.4f}]")

    for name, blk in blocks.items():
        t0 = time.time()
        pth = CACHE / f"c3_v2_prob_resid_{name}.npy"
        if pth.exists():
            logits, prob = H.prob_to_logit(np.load(pth)), np.load(pth)
        else:
            stage = H.ResidualStage({"n_estimators": RESID_TREES})
            stage.fit(blk["tr"], ytr, oof_logits)
            logits, prob = stage.predict_components(blk["va"], base_val_logits)
            np.save(pth, prob.astype(np.float32))
        th, res = evaluate(prob)
        probs[name] = prob
        results["models"][f"resid_{name}"] = {"thresholds": th.tolist(), "metrics": res["metrics"],
                                              "per_class_f1": res["per_class_f1"], "fit_s": round(time.time() - t0, 1)}
        log(f"resid_{name}: macro-F1 {res['metrics']['macro_f1']:.4f} micro {res['metrics']['micro_f1']:.4f} mAP {res['metrics']['mAP']:.4f} ({time.time() - t0:.0f}s)")
        delta(f"resid_{name} - B_char_lr", prob, th, base_val_c2, th_base)
        if name == "A":
            # rule layer: rare precise candidates (support 5..29) -> logit bias, on top of base + residual_A
            try:
                base_rate = ytr.mean(0)

                def rare_candidates(M, idx, items):
                    Mr = M[:, idx]
                    sup = np.asarray(Mr.sum(0)).ravel()
                    pos = np.asarray(Mr.T @ ytr, dtype=np.float64)
                    out = []
                    for k, j in enumerate(idx):
                        for c in range(14):
                            prec = pos[k, c] / sup[k]
                            if pos[k, c] >= 3 and prec >= 0.8 and prec / max(base_rate[c], 1e-9) >= 2.0:
                                out.append((int(j), int(c), int(sup[k]), float(prec), items[j]))
                                break
                    return out

                cands = (rare_candidates(rB_M, list(range(rB_M.shape[1])), list(rB_voc.keys()))
                         + rare_candidates(rC_M, list(range(rC_M.shape[1])), list(rC_voc.keys()))
                         + rare_candidates(Ma, [j for j in range(Ma.shape[1]) if 5 <= na[j] < 30], list(vA.keys())))
                cands = sorted(cands, key=lambda r_: (-r_[3] * np.log1p(r_[2]), -r_[2]))[:60]
                rare_tr, rare_va, specs = {}, {}, []
                for j, c, sup, prec, it in cands:
                    col = f"rule::{len(specs)}"
                    if it in vB or it in rB_voc:
                        src_tr, src_va = rB_M, rB_Mv
                    elif it in vC or it in rC_voc:
                        src_tr, src_va = rC_M, rC_Mv
                    else:
                        src_tr, src_va = Ma, Mav
                    rare_tr[col] = np.asarray(src_tr[:, j].todense()).ravel().astype(np.float32)
                    rare_va[col] = np.asarray(src_va[:, j].todense()).ravel().astype(np.float32)
                    specs.append(H.RuleSpec(f"rule{len(specs)}", class_index=c, hit_col=col, direction=1, mode="bias",
                                            min_support=5, max_support_exclusive=30, min_precision=0.8, min_lift=2.0,
                                            note=gloss(it)))
                results["rule_layer"] = {"n_candidates": len(cands), "n_specs": len(specs),
                                        "rules": [s_.to_dict() for s_ in specs]}
                if specs:
                    rl = H.RuleLayer(specs)
                    audit = rl.fit(ytr, pd.DataFrame(rare_tr))
                    lg2 = rl.apply(logits, pd.DataFrame(rare_va))
                    prob_rl = H.logit_to_prob(lg2)
                    th2, res2 = evaluate(prob_rl)
                    results["rule_layer"]["n_accepted"] = int(sum(bool(r_.get("accepted", False)) for r_ in audit.get("rules", [])))
                    results["rule_layer"]["audit"] = audit
                    results["models"]["resid_A+rules"] = {"thresholds": th2.tolist(), "metrics": res2["metrics"],
                                                          "per_class_f1": res2["per_class_f1"]}
                    delta("resid_A+rules - resid_A", prob_rl, th2, prob, th)
                    log(f"rule layer: {len(specs)} specs -> macro-F1 {res2['metrics']['macro_f1']:.4f}")
                else:
                    results["rule_layer"]["note"] = "no rare candidate with support 5..29, >=3 positives, precision>=0.8, lift>=2"
            except Exception as exc:  # pragma: no cover
                results["rule_layer"] = {"error": f"{type(exc).__name__}: {exc}"}
                log(f"rule layer failed: {type(exc).__name__}: {exc}")

    delta("resid_B - resid_C (composition vs lexical control)", probs["B"], results["models"]["resid_B"]["thresholds"],
          probs["C"], results["models"]["resid_C"]["thresholds"])
    delta("resid_A - resid_C (a-priori semantic vs lexical control)", probs["A"], results["models"]["resid_A"]["thresholds"],
          probs["C"], results["models"]["resid_C"]["thresholds"])
    delta("resid_A - resid_B (a-priori vs composition)", probs["A"], results["models"]["resid_A"]["thresholds"],
          probs["B"], results["models"]["resid_B"]["thresholds"])

    # ------------------------------------------- concatenation diagnostic (LR)
    t0 = time.time()
    vec = Xtr = Xva = None
    for name in ("A", "B"):
        pth = CACHE / f"c3_v2_prob_concat_{name}.npy"
        if pth.exists():
            prob = np.load(pth).astype(np.float64)
        else:
            if Xtr is None:
                vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=50000, min_df=3, sublinear_tf=True)
                Xtr, Xva = vec.fit_transform(dom_tr), vec.transform(dom_va)
            Xtr2 = sp.hstack([Xtr, sp.csr_matrix(blocks[name]["tr"].to_numpy(np.float32))]).tocsr()
            Xva2 = sp.hstack([Xva, sp.csr_matrix(blocks[name]["va"].to_numpy(np.float32))]).tocsr()
            prob = predict_ovr(fit_ovr_parallel(Xtr2, ytr), Xva2)
            np.save(pth, prob.astype(np.float32))
        th, res = evaluate(prob)
        results["models"][f"concat_{name}"] = {"thresholds": th.tolist(), "metrics": res["metrics"],
                                               "per_class_f1": res["per_class_f1"]}
        log(f"concat_{name}: macro-F1 {res['metrics']['macro_f1']:.4f} micro {res['metrics']['micro_f1']:.4f} mAP {res['metrics']['mAP']:.4f}")
        delta(f"concat_{name} - B_char_lr", prob, th, base_val_c2, th_base)
    log(f"concat diagnostics done in {time.time() - t0:.0f}s")

    results["base_alignment"] = {
        "c2_val_prob_max_abs_diff_vs_my_refit": diff,
        "oof_folds": folds, "base": "char_wb 2-5 TF-IDF <=50k, min_df=3, sublinear + OvR LR liblinear alpha=0.1 (== C=10), max_iter=300",
        "residual_stage": {"n_estimators": RESID_TREES, "note": "C4 default is 200; 120 used here for the time box"},
    }
    results["runtime_s"] = round(time.time() - t_all, 1)
    def _jd(o):
        try:
            return float(o)
        except Exception:
            return str(o)

    OUT.write_text(json.dumps(results, indent=1, ensure_ascii=False, default=_jd))
    log(f"wrote {OUT} in {time.time() - t_all:.0f}s")
    print(json.dumps({k: {m: round(v["metrics"][m], 4) for m in ("macro_f1", "micro_f1", "mAP")} for k, v in results["models"].items()}, indent=1))


if __name__ == "__main__":
    main()

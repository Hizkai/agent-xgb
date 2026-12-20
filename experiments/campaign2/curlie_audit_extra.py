"""Curlie annex §1.3 supplementary audit: brand overlap + shortcut probes.

Uses train/val labels only; test labels are never read.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from experiments.campaign2.curlie_baselines import LABELS, eval_scores

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / ".cache" / "campaign2" / "curlie"
OUT = ROOT / "results" / "campaign2" / "curlie_audit_extra.json"


def _stem(domain: str) -> str:
    """Registrable-ish stem: first label before first dot (approx; no PSL)."""
    d = domain.strip().lower()
    return d.split(".", 1)[0] if "." in d else d


def _tld(domain: str) -> str:
    d = domain.strip().lower().rstrip(".")
    return d.rsplit(".", 1)[-1] if "." in d else "<none>"


def main():
    t0 = time.time()
    tr = pd.read_parquet(DIR / "unified_train.parquet")
    va = pd.read_parquet(DIR / "unified_validation.parquet")
    te = pd.read_parquet(DIR / "test_domains.parquet")
    ycols = [f"y_{j}" for j in range(14)]
    ytr = tr[ycols].to_numpy(np.int8)
    yva = va[ycols].to_numpy(np.int8)
    ysva = va["y_single"].to_numpy(np.int8)
    dtr = tr["domain"].astype(str)
    dva = va["domain"].astype(str)
    dte = te["domain"].astype(str)

    # 1) brand/stem overlap (same first label, different TLD)
    s_tr, s_va, s_te = set(dtr.map(_stem)), set(dva.map(_stem)), set(dte.map(_stem))
    stem_va_in_tr = dva.map(_stem).isin(s_tr)
    stem_te_in_tr = dte.map(_stem).isin(s_tr)
    stem_tr_in_va = dtr.map(_stem).isin(s_va)
    shared = Counter(
        [s for s in set(dva.map(_stem)) if s in s_tr]
    )
    # examples: same stem & different full domain across train/val
    tr_map = defaultdict(set)
    for d in dtr:
        tr_map[_stem(d)].add(d)
    ex = []
    for d in dva:
        s = _stem(d)
        if s in tr_map and d not in tr_map[s]:
            ex.append({"val_domain": d, "train_domains": sorted(tr_map[s])[:3]})
            if len(ex) >= 10:
                break
    brand = {
        "definition": "stem = substring before first dot (approx registrable label, no PSL)",
        "unique_stems": {"train": len(s_tr), "val": len(s_va), "test": len(s_te)},
        "val_rows_with_stem_in_train": int(stem_va_in_tr.sum()),
        "val_rows_with_stem_in_train_share": round(float(stem_va_in_tr.mean()), 4),
        "test_rows_with_stem_in_train": int(stem_te_in_tr.sum()),
        "test_rows_with_stem_in_train_share": round(float(stem_te_in_tr.mean()), 4),
        "train_rows_with_stem_in_val_share": round(float(stem_tr_in_va.mean()), 4),
        "stem_overlap_train_val": len(s_tr & s_va),
        "stem_overlap_train_test": len(s_tr & s_te),
        "examples_val_same_stem_diff_tld": ex,
        "flag_over_1pct": bool(stem_va_in_tr.mean() > 0.01),
        "note": "same brand across TLDs is legitimate generalization (not exact duplicate); disclosed per annex §1.3",
    }

    # 2) TLD-only shortcut: per-TLD train class prior -> val scores
    tld_tr = dtr.map(_tld).to_numpy()
    tld_va = dva.map(_tld).to_numpy()
    global_prior = ytr.mean(0)
    by_tld = defaultdict(list)
    for t, row in zip(tld_tr, ytr):
        by_tld[t].append(row)
    tld_prior = {t: np.mean(np.stack(rows, 0), axis=0) for t, rows in by_tld.items()}
    # Laplace smoothing towards global prior for rare TLDs
    prob = np.vstack([
        (tld_prior[t] * len(by_tld[t]) + global_prior * 20.0) / (len(by_tld[t]) + 20.0)
        if t in tld_prior else global_prior
        for t in tld_va
    ]).astype(np.float32)
    r_tld, _ = eval_scores(yva, ysva, prob, "TLD-only_prior")
    tld_probe = {
        "macro_f1": round(r_tld["macro_f1"], 4),
        "micro_f1": round(r_tld["micro_f1"], 4),
        "mAP": round(r_tld["mAP"], 4),
        "macro_auc": round(r_tld["macro_auc"], 4),
        "accuracy_argmax_all_rows": round(r_tld["accuracy_argmax_all_rows"], 4),
        "n_unique_tld_train": int(len(set(tld_tr))),
        "n_unseen_tld_val_rows": int((~pd.Series(tld_va).isin(set(tld_tr))).sum()),
        "note": "TLD->train class prior (Laplace-20 to global prior); no other features",
    }

    # 3) single numeric structural feature macro-AUC (direction-free max)
    d = pd.Series(dva.to_list())
    feats = {
        "length": d.str.len().to_numpy(),
        "n_dots": d.str.count(r"\.").to_numpy(),
        "n_digits": d.str.count(r"\d").to_numpy(),
        "n_hyphens": d.str.count("-").to_numpy(),
        "n_segments": (d.str.count(r"\.") + 1).to_numpy(),
    }
    single = {}
    for fn, v in feats.items():
        aucs = []
        for j in range(14):
            a = roc_auc_score(yva[:, j], v)
            aucs.append(max(a, 1.0 - a))
        single[fn] = {
            "macro_abs_auc": round(float(np.mean(aucs)), 4),
            "per_class_abs_auc": {LABELS[j]: round(float(aucs[j]), 4) for j in range(14)},
        }

    # 4) descriptive brand-variant sensitivity for strongest classic baseline
    brand_sens = None
    prob_p = DIR / "val_prob_char_lr.npy"
    if prob_p.exists():
        prob = np.load(prob_p)
        mask_no = ~stem_va_in_tr.to_numpy()
        r_wo, _ = eval_scores(yva[mask_no], ysva[mask_no], prob[mask_no], "no_brand_overlap")
        r_wo["n"] = int(mask_no.sum())
        r_wo.pop("thresholds", None)
        r_wo.pop("per_class_f1", None)
        r_wo.pop("per_class_f1_at_0.5", None)
        r_wo.pop("per_class_ap", None)
        r_wo.pop("per_class_auc", None)
        brand_sens = {
            "definition": "strongest classic B_char_lr; val rows whose stem is NOT in train (brand-overlap removed)",
            "n_removed": int((~mask_no).sum()),
            "n_kept": int(mask_no.sum()),
            **{k: round(float(r_wo[k]), 4) for k in
               ("macro_f1", "micro_f1", "mAP", "macro_auc", "accuracy_argmax_all_rows")},
            "note": "descriptive sensitivity only (annex §1.3); thresholds re-tuned on the kept subset for this sensitivity",
        }

    out = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "brand_overlap": brand,
        "tld_only_shortcut_probe": tld_probe,
        "single_numeric_feature_auc": single,
        "brand_variant_sensitivity": brand_sens,
        "test_labels_read": False,
        "runtime_s": round(time.time() - t0, 1),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2)[:3000])
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

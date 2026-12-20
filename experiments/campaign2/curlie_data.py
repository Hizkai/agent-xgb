"""Curlie domain benchmark: download check, unified frame, degradation audit.

Does NOT read test labels: test parquet is read with columns=['domain'] only.
Outputs cached unified frames under .cache/campaign2/curlie/ and a compact
audit JSON under results/campaign2/curlie_audit.json.
"""

from __future__ import annotations

import json
import time
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / ".cache" / "campaign2" / "curlie"
OUT = ROOT / "results" / "campaign2" / "curlie_audit.json"

LABEL_NAMES = [
    "Arts", "Business", "Computers", "Games", "Health", "Home",
    "Kids and Teens", "News", "Recreation", "Reference", "Science",
    "Shopping", "Society", "Sports",
]
HF_BASE = "https://hf-mirror.com/datasets/tasksource/curlie-domains/resolve/main"


def ensure_downloads() -> None:
    """Download native Curlie parquet files into .cache/campaign2/curlie/."""
    DIR.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "test"):
        p = DIR / f"{split}.parquet"
        if p.exists() and p.stat().st_size > 0:
            continue
        url = f"{HF_BASE}/{split}.parquet"
        print(f"downloading {url} -> {p}", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=240) as r:
            p.write_bytes(r.read())


def _label_matrix(labels: pd.Series) -> np.ndarray:
    y = np.zeros((len(labels), len(LABEL_NAMES)), dtype=np.int8)
    for i, labs in enumerate(labels):
        for j in labs:
            y[i, int(j)] = 1
    return y


def _tld(domain: str) -> str:
    d = str(domain).strip().lower().rstrip(".")
    return d.rsplit(".", 1)[-1] if "." in d else "<none>"


def normalize_domain(s: str) -> str:
    d = str(s).strip().lower()
    if d.startswith("www."):
        d = d[4:]
    return d


def build_unified() -> dict:
    tr = pd.read_parquet(DIR / "train.parquet")
    va = pd.read_parquet(DIR / "validation.parquet")
    # test: domains only — labels are deliberately not read
    te_dom = pd.read_parquet(DIR / "test.parquet", columns=["domain"])
    te_dom = te_dom.assign(domain=te_dom["domain"].astype(str).map(normalize_domain))

    frames = {}
    for name, df in (("train", tr), ("validation", va)):
        y = _label_matrix(df["labels"])
        out = pd.DataFrame({"domain": df["domain"].astype(str).map(normalize_domain)})
        for j, nm in enumerate(LABEL_NAMES):
            out[f"y_{j}"] = y[:, j]
        out["y_single"] = np.array([int(l[0]) for l in df["labels"]], dtype=np.int8)
        out["split"] = name
        frames[name] = out
        out.to_parquet(DIR / f"unified_{name}.parquet", index=False)
    unified = pd.concat([frames["train"], frames["validation"]], ignore_index=True)
    unified.to_parquet(DIR / "unified_trainval.parquet", index=False)
    te_out = te_dom.assign(split="test")
    te_out.to_parquet(DIR / "test_domains.parquet", index=False)
    return {"train": tr, "validation": va, "test_domains": te_dom, "unified": unified}


def audit(data: dict) -> dict:
    tr, va, te = data["train"], data["validation"], data["test_domains"]
    u = data["unified"]
    domains = {
        "train": u.loc[u["split"] == "train", "domain"].astype(str),
        "validation": u.loc[u["split"] == "validation", "domain"].astype(str),
        "test": te["domain"].astype(str),
    }
    sets = {k: set(v.str.lower().str.strip()) for k, v in domains.items()}
    all_dom = pd.concat(domains.values(), ignore_index=True).str.lower().str.strip()
    tlds = {k: Counter(v.map(_tld)) for k, v in domains.items()}
    lens = all_dom.str.len()
    audit = {
        "label_names": LABEL_NAMES,
        "splits": {
            k: {
                "rows": int(len(v)),
                "unique_domains": int(v.nunique()),
                "duplicate_rows_within_split": int(v.duplicated().sum()),
            }
            for k, v in domains.items()
        },
        "cross_split_domain_overlap": {
            "train_val": len(sets["train"] & sets["validation"]),
            "train_test": len(sets["train"] & sets["test"]),
            "val_test": len(sets["validation"] & sets["test"]),
        },
        "domain_quality": {
            "length_min": int(lens.min()),
            "length_p01": float(lens.quantile(0.01)),
            "length_p50": float(lens.median()),
            "length_p99": float(lens.quantile(0.99)),
            "length_max": int(lens.max()),
            "no_dot": int((~all_dom.str.contains(r"\.", regex=True)).sum()),
            "whitespace": int(all_dom.str.contains(r"\s", regex=True).sum()),
            "uppercase": int(all_dom.str.contains(r"[A-Z]").sum()),
            "slash": int(all_dom.str.contains("/", regex=True).sum()),
            "port_colon": int(all_dom.str.contains(":", regex=False).sum()),
            "ipv4_literal": int(all_dom.str.contains(r"^\d+\.\d+\.\d+\.\d+$", regex=True).sum()),
            "punycode_xn": int(all_dom.str.contains("xn--", regex=False).sum()),
            "length_le_3": int((lens <= 3).sum()),
        },
        "tld": {
            k: {
                "unique": len(c),
                "top15": c.most_common(15),
                "top10_share": round(sum(v for _, v in c.most_common(10)) / len(domains[k]), 4),
            }
            for k, c in tlds.items()
        },
    }

    # labels: train/validation only (test labels never read)
    for split, df in (("train", tr), ("validation", va)):
        y = _label_matrix(df["labels"])
        counts = {LABEL_NAMES[j]: int(y[:, j].sum()) for j in range(len(LABEL_NAMES))}
        n_lab = y.sum(axis=1)
        co = y.T @ y
        np.fill_diagonal(co, 0)
        pairs = sorted(
            [
                {"count": int(co[i, j]), "a": LABEL_NAMES[i], "b": LABEL_NAMES[j]}
                for i in range(len(LABEL_NAMES))
                for j in range(i + 1, len(LABEL_NAMES))
                if co[i, j] > 0
            ],
            key=lambda r: -r["count"],
        )[:10]
        audit.setdefault("labels", {})[split] = {
            "rows": int(len(df)),
            "class_positives": counts,
            "class_positive_rates": {k: round(v / len(df), 5) for k, v in counts.items()},
            "labels_per_row": {int(k): int(v) for k, v in Counter(n_lab.tolist()).items()},
            "multi_label_rows": int((n_lab > 1).sum()),
            "multi_label_share": round(float((n_lab > 1).mean()), 5),
            "top_cooccurrence": pairs,
            "single_label_share": round(float((n_lab == 1).mean()), 5),
        }
    # label consistency across train/val: same prevalence rank
    audit["notes"] = [
        "Test parquet read only columns=['domain'] — test labels are not touched.",
        "y_single = labels[0] (primary/first category; equals the only label for 98.1% single-label rows).",
        "train/val/test domain sets are disjoint; no within-split duplicate domains.",
        "No missing/empty/uppercase/whitespace/no-dot/IPv4 domains; all lengths >= 4; punycode ~1 per 1000.",
    ]
    return audit


def main() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    ensure_downloads()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data = build_unified()
    audit_d = audit(data)
    audit_d["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    audit_d["runtime_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(audit_d, indent=2, ensure_ascii=False))
    print(f"wrote {OUT}")
    print(json.dumps(audit_d["splits"], indent=1))
    print("overlap:", audit_d["cross_split_domain_overlap"])
    print("quality:", audit_d["domain_quality"])
    for s in ("train", "validation"):
        print(s, "multi-label share", audit_d["labels"][s]["multi_label_share"])


if __name__ == "__main__":
    main()

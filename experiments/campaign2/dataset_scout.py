"""Phase-2 Round-1 data scout: real sampling / downloadability checks.

Read-only against public sources; caches only small samples under
``.cache/campaign2/``; writes compact summaries to
``results/campaign2/scout_summary.json``.

Usage: uv run python -m experiments.campaign2.dataset_scout
"""

from __future__ import annotations

import io
import json
import math
import time
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache" / "campaign2"
OUT = ROOT / "results" / "campaign2" / "scout_summary.json"
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"


class HTTPRangeFile(io.RawIOBase):
    """Minimal seekable HTTP-range file compatible with pyarrow.parquet."""

    def __init__(self, url: str):
        self.url = url
        self.pos = 0
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=40) as r:
            self.size = int(r.headers["Content-Length"])
        self.n_requests = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        if whence == 0:
            self.pos = off
        elif whence == 1:
            self.pos += off
        elif whence == 2:
            self.pos = self.size + off
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0:
            return b""
        end = min(self.size - 1, self.pos + n - 1)
        req = urllib.request.Request(
            self.url, headers={"User-Agent": UA, "Range": f"bytes={self.pos}-{end}"}
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        self.n_requests += 1
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def _get_range(url: str, nbytes: int) -> bytes:
    req = urllib.request.Request(
        url, headers={"User-Agent": UA, "Range": f"bytes=0-{nbytes - 1}"}
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def _cell(x, maxlen=180):
    if isinstance(x, (list, tuple, np.ndarray)):
        x = [int(v) if isinstance(v, (np.integer, int)) else v for v in x]
    if isinstance(x, float) and math.isnan(x):
        return None
    s = str(x)
    return s if len(s) <= maxlen else s[:maxlen] + "…"


def _sample_rows(df: pd.DataFrame, n=3) -> list[dict]:
    out = []
    for _, row in df.head(n).iterrows():
        out.append({str(c): _cell(row[c]) for c in df.columns})
    return out


def _parquet_meta(url: str) -> dict:
    f = HTTPRangeFile(url)
    pf = pq.ParquetFile(f)
    md = pf.metadata
    cols = []
    for j in range(md.num_columns):
        c = md.row_group(0).column(j)
        st = c.statistics
        cols.append(
            {
                "name": c.path_in_schema,
                "null_count_rg0": getattr(st, "null_count", None),
                "compressed_bytes_rg0": int(c.total_compressed_size),
            }
        )
    return {
        "file_bytes": f.size,
        "rows": md.num_rows,
        "row_groups": md.num_row_groups,
        "schema": [str(x) for x in pf.schema_arrow],
        "columns": cols,
    }


def discover_curlie() -> dict:
    p = CACHE / "curlie_test.parquet"
    df = pd.read_parquet(p)
    lens = df["labels"].apply(len)
    flat = [int(v) for vals in df["labels"] for v in vals]
    names = [
        "Arts", "Business", "Computers", "Games", "Health", "Home",
        "Kids and Teens", "News", "Recreation", "Reference", "Science",
        "Shopping", "Society", "Sports",
    ]
    cnt = Counter(flat)
    return {
        "name": "tasksource/curlie-domains",
        "source": "https://huggingface.co/datasets/tasksource/curlie-domains",
        "download_url": "https://hf-mirror.com/datasets/tasksource/curlie-domains/resolve/main/test.parquet",
        "sampled_file": "test.parquet (80,976 rows; full file read via local cache)",
        "rows": {"train": 566826, "validation": 161950, "test": len(df)},
        "fields": ["domain (str)", "labels (list[int], 0..13)"],
        "label_names": names,
        "label_cardinality": int(df["labels"].explode().nunique()),
        "labels_per_row": {int(k): int(v) for k, v in lens.value_counts().sort_index().items()},
        "label_counts_test": {names[int(k)]: int(v) for k, v in cnt.most_common()},
        "missing": {c: int(df[c].isna().sum()) for c in df.columns},
        "sample_rows": _sample_rows(df, 5),
        "license": "CC BY 4.0",
        "notes": "Apex domain -> Curlie top-level multi-label categories; 2% multi-label; human-edited directory; 14 classes. Domain-only text (no page content).",
    }


def discover_banking77() -> dict:
    test = pd.read_parquet(CACHE / "banking77_test.parquet")
    train_url = "https://hf-mirror.com/datasets/PolyAI/banking77/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
    train_p = CACHE / "banking77_train.parquet"
    if not train_p.exists():
        train_p.write_bytes(_get_range(train_url, 10**9))  # small (~1MB)
    train = pd.read_parquet(train_p)
    return {
        "name": "PolyAI/banking77",
        "source": "https://huggingface.co/datasets/PolyAI/banking77",
        "download_url": train_url,
        "sampled_file": "train.parquet + test.parquet (full read)",
        "rows": {"train": len(train), "test": len(test)},
        "fields": ["text (str)", "label (int, 0..76)"],
        "label_cardinality": int(test["label"].nunique()),
        "label_counts_test_top": {str(k): int(v) for k, v in test["label"].value_counts().head(8).items()},
        "missing": {c: int(pd.concat([train, test])[c].isna().sum()) for c in test.columns},
        "sample_rows": _sample_rows(test, 5),
        "license": "CC BY 4.0",
        "notes": "Fine-grained banking customer-service intent classification; 77 classes; balanced; small (~13k rows) but strong semantic labels / headroom.",
    }


def discover_iab_news() -> dict:
    url = "https://hf-mirror.com/datasets/mdonigian/iab-news-classification/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
    f = HTTPRangeFile(url)
    pf = pq.ParquetFile(f)
    md = pf.metadata
    # whole iab_category column is small (~90KB total) -> exact label distribution
    labels = pf.read(columns=["iab_category"]).column("iab_category").to_pylist()
    # sample url/domain for first rows (small subset of columns)
    b = next(pf.iter_batches(batch_size=8, columns=["url", "domain", "iab_category"]))
    sdf = b.to_pandas()
    lc = Counter(labels)
    nulls = {c: getattr(md.row_group(0).column(i).statistics, "null_count", None)
             for i, c in enumerate(["url", "domain", "maintext", "iab_category"])}
    return {
        "name": "mdonigian/iab-news-classification",
        "source": "https://huggingface.co/datasets/mdonigian/iab-news-classification",
        "download_url": url,
        "sampled_file": "train parquet via HTTP range: full iab_category column + first rows url/domain (maintext not fully downloaded)",
        "rows": {"train": int(md.num_rows), "test": 0},
        "fields": ["url", "domain", "maintext", "iab_category"],
        "label_cardinality": len(lc),
        "label_counts_top": {str(k): int(v) for k, v in lc.most_common(15)},
        "label_counts_all": {str(k): int(v) for k, v in lc.most_common()},
        "missing_stats_rg0": nulls,
        "sample_rows": _sample_rows(sdf, 5),
        "license": "MIT",
        "notes": "106,280 English news articles -> 35 IAB Content Taxonomy 3.1 Tier-1 categories; labels LLM-generated (GPT-5-nano, not human-verified); strong semantic text + URL/domain; maintext ~58MB compressed in row group 0 (not downloaded here; schema + null_count=0 verified).",
    }


def discover_phiusiil() -> dict:
    url = "https://hf-mirror.com/datasets/it4lia/PhiUSIIL_cleaned/resolve/main/phiusiil_clean_metadata.parquet"
    f = HTTPRangeFile(url)
    pf = pq.ParquetFile(f)
    md = pf.metadata
    ls = pf.read(columns=["label_str"]).column("label_str").to_pylist()
    lc = Counter(ls)
    b = next(pf.iter_batches(batch_size=8, columns=["label_str", "phiusiil_url", "phiusiil_tld"]))
    sdf = b.to_pandas()
    nulls = {}
    for j in range(md.num_columns):
        c = md.row_group(0).column(j)
        st = c.statistics
        nulls[c.path_in_schema] = getattr(st, "null_count", None)
    return {
        "name": "PhiUSIIL Phishing URL Dataset",
        "source": "UCI ML Repository id=967; HF cleaned mirror it4lia/PhiUSIIL_cleaned",
        "download_url": "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip",
        "sampled_file": "HF cleaned metadata parquet via HTTP range: full label_str column + first rows url/tld (original UCI zip 54.2MB not downloaded; UCI page reports 235,795 rows / 54 features)",
        "rows": {"uci_original": 235795, "hf_cleaned": int(md.num_rows)},
        "fields": ["phiusiil_url", "phiusiil_domain", "phiusiil_tld", "phiusiil_title", "label_int/label_str", "+ 54 extracted URL/HTML features"],
        "label_cardinality": len(lc),
        "label_counts": {str(k): int(v) for k, v in lc.most_common()},
        "missing_stats_rg0": nulls,
        "sample_rows": _sample_rows(sdf, 5),
        "license": "CC BY 4.0",
        "notes": "235k URLs, 54 URL/HTML features, binary phishing vs legitimate; strong tabular+URL text; UCI says 134,850 legitimate / 100,945 phishing; cleaned HF labels: 1=legitimate, 0=phishing (see label_counts).",
    }


def discover_bedead() -> dict:
    p = CACHE / "bedead_head.csv"
    if not p.exists():
        p.write_bytes(_get_range(
            "https://hf-mirror.com/datasets/bedead/website-industry-13m/resolve/main/cleaned_company_data.csv",
            800_000,
        ))
    df = pd.read_csv(p, nrows=15000)
    vc = df["industry"].fillna("<MISSING>").value_counts()
    return {
        "name": "bedead/website-industry-13m (13M Website Domains with Industry Labels)",
        "source": "https://huggingface.co/datasets/bedead/website-industry-13m (Kaggle DOI 10.34740/kaggle/dsv/9734207)",
        "download_url": "https://hf-mirror.com/datasets/bedead/website-industry-13m/resolve/main/cleaned_company_data.csv",
        "sampled_file": "first 800KB of 543,680,382-byte CSV (15,000 rows parsed)",
        "rows": {"total": 13642052},
        "fields": ["website (str)", "industry (str, ~5% null)"],
        "label_cardinality_sample": int(df["industry"].dropna().nunique()),
        "label_counts_sample_top": {str(k): int(v) for k, v in vc.head(12).items()},
        "missing": {"industry": int(df["industry"].isna().sum()), "rows_sampled": len(df)},
        "sample_rows": _sample_rows(df, 5),
        "license": "CC BY 4.0",
        "notes": "13.64M domains -> industry strings (long tail, ~5% missing per card; heuristic mapping; sample 15k shows thousands of distinct industries). Huge but direct CSV; ideal scale for domain classification; no train/test split provided.",
    }


def discover_fredzhang() -> dict:
    p = CACHE / "fredzhang_head.csv"
    if not p.exists():
        p.write_bytes(_get_range(
            "https://hf-mirror.com/datasets/FredZhang7/malicious-website-features-2.4M/resolve/main/phishing_url_val.csv",
            700_000,
        ))
    df = pd.read_csv(p, nrows=15000)
    frac = float(df["is_malicious"].mean()) if len(df) else None
    # feature-file header only
    feat_head = _get_range(
        "https://hf-mirror.com/datasets/FredZhang7/malicious-website-features-2.4M/resolve/main/phishing_features_val.csv",
        4000,
    ).decode("utf-8", "ignore").splitlines()[:2]
    return {
        "name": "FredZhang7/malicious-website-features-2.4M",
        "source": "https://huggingface.co/datasets/FredZhang7/malicious-website-features-2.4M",
        "download_url": "https://hf-mirror.com/datasets/FredZhang7/malicious-website-features-2.4M/resolve/main/phishing_url_val.csv",
        "sampled_file": "first 700KB of phishing_url_val.csv; first 4KB of phishing_features_val.csv (header)",
        "rows": {"card_claim": "2,436,727 legitimate and malicious URLs; 911,180 websites with extracted features", "val_file_bytes": 33060300},
        "fields": ["url (str)", "is_malicious (0/1)", "phishing_features_val.csv: url-derived numeric features"],
        "label_cardinality": 2,
        "malicious_share_sample": round(frac, 4),
        "feature_header": feat_head,
        "missing": {"sample": int(df.isna().sum().sum())},
        "sample_rows": _sample_rows(df, 5),
        "license": "Apache-2.0",
        "notes": "2.4M URL rows + ~911k feature rows (URL source list: Moz, PhishTank, Kaggle, PhishDataset, JPCERT, Discord phishing); README warns ~10–15% Kaggle labels may be mislabelled; good scale but label-noise caveat.",
    }


def discover_dbpedia14() -> dict:
    p = CACHE / "dbpedia14_test.parquet"
    url = "https://hf-mirror.com/datasets/fancyzhx/dbpedia_14/resolve/refs%2Fconvert%2Fparquet/dbpedia_14/test/0000.parquet"
    if not p.exists():
        p.write_bytes(_get_range(url, 10**9))
    df = pd.read_parquet(p)
    lc = df["label"].value_counts()
    return {
        "name": "fancyzhx/dbpedia_14",
        "source": "https://huggingface.co/datasets/fancyzhx/dbpedia_14",
        "download_url": url,
        "sampled_file": "test.parquet full (70,000 rows) via local cache",
        "rows": {"train": 560000, "test": len(df)},
        "fields": ["title (str)", "content (str)", "label (int, 0..13)"],
        "label_cardinality": int(df["label"].nunique()),
        "label_counts_test": {str(int(k)): int(v) for k, v in lc.sort_index().items()},
        "missing": {c: int(df[c].isna().sum()) for c in df.columns},
        "sample_rows": _sample_rows(df, 5),
        "license": "CC BY-SA 3.0",
        "notes": "DBpedia ontology 14-class topic classification (560k/70k); clean title+content; likely easy for TF-IDF/BERT (limited headroom) but excellent taxonomy/semantic labels for tag-growth experiments.",
    }


def discover_civil_comments() -> dict:
    url = "https://hf-mirror.com/datasets/google/civil_comments/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet"
    f = HTTPRangeFile(url)
    pf = pq.ParquetFile(f)
    md = pf.metadata
    cols = ["text", "toxicity", "severe_toxicity", "obscene", "threat", "insult",
            "identity_attack", "sexual_explicit"]
    # test has 98 small row groups (~215KB each); read ~12 groups as sample
    chunks = []
    for i, b in enumerate(pf.iter_batches(batch_size=2048, columns=cols)):
        chunks.append(b.to_pandas())
        if i >= 3:
            break
    df = pd.concat(chunks, ignore_index=True)
    label_cols = cols[1:]
    rates = {c: round(float((df[c] >= 0.5).mean()), 4) for c in label_cols}
    return {
        "name": "google/civil_comments",
        "source": "https://huggingface.co/datasets/google/civil_comments",
        "download_url": url,
        "sampled_file": "test parquet via HTTP range: first 4 batches (~8k rows, 8 columns)",
        "rows": {"train": 1804874, "validation": 97320, "test": int(md.num_rows)},
        "fields": ["text (str)", "8 float32 labels: toxicity, severe_toxicity, obscene, threat, insult, identity_attack, sexual_explicit"],
        "label_cardinality": 8,
        "positive_rates_sample_ge_0.5": rates,
        "missing": {c: int(df[c].isna().sum()) for c in cols},
        "sample_rows": _sample_rows(df[["text", "toxicity", "obscene", "insult"]], 5),
        "license": "CC0-1.0",
        "notes": "1.8M train / 97k val / 97k test comments; 8 toxicity attributes; human-annotated (Civil Comments/Jigsaw); text-only comments; multi-label/multi-task semantic risk tagging; strong headroom (TF-IDF baseline ~0.85-0.9 AUC, transformer ~0.93-0.95).",
    }


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    out = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "datasets": {},
        "excluded": [
            {"name": "fancyzhx/ag_news", "reason": "license unknown on HF; 4-class news topic is easy (~0.90+ keyword/TF-IDF baselines) => limited headroom; no semantic taxonomy beyond 4 classes"},
            {"name": "VALUABLY-net/iab-taxonomy-multilang-content", "reason": "data files are large CSV (train 150MB/val 17MB) and license CC BY-SA 4.0 derivative; 392 fine labels; kept as backup only (not sampled)"},
            {"name": "Kaggle 12M Website Domains / Malicious URLs", "reason": "Kaggle requires login/API auth; mirrored equivalents sampled here (bedead/website-industry-13m; FredZhang7/malicious-website-features-2.4M)"},
            {"name": "surajshelke/malicious_url, EustassKidman/malicious-url", "reason": "HF repo tree contains only README/.gitattributes (no data files)"},
            {"name": "AmazonScience/massive", "reason": "per-language size ~19.5k (60 intents), data loader script / S3 rather than direct parquet; kept as optional small/medium multilingual backup"},
            {"name": "TheBritishLibrary/web_archive_classification", "reason": "license 'other' and 10k–100k size; lower priority than CC-licensed candidates"},
        ],
    }
    for fn in [discover_curlie, discover_banking77, discover_iab_news, discover_phiusiil,
               discover_bedead, discover_fredzhang, discover_dbpedia14, discover_civil_comments]:
        t = time.time()
        try:
            r = fn()
            out["datasets"][r["name"]] = r
            print(f"ok {r['name']} ({time.time()-t:.1f}s)", flush=True)
        except Exception as e:
            out["datasets"][fn.__name__] = {"error": repr(e)}
            print(f"ERR {fn.__name__}: {e!r}", flush=True)
    out["runtime_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"wrote {OUT} ({out['runtime_s']}s)")


if __name__ == "__main__":
    main()

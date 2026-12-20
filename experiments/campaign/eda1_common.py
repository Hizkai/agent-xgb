"""Shared helpers for campaign Round-1 EDA (EDA_1).

Discipline: every labelled statistic in this package reads ``flag`` from the
``train`` split only. Test/OOT are only ever touched through unlabeled event
fields (counts, hosts, paths, timestamps).
"""

from __future__ import annotations

import codecs
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import hypergeom, mannwhitneyu

from agentxgb.data import CACHE_DIR, load_labels

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "campaign"
SPLITS = ("train", "test", "oot")

TOKEN_RE = re.compile(r"^(.*?)(\d*)\.([A-Za-z0-9]+)$")
DIGITS_RE = re.compile(r"\d+$")


def split_path(split: str) -> Path:
    return CACHE_DIR / f"events_{split}.parquet"


def train_labels() -> pl.DataFrame:
    """``(sample_id, flag)`` for train only (test/oot labels are never read)."""
    return load_labels("train")


def train_pos_set() -> set[str]:
    lab = train_labels()
    return set(lab.filter(pl.col("flag") == 1)["sample_id"])


def rot13(text: str) -> str:
    return codecs.decode(text, "rot13")


def parse_path(path: str) -> dict:
    """Parse a URL path into structural parts.

    Observed generator shapes:
      * ``/<Title>/<word>/<ROT13 token><digits>.<ext>``  (standard)
      * ``/<ROT13 token><digits>.<ext>``                 (root token, e.g. WboUhagvat)
      * ``/<dir>/<ROT13 token><digits>.<ext>``           (e.g. /hotjobs/WboUhagvat)
      * ``/<dir>/.../<special token><digits>.<ext>``     (e.g. wikileaks Story)
      * ``/<Title>/<word>/p``                            (placeholder, no token)
    """
    segs = [s for s in path.split("/") if s]
    out = {
        "pattern": "other",
        "segments": segs,
        "title": None,
        "mid": None,
        "tok_raw": None,
        "tok_dec": None,
        "ext": None,
        "n_segments": len(segs),
    }
    if not segs:
        return out
    last = segs[-1]
    if last == "p":
        out["pattern"] = "placeholder_p"
        return out
    m = TOKEN_RE.match(last)
    if m:
        raw, digits, ext = m.group(1), m.group(2), m.group(3)
        out["tok_raw"] = raw
        out["tok_dec"] = rot13(raw)
        out["ext"] = ext
        if len(segs) == 3:
            out["pattern"] = "standard"
            out["title"] = segs[0]
            out["mid"] = segs[1]
        else:
            out["pattern"] = f"len{len(segs)}"
            if len(segs) >= 2:
                out["title"] = segs[0]
            if len(segs) >= 3:
                out["mid"] = segs[-2]
    else:
        # token without extension/digits (e.g. .../nvegeniryp)
        raw = DIGITS_RE.sub("", last)
        if raw and raw.isalpha():
            out["tok_raw"] = raw
            out["tok_dec"] = rot13(raw)
            out["pattern"] = "no_ext"
            if len(segs) >= 2:
                out["title"] = segs[0]
            if len(segs) >= 3:
                out["mid"] = segs[-2]
        else:
            out["pattern"] = "other"
    return out


def load_user_paths(split: str) -> pl.DataFrame:
    """Unique ``(sample_id, host, path)`` rows (presence, not event counts)."""
    ev = pl.scan_parquet(split_path(split))
    return ev.select(["sample_id", "host", "path"]).unique().collect()


def load_path_table(split: str) -> pl.DataFrame:
    """Unique ``(host, path)`` with parsed columns (no labels)."""
    ev = pl.scan_parquet(split_path(split))
    df = ev.select(["host", "path"]).unique().collect()
    parsed = [parse_path(p) for p in df["path"].to_list()]
    return df.with_columns(
        [
            pl.Series("pattern", [x["pattern"] for x in parsed]),
            pl.Series("title", [x["title"] for x in parsed]),
            pl.Series("mid", [x["mid"] for x in parsed]),
            pl.Series("tok_raw", [x["tok_raw"] for x in parsed]),
            pl.Series("tok_dec", [x["tok_dec"] for x in parsed]),
            pl.Series("ext", [x["ext"] for x in parsed]),
            pl.Series("n_segments", [x["n_segments"] for x in parsed]),
        ]
    )


def load_events(split: str, columns: list[str] | None = None) -> pl.LazyFrame:
    lf = pl.scan_parquet(split_path(split))
    if columns:
        lf = lf.select(columns)
    return lf


def auc_from_scores(y: np.ndarray, score: np.ndarray) -> float:
    """Rank-based ROC-AUC; direction is 'higher score -> positive'."""
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    if y.min() == y.max():
        return 0.5
    if np.all(score == score[0]):
        return 0.5
    try:
        u = mannwhitneyu(score[y == 1], score[y == 0], alternative="two-sided")
        return float(u.statistic / (y.sum() * (len(y) - y.sum())))
    except ValueError:
        return 0.5


def hypergeom_p(n_pos: int, n_users: int, n_total: int = 2000, n_pos_total: int = 99) -> float:
    """P(>= n_pos positives observed | n_users sampled from n_total with n_pos_total)."""
    if n_users <= 0:
        return 1.0
    return float(hypergeom.sf(n_pos - 1, n_total, n_pos_total, n_users))


def write_json(name: str, payload: dict) -> Path:
    import json

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    return path


# ---------------------------------------------------------------------------
# ROT13 word splitter (for component-level token semantics)
# ---------------------------------------------------------------------------
_COMPOUND_HINTS = [
    "security",
    "virtualmachine",
    "virtualprivatenetwork",
    "wideareanetwork",
    "computeraidedmanufacturing",
    "huntingstand",
    "fieldhockey",
    "countrymusic",
    "internettax",
    "workmenscompensation",
    "digitalscrapbooking",
    "seeingeye",
    "email",
    "emailsupport",
    "espn",
    "wpga",
    "xml",
    "html",
    "ipod",
    "linux",
    "yoga",
    "fatique",
    "bushwacking",
    "veggingout",
    "onlineshopping",
    "realitytv",
    "howtotv",
    "infomercial",
    "non-fiction",
    "c++",
    "bluecollar",
    "halloffame",
    "grossdomesticproduct",
    "balancesheet",
    "cashflow",
    "sixsigma",
    "ganttchart",
    "firstaid",
    "helpdesk",
    "internetmarketing",
    "socialnetworking",
    "softwaredevelopment",
    "softwareasaservice",
    "professionalhockey",
    "professionalfootball",
    "collegefootball",
    "collegehockey",
    "motorcycleracing",
    "autorepair",
    "autobodyrepair",
    "autoenginerepair",
    "autorestoration",
    "autowaxing",
    "snowmobile",
    "windsurfing",
    "kitesurfing",
    "icefishing",
    "flyfishing",
    "biggamefishing",
    "deepseafishing",
    "saltwaterfishing",
    "freshwaterfishing",
    "baitcasting",
    "spincasting",
    "deerhunting",
    "bearhunting",
    "rabbithunting",
    "quailhunting",
    "foxhunting",
    "bowhunting",
    "trailriding",
    "dirtriding",
    "horsebackriding",
    "bicycletouring",
    "bicycleracing",
    "bicyclecrosscountry",
    "crosscountryskiing",
    "freestyleskiing",
    "skiingtechniques",
    "skilift",
    "skiboots",
    "skilodge",
    "skitrip",
    "snowboarding",
    "skateboarding",
    "rollerblading",
    "ice skating".replace(" ", ""),
    "figureskating",
    "speedskating",
    "scubadiving",
    "snorkeling",
    "orienteeering".replace("ee", "e"),
    "mountaineering",
    "rockclimbing",
    "iceclimbing",
    "bouldering",
    "spelunking",
    "backpacking",
    "campgrounds",
    "campground",
    "campcooking",
    "campsitesafety",
    "campfire",
    "sleepingbag",
    "hikingboots",
    "hikinggear",
    "hikingtrails",
    "huntinggear",
    "huntinglodge",
    "huntinglodges",
    "huntingdecoys",
    "treestand",
    "treestands",
    "deerstand",
    "equestrianvaulting",
    "horseshows",
    "horseracing",
    "harnessracing",
    "teamroping",
    "barrelracing",
    "yakpolo",
    "bikepolo",
    "canoepolo",
    "kayakpolo",
    "waterpolo",
    "watersports",
    "boatslip",
    "boatlock",
    "boatfender",
    "boatsafety",
    "boatracing",
    "boatingrules",
    "boatingperiodicals",
    "boatlicense",
    "travelagency",
    "travelguide",
    "travelitinerary",
    "airtravel",
    "autodetailing",
    "motorbike".replace("bike", "bike"),
]

_LEXICON_CACHE: set[str] | None = None


def word_lexicon() -> set[str]:
    """English dictionary (web2/web2a) + inflections + domain compounds."""
    global _LEXICON_CACHE
    if _LEXICON_CACHE is not None:
        return _LEXICON_CACHE
    words: set[str] = set()
    for fname in ("/usr/share/dict/web2", "/usr/share/dict/web2a"):
        p = Path(fname)
        if not p.exists():
            continue
        for line in p.read_text(errors="ignore").splitlines():
            w = line.strip().lower()
            if w.isalpha() and 2 <= len(w) <= 30:
                words.add(w)
    words.update(_COMPOUND_HINTS)
    base = list(words)
    for w in base:
        if len(w) >= 3:
            for suf in ("s", "es", "ed", "ing", "er", "ers", "ly", "ness", "ment", "tion", "sion", "al", "ic", "y", "ies"):
                cand = w + suf
                if len(cand) <= 30:
                    words.add(cand)
    for w in base:
        if w.endswith("e") and len(w) >= 4:
            for suf in ("ing", "ed", "er", "ers"):
                words.add(w[:-1] + suf)
    _LEXICON_CACHE = words
    return words


def split_token(tok: str) -> list[str]:
    """Greedy minimum-piece DP segmentation of a decoded ROT13 token."""
    words = word_lexicon()
    t = tok.lower()
    n = len(t)
    if n == 0:
        return []
    inf = 10**9
    best = [inf] * (n + 1)
    back = [-1] * (n + 1)
    best[0] = 0
    for i in range(1, n + 1):
        for j in range(max(0, i - 30), i):
            if best[j] + 1 < best[i] and t[j:i] in words:
                best[i] = best[j] + 1
                back[i] = j
    if best[n] >= inf:
        return [t]
    out: list[str] = []
    i = n
    while i > 0:
        j = back[i]
        out.append(t[j:i])
        i = j
    return out[::-1]


def token_components(tokens: list[str]) -> dict[str, set[str]]:
    """Map component -> set of tokens containing it (cache-friendly)."""
    cache: dict[str, list[str]] = {}
    comp_to_tokens: dict[str, set[str]] = defaultdict(set)
    for t in tokens:
        if t not in cache:
            cache[t] = split_token(t)
        for c in set(cache[t]):
            comp_to_tokens[c].add(t)
    return comp_to_tokens


def bootstrap_auc_ci(y: np.ndarray, score: np.ndarray, n_boot: int = 200, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI for AUC (user-level resampling)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    score = np.asarray(score)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        vals.append(auc_from_scores(y[idx], score[idx]))
    if not vals:
        return (float("nan"), float("nan"))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))

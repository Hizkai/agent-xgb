"""C3 exploration step 1 — the semantic space of CERT r5.2 paths (train only).

Builds the unit table ``(host, path)`` of train with the train flag (allowed:
train labels), decodes the ROT13 tokens of every path segment and writes

* ``.cache/campaign/c3_units_train.parquet``  — unit table with decoded tokens
* ``results/campaign/c3_token_inventory.json`` — decoded word inventory + label stats

Run: ``uv run python -m experiments.campaign.c3_explore``
"""

from __future__ import annotations

import codecs
import collections
import json
import math
import re
from pathlib import Path

import polars as pl

from agentxgb import data

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache" / "campaign"
OUT = ROOT / "results" / "campaign"

GENERIC = re.compile(r"^/(?P<title>[^/]+)/(?P<word>[^/]+)/(?P<tok>[A-Za-z][A-Za-z+\-]*)(?P<num>\d+)\.(?P<ext>[a-z]+)$")
WORDS_PATH = Path("/usr/share/dict/words")


def rot13(s: str) -> str:
    return codecs.encode(s, "rot_13")


def load_words() -> set[str]:
    if WORDS_PATH.exists():
        return {w.strip().lower() for w in WORDS_PATH.read_text().splitlines() if w.strip().isalpha()}
    return set()


def segment(text: str, words: set[str], min_len: int = 3) -> list[str]:
    """Greedy longest-match segmentation of a concatenated lowercase string."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        best = None
        for j in range(min(n, i + 24), i + min_len - 1, -1):
            cand = text[i:j]
            if cand in words:
                best = cand
                break
        if best is None:
            # single unknown char: attach to previous piece or skip
            i += 1
            continue
        out.append(best)
        i += len(best)
    return out


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    words = load_words()
    print(f"dictionary words: {len(words)}")

    lab = data.load_labels("train")
    pos = set(lab.filter(pl.col("flag") == 1)["sample_id"].to_list())
    print(f"train users: {lab.height}, positives: {len(pos)}")

    ev = data.scan_events("train").with_columns(pl.col("sample_id").is_in(sorted(pos)).alias("is_pos"))
    units = (
        ev.group_by(["host", "path"])
        .agg(
            pl.len().alias("n_events"),
            pl.col("sample_id").n_unique().alias("n_users"),
            pl.col("is_pos").sum().alias("n_pos_events"),
            pl.col("sample_id").filter(pl.col("is_pos")).n_unique().alias("n_pos_users"),
        )
        .sort(["host", "path"])
        .collect()
    )
    print(f"units: {units.height}")

    rows = []
    for host, path, n_ev, n_u, n_pe, n_pu in units.iter_rows():
        segs = path.strip("/").split("/")
        m = GENERIC.match(path)
        rec = {
            "host": host, "path": path, "n_events": n_ev, "n_users": n_u,
            "n_pos_events": n_pe, "n_pos_users": n_pu,
            "generic": bool(m), "n_seg": len(segs),
        }
        if m:
            tok = m.group("tok")
            dec = rot13(tok)
            rec.update(title=m.group("title"), word=m.group("word"), tok=tok, dec=dec,
                       ext=m.group("ext"), num_len=len(m.group("num")))
            rec["dec_words"] = " ".join(segment(re.sub(r"[-+]", " ", dec), words))
            rec["title_rot13"] = rot13(m.group("title"))
            rec["word_rot13"] = rot13(m.group("word"))
        else:
            rec.update(title=None, word=None, tok=None, dec=None, ext=None, num_len=None,
                       dec_words="", title_rot13=None, word_rot13=None)
            # decode every alpha run of the whole path
            runs = re.findall(r"[A-Za-z]{3,}", path)
            rec["all_rot13"] = " ".join(f"{r}->{rot13(r)}" for r in runs)
        rows.append(rec)

    df = pl.DataFrame(rows, infer_schema_length=None)
    df.write_parquet(CACHE / "c3_units_train.parquet")

    # ---- inventory of decoded words ------------------------------------
    wc: dict[str, dict] = collections.defaultdict(lambda: {"units": 0, "events": 0, "users": 0, "pos_users": 0,
                                                           "pos_events": 0, "hosts": set()})
    for r in rows:
        for w in set((r.get("dec_words") or "").split()):
            d = wc[w]
            d["units"] += 1
            d["events"] += r["n_events"]
            d["pos_events"] += r["n_pos_events"]
            d["hosts"].add(r["host"])
    cand_words = set(wc)
    print(f"decoded words: {len(wc)}")

    unit_word = pl.DataFrame(
        {"host": [r["host"] for r in rows for _ in (r.get("dec_words") or "").split()],
         "path": [r["path"] for r in rows for _ in (r.get("dec_words") or "").split()],
         "word": [w for r in rows for w in (r.get("dec_words") or "").split()]},
        schema={"host": pl.String, "path": pl.String, "word": pl.String},
    ).unique()
    user_unit = (
        data.scan_events("train")
        .select(["sample_id", "host", "path"])
        .group_by(["sample_id", "host", "path"])
        .len()
        .collect()
    )
    print(f"user-unit rows: {user_unit.height}")
    uw = (
        user_unit.join(unit_word, on=["host", "path"], how="inner")
        .select(["sample_id", "word"])
        .unique()
        .with_columns(pl.col("sample_id").is_in(sorted(pos)).alias("is_pos"))
    )
    agg = uw.group_by("word").agg(
        pl.len().alias("users"),
        pl.col("is_pos").sum().alias("pos_users"),
    )
    user_words = {r["word"]: r["users"] for r in agg.iter_rows(named=True)}
    user_pos_words = {r["word"]: r["pos_users"] for r in agg.iter_rows(named=True)}
    n_users = lab.height
    n_pos = len(pos)
    inv = []
    for w in sorted(cand_words):
        d = wc[w]
        nu = int(user_words.get(w, 0))
        npu = int(user_pos_words.get(w, 0))
        prec = npu / nu if nu else 0.0
        base = n_pos / n_users
        # one-sided Fisher exact (enrichment)
        a, b = npu, nu - npu
        c, cc = n_pos - npu, (n_users - nu) - (n_pos - npu)
        p = _fisher_greater(a, b, c, cc)
        inv.append({"word": w, "units": d["units"], "n_hosts": len(d["hosts"]), "events": d["events"],
                    "users": nu, "pos_users": npu, "precision": prec, "lift": prec / base,
                    "recall": npu / n_pos, "p_fisher": p})
    inv.sort(key=lambda r: (r["p_fisher"], -r["users"]))
    (OUT / "c3_token_inventory.json").write_text(json.dumps(
        {"n_users": n_users, "n_pos": n_pos, "base_rate": n_pos / n_users, "words": inv}, indent=1))
    print("top enriched decoded words (train, user level):")
    for r in inv[:40]:
        print(f"  {r['word']:<24} users={r['users']:<5} pos={r['pos_users']:<3} prec={r['precision']:.3f} "
              f"lift={r['lift']:.2f} p={r['p_fisher']:.4f} units={r['units']}")

    # ---- non-generic (special) paths -----------------------------------
    special = df.filter(~pl.col("generic"))
    print(f"\nnon-generic units: {special.height}")
    with open(OUT / "c3_special_units.txt", "w") as f:
        for r in special.sort("n_events", descending=True).iter_rows(named=True):
            line = (f"{r['host']:<28} {r['path']:<110} ev={r['n_events']:<8} users={r['n_users']:<5} "
                    f"pos_users={r['n_pos_users']:<4} {r.get('all_rot13') or ''}")
            print(line)
            f.write(line + "\n")


def _log_choose(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _fisher_greater(a: int, b: int, c: int, d: int) -> float:
    """One-sided Fisher exact p (P(X >= a)) for the 2x2 table [[a,b],[c,d]]."""
    n = a + b + c + d
    r1 = a + b
    c1 = a + c
    p = 0.0
    x = a
    while x <= min(r1, c1):
        p += math.exp(_log_choose(r1, x) + _log_choose(n - r1, c1 - x) - _log_choose(n, c1))
        x += 1
    return min(1.0, p)


if __name__ == "__main__":
    main()

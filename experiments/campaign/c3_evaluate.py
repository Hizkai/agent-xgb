"""C3 evaluation — single-predicate / single-feature evaluation of the v2
semantic set on **train** (train flag only), plus unlabeled coverage on
test / oot (unit tables only, no flag).

Outputs
-------
``results/campaign/c3_eval_v2.json``   machine-readable table
``docs/campaign/semantics_v2.json``    the predicate spec (via ``semantics_v2.save_spec``)

Run: ``uv run python -m experiments.campaign.c3_evaluate``
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from agentxgb import data, evaluation
from agentxgb import taxonomy as tx
from experiments.campaign import semantics_v2 as sv

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache" / "campaign"
OUT = ROOT / "results" / "campaign"


def _log_choose(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def fisher_greater(a: int, b: int, c: int, d: int) -> float:
    n, r1, c1 = a + b + c + d, a + b, a + c
    p, x = 0.0, a
    while x <= min(r1, c1):
        p += math.exp(_log_choose(r1, x) + _log_choose(n - r1, c1 - x) - _log_choose(n, c1))
        x += 1
    return min(1.0, p)


def bh(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    q = np.empty(m)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        prev = min(prev, pvals[i] * m / (rank + 1))
        q[i] = prev
    return q.tolist()


def user_unit(split: str) -> pl.DataFrame:
    return (data.scan_events(split).select(["sample_id", "host", "path"])
            .group_by(["sample_id", "host", "path"]).agg(pl.len().alias("n")).collect())


def tag_user_stats(uu: pl.DataFrame, uh: pl.DataFrame, tag_ids: list[str]) -> pl.DataFrame:
    """Per (tag, user): hit (0/1) and event count."""
    hit_cols = [tx.hit_column(t) for t in tag_ids]
    j = uu.join(uh.select(["host", "path", *hit_cols]), on=["host", "path"], how="left")
    j = j.with_columns([pl.col(c).fill_null(False) for c in hit_cols])
    long = j.unpivot(index=["sample_id", "n"], on=hit_cols, variable_name="hit_col", value_name="hit")
    long = long.filter(pl.col("hit"))
    return (long.with_columns(pl.col("hit_col").str.strip_prefix("hit::").alias("tag"))
            .group_by(["tag", "sample_id"]).agg(pl.col("n").sum().alias("count")))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    lab = data.load_labels("train").sort("sample_id")
    users = lab["sample_id"].to_list()
    y = lab["flag"].to_numpy().astype(int)
    n_users, n_pos = len(users), int(y.sum())
    base = n_pos / n_users
    pos_set = set(lab.filter(pl.col("flag") == 1)["sample_id"].to_list())

    hosts = sorted(data.host_vocab("train", top_n=10**6))
    inv = json.loads((OUT / "c3_token_inventory.json").read_text())
    word_inv = {w["word"]: w["units"] for w in inv["words"]}
    seed = tx.seed_taxonomy(restrict_to_hosts=hosts)
    # decoded token -> segmented words (train unit table built by c3_explore.py)
    u_cache = pl.read_parquet(CACHE / "c3_units_train.parquet").filter(pl.col("generic"))
    token_words = {r["dec"]: (r["dec_words"] or "").split() for r in u_cache.select(["dec", "dec_words"]).iter_rows(named=True)}
    tax = sv.semantic_taxonomy_v2(restrict_to_hosts=hosts, state="active", word_inventory=word_inv,
                                  token_words=token_words)
    print(f"seed nodes={len(seed)} v2 taxonomy nodes={len(tax)} blocked={tax.meta['v2_blocked_sensitive']}")
    preds = {p.id: p for p in sv.all_predicates(word_inv, token_words)}
    v2_ids = [i for i in preds if i in tax.nodes]
    seed_ids = seed.feature_tags()
    seed_shadow = [i for i in seed.nodes if i not in seed_ids and i not in preds]
    tag_ids = sorted({*v2_ids, *seed_ids, *seed_shadow})
    print(f"evaluating {len(v2_ids)} v2 predicates + {len(seed_ids)} seed leaves + {len(seed_shadow)} seed shadow")

    # ---- train ---------------------------------------------------------
    units = tx.unit_table(data.scan_events("train"))
    uh = tax.match_units(units.select("host", "path"), tag_ids)
    uu = user_unit("train")
    tus = tag_user_stats(uu, uh, tag_ids)
    unit_stats = {}
    for t in tag_ids:
        h = units.join(uh.select(["host", "path", tx.hit_column(t)]), on=["host", "path"], how="left")
        h = h.filter(pl.col(tx.hit_column(t)).fill_null(False))
        unit_stats[t] = {"units": h.height, "hosts": h["host"].n_unique(), "events": int(h["n_events"].sum())}

    # ---- unlabeled coverage on test / oot ------------------------------
    cover: dict[str, dict[str, int]] = {}
    for split in ("test", "oot"):
        u_s = tx.unit_table(data.scan_events(split))
        uh_s = tax.match_units(u_s.select("host", "path"), tag_ids)
        uu_s = user_unit(split)
        t_s = tag_user_stats(uu_s, uh_s, tag_ids)
        cnt = t_s.group_by("tag").agg(pl.len().alias("users"))
        cover[split] = {r["tag"]: int(r["users"]) for r in cnt.iter_rows(named=True)}
        print(f"{split}: units={u_s.height} users={uu_s['sample_id'].n_unique()}")

    # ---- per-tag statistics --------------------------------------------
    rows = []
    hit_mat: dict[str, np.ndarray] = {}
    for t in tag_ids:
        sub = tus.filter(pl.col("tag") == t)
        hit = np.zeros(n_users, dtype=float)
        cnt = np.zeros(n_users, dtype=float)
        idx = {u: i for i, u in enumerate(users)}
        for sid, c in sub.select(["sample_id", "count"]).iter_rows():
            hit[idx[sid]] = 1.0
            cnt[idx[sid]] = c
        hit_mat[t] = hit
        nu = int(hit.sum())
        npu = int(sum(1 for sid in sub["sample_id"].to_list() if sid in pos_set))
        a, b, c_, d = npu, nu - npu, n_pos - npu, (n_users - nu) - (n_pos - npu)
        prec = npu / nu if nu else 0.0
        auc_hit = evaluation.evaluate(y, hit, users)["roc_auc"] if 0 < nu < n_users else 0.5
        auc_cnt = (evaluation.evaluate(y, np.log1p(cnt), users)["roc_auc"]
                   if cnt.std() > 0 else 0.5)
        p = preds.get(t)
        rows.append({
            "id": t, "family": ("v2" if p else "seed"),
            "level": p.level if p else "seed_l1", "expected": p.expected if p else "seed",
            "units": unit_stats[t]["units"], "hosts": unit_stats[t]["hosts"], "events": unit_stats[t]["events"],
            "users": nu, "pos_users": npu, "precision": prec, "lift": prec / base if nu else 0.0,
            "recall": npu / n_pos, "coverage": nu / n_users, "broad": bool(nu / n_users > 0.5),
            "p_fisher": fisher_greater(a, b, c_, d),
            "auc_hit": auc_hit, "auc_count": auc_cnt,
            "test_users": cover["test"].get(t, 0), "oot_users": cover["oot"].get(t, 0),
            "host_agnostic": bool(p and all(m["type"] != "host_dict" for m in p.matchers)),
        })
    # BH over the v2 family
    v2_rows = [r for r in rows if r["family"] == "v2"]
    for r, q in zip(v2_rows, bh([r["p_fisher"] for r in v2_rows])):
        r["q_bh_v2"] = q
    # nearest seed tag (user-level overlap coefficient)
    for r in rows:
        best, best_ov, best_j = None, 0.0, 0.0
        h = hit_mat[r["id"]]
        for s in seed_ids:
            if s == r["id"]:
                continue
            g = hit_mat[s]
            inter = float((h * g).sum())
            ov = inter / min(h.sum(), g.sum()) if min(h.sum(), g.sum()) else 0.0
            jac = inter / float((h + g > 0).sum()) if (h + g > 0).any() else 0.0
            if ov > best_ov or (ov == best_ov and jac > best_j):
                best, best_ov, best_j = s, ov, jac
        r["nearest_seed"] = best
        r["seed_overlap_coeff"] = best_ov
        r["seed_jaccard"] = best_j

    # ---- what is left after the scenario pages? --------------------------
    scen = hit_mat["intent.scenario_page_any"] > 0
    sub = ~scen
    n_sub, n_pos_sub = int(sub.sum()), int(y[sub].sum())
    resid = []
    for r in rows:
        h = hit_mat[r["id"]][sub] > 0
        nu, npu = int(h.sum()), int(y[sub][h].sum())
        a, b, c_, d = npu, nu - npu, n_pos_sub - npu, (n_sub - nu) - (n_pos_sub - npu)
        resid.append({"id": r["id"], "users": nu, "pos_users": npu,
                      "precision": npu / nu if nu else 0.0,
                      "lift": (npu / nu) / (n_pos_sub / n_sub) if nu else 0.0,
                      "p_fisher": fisher_greater(a, b, c_, d)})
    resid.sort(key=lambda r: (r["p_fisher"], -r["users"]))
    print(f"\nnon-scenario users: {n_sub} (positives {n_pos_sub}, base {n_pos_sub / n_sub:.4f}); "
          f"smallest p among {len(resid)} tags: {resid[0]['id']} p={resid[0]['p_fisher']:.4f} "
          f"(BH q={min(1.0, resid[0]['p_fisher'] * len(resid)):.3f})")

    # ---- stem regex false positives (substring inside another word) ------
    stem_diag = {}
    dec_list = u_cache.select(["dec", "dec_words"]).unique().to_dicts()
    for pid, p in preds.items():
        if not pid.endswith(".stem"):
            continue
        rx = re.compile(p.matchers[0]["expr"])
        cat = set(sv.WORD_CATEGORIES[pid.rsplit(".", 1)[0]]["words"])
        n_hit = n_true = 0
        fp = {}
        for row in dec_list:
            if rx.search("/" + sv.rot13(row["dec"]) + "1.html"):
                n_hit += 1
                if cat & set((row["dec_words"] or "").split()):
                    n_true += 1
                else:
                    fp[row["dec"]] = fp.get(row["dec"], 0) + 1
        stem_diag[pid] = {"tokens_matched": n_hit, "tokens_true": n_true,
                          "token_precision": n_true / n_hit if n_hit else 0.0,
                          "false_positive_examples": sorted(fp)[:8]}
    for pid, dg in stem_diag.items():
        print(f"  stem {pid}: tokens matched={dg['tokens_matched']} true={dg['tokens_true']} "
              f"precision={dg['token_precision']:.2f} fp={dg['false_positive_examples'][:4]}")

    # ---- sequence / combination predicates ------------------------------
    ev_train = data.scan_events("train")
    seq = sv.sequence_features(ev_train, tax)
    seq_rows = []
    for col in sv.SEQUENCE_COLUMNS:
        vals = seq[col].to_numpy().astype(float)
        hit = (vals > 0).astype(float)
        nu = int(hit.sum())
        npu = int(y[hit > 0].sum())
        a, b, c_, d = npu, nu - npu, n_pos - npu, (n_users - nu) - (n_pos - npu)
        prec = npu / nu if nu else 0.0
        seq_rows.append({
            "id": col, "family": "v2_seq", "level": "sequence", "expected": "signal",
            "users": nu, "pos_users": npu, "precision": prec, "lift": prec / base if nu else 0.0,
            "recall": npu / n_pos, "p_fisher": fisher_greater(a, b, c_, d),
            "auc_hit": evaluation.evaluate(y, hit, users)["roc_auc"] if 0 < nu < n_users else 0.5,
            "auc_value": evaluation.evaluate(y, vals, users)["roc_auc"] if 0 < nu < n_users else 0.5,
            "mean_pos": float(vals[y == 1].mean()), "mean_neg": float(vals[y == 0].mean()),
        })
    for r, q in zip(seq_rows, bh([r["p_fisher"] for r in seq_rows])):
        r["q_bh_v2"] = q
    # unlabeled coverage of the sequence features on test / oot
    for split in ("test", "oot"):
        s = sv.sequence_features(data.scan_events(split), tax)
        for r in seq_rows:
            r[f"{split}_users"] = int((s[r["id"]].to_numpy() > 0).sum())
    seq.write_parquet(CACHE / "c3_seq_train.parquet")

    # ---- template x tag single-feature AUC (scenario tags) ----------------
    from agentxgb import features as F
    from agentxgb import loop as L

    scen_tags = [i for i in v2_ids if i.startswith("intent.")]
    tf = F.build_tag_features("train", tax, tags=scen_tags)
    tmpl = []
    for col in tf.columns:
        v = tf[col].to_numpy(dtype=float)
        ok = ~np.isnan(v)
        if ok.sum() < 50 or v[ok].std() == 0:
            continue
        # NaN (no hit) is a value, not a missing one, for a single-feature score: encode it as
        # "worse than any hit" for count-like templates and as a separate level for ratios.
        # AUC over all users with "no hit" as the lowest-risk level (NaN -> below every hit value),
        # and the conditional AUC among users who hit the tag (no imputation at all).
        score = np.where(np.isnan(v), np.nanmin(v[ok]) - 1.0, v)
        auc_within = (evaluation.evaluate(y[ok], v[ok], np.asarray(users)[ok])["roc_auc"]
                      if ok.sum() >= 30 and len(set(y[ok].tolist())) == 2 and v[ok].std() > 0 else None)
        tmpl.append({"feature": col, "auc": evaluation.evaluate(y, score, users)["roc_auc"],
                     "auc_within_hit": auc_within, "n_nonnull": int(ok.sum())})
    tmpl.sort(key=lambda r: -abs(r["auc"] - 0.5))
    print("\ntop template x scenario-tag single features (train AUC):")
    for r in tmpl[:15]:
        print(f"  {r['feature']:<62} auc={r['auc']:.3f} within_hit="
              f"{r['auc_within_hit'] if r['auc_within_hit'] is None else round(r['auc_within_hit'], 3)} "
              f"n={r['n_nonnull']}")

    # ---- model-level preview (selection-biased: tags were found on train) ---
    b0 = L.structural_features("train").reindex(users)
    seq_pd = seq.to_pandas().set_index("sample_id").reindex(users)
    yv = y.astype(int)
    preview = {}
    oofs = {}
    tf_seed = F.build_tag_features("train", seed)                      # B3 = B0 + 30 seed leaves x 9
    tf_v2 = F.build_tag_features("train", tax)                         # B0 + every active v2 leaf x 9
    for name, X in (("B0", b0),
                    ("B0+seed_leaves(B3)", pd.concat([b0, tf_seed.reindex(users)], axis=1)),
                    ("B0+v2_leaves", pd.concat([b0, tf_v2.reindex(users)], axis=1)),
                    ("B0+scenario_tags(8x9)", pd.concat([b0, tf.reindex(users)], axis=1)),
                    ("B0+scenario_tags+seq", pd.concat([b0, tf.reindex(users), seq_pd], axis=1))):
        oof = L.oof_predict(X, yv)
        oofs[name] = oof
        ev = evaluation.evaluate(yv, oof, users)
        preview[name] = {"n_cols": int(X.shape[1]), "roc_auc": ev["roc_auc"],
                         "average_precision": ev["average_precision"],
                         "recall_at_5pct": ev["recall_at_5pct"]}
        print(f"  preview {name:<28} cols={X.shape[1]:<4} OOF ROC-AUC={ev['roc_auc']:.4f} "
              f"AP={ev['average_precision']:.4f} R@5%={ev['recall_at_5pct']:.3f}")
    for name in ("B0+seed_leaves(B3)", "B0+v2_leaves", "B0+scenario_tags(8x9)", "B0+scenario_tags+seq"):
        d = evaluation.paired_delta(yv, oofs[name], oofs["B0"], users)
        preview[name]["delta_vs_B0"] = {
            "roc_auc": d["delta"]["roc_auc"], "ci": [d["ci_low"]["roc_auc"], d["ci_high"]["roc_auc"]],
            "average_precision": d["delta"]["average_precision"],
            "recall_at_5pct": d["delta"]["recall_at_5pct"]}
        print(f"  preview Δ vs B0 {name:<28} ΔAUC={d['delta']['roc_auc']:+.4f} "
              f"[{d['ci_low']['roc_auc']:+.4f}, {d['ci_high']['roc_auc']:+.4f}] "
              f"ΔAP={d['delta']['average_precision']:+.4f} ΔR@5%={d['delta']['recall_at_5pct']:+.3f}")

    res = {"n_users": n_users, "n_pos": n_pos, "base_rate": base, "n_v2": len(v2_rows),
           "v2": v2_rows, "seed": [r for r in rows if r["family"] == "seed"], "sequence": seq_rows,
           "non_scenario_subset": {"n_users": n_sub, "n_pos": n_pos_sub, "base_rate": n_pos_sub / n_sub,
                                   "tags": resid},
           "stem_regex_diagnostics": stem_diag, "template_features": tmpl, "model_preview": preview}
    (OUT / "c3_eval_v2.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    spec_path = sv.save_spec(word_inventory=word_inv, token_words=token_words)
    print("wrote", OUT / "c3_eval_v2.json", "and", spec_path)

    def show(rs, title):
        print(f"\n=== {title} ===")
        for r in sorted(rs, key=lambda r: (r["p_fisher"], -r["users"])):
            extra = f" test={r.get('test_users','-')} oot={r.get('oot_users','-')}"
            print(f"  {r['id']:<44} u={r['users']:<5} pos={r['pos_users']:<3} prec={r['precision']:.3f} "
                  f"lift={r['lift']:.2f} rec={r['recall']:.3f} p={r['p_fisher']:.4f} q={r.get('q_bh_v2', float('nan')):.3f} "
                  f"auc={r['auc_hit']:.3f}/{r['auc_count'] if 'auc_count' in r else r.get('auc_value', 0):.3f}"
                  f" seed={r.get('nearest_seed','-')}({r.get('seed_overlap_coeff', 0):.2f}){extra}")

    show(v2_rows, "v2 predicates (train)")
    show(seq_rows, "sequence / combination predicates (train)")
    show([r for r in rows if r["family"] == "seed"], "seed tags (reference)")


if __name__ == "__main__":
    main()

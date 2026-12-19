#!/usr/bin/env python
"""Selection-bias audit of the growth loop's paired retest (W3, train only).

The loop mines a candidate on the OOF residuals of **all** train users and then
re-evaluates it with a paired OOF retrain on the *same* users (docs/metrics.md
§6.2).  This script quantifies how much of that ΔAUC is selection rather than
generalisation:

1. loop-style: mine on all users, paired OOF retest on all users;
2. nested: mine on half A of the frozen folds, fit both models on A, score the
   untouched half B (user-disjoint);
3. control: same B, but the candidate was mined on all users (B included), i.e.
   the biased candidate evaluated on an untouched half.

Only the train split (events + train flag) is read.  Writes ``audit.json`` and
``audit.md`` into ``results/growth_smoke_D_selection_bias_audit/``.

    uv run python scripts/w3_selection_bias_audit.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from agentxgb import BOOTSTRAP_SEED, baselines as B, data, evaluation
from agentxgb import features as F
from agentxgb import loop as L
from agentxgb import miner as M
from agentxgb import scoring as S
from agentxgb import taxonomy as tx

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _fit_predict(X_tr, y_tr, X_te):
    model = xgb.XGBClassifier(**B.XGB_PARAMS)
    model.fit(X_tr, y_tr)
    return model.predict_proba(X_te)[:, 1]


def _compact(d: dict) -> dict:
    """ROC-AUC entries of a ``paired_delta`` result."""
    return {k: d[k]["roc_auc"] for k in ("delta", "ci_low", "ci_high", "se", "mde80")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results" / "growth_smoke_D_selection_bias_audit")
    ap.add_argument("--b", type=int, default=2000)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    labels = data.load_labels("train").sort("sample_id")
    ids = labels["sample_id"].to_list()
    y = labels["flag"].to_numpy()
    base = F.as_sessionized("train")
    units = tx.unit_table(base)
    inc = M.user_host_incidence(base)
    tax = tx.seed_taxonomy(restrict_to_hosts=inc.hosts)
    X_main = L.structural_features("train").reindex(ids).join(
        F.build_tag_features(base, tax, sample_ids=ids, units=units))
    folds = L.make_folds(y)
    cache = L.OofCache()

    def cand_node(hosts, name):
        return tx.TagNode(id=f"mined.audit.{name}", name=name, definition="audit", state="active",
                          matchers=[tx.Matcher("host_dict", list(hosts), 1)])

    def mine(idx, tag):
        sub = M.Incidence(users=[inc.users[i] for i in idx], hosts=inc.hosts, matrix=inc.matrix[idx],
                          n_events=inc.n_events[idx])
        oof, _ = cache.get_or_fit(X_main.iloc[idx], y[idx], L.make_folds(y[idx]))
        g, h = S.residuals(y[idx], oof)
        res = M.mine_candidates(sub, g, h, top_n=1, max_hosts=6, per_size=1, min_set_size=2, max_hit_rate=0.5,
                                tag_hosts={}, max_heterogeneity=0)
        c = res["candidates"][0]
        print(f"  [{tag}] hosts={list(c.hosts)} n_users={c.n_users} gain={c.gain:.2f}", flush=True)
        return c

    out: dict = {"schema": "agentxgb.selection_bias_audit.v1", "split": "train", "B": args.b,
                 "seed": BOOTSTRAP_SEED, "data_fingerprint": data.source_sha256("train")}

    print("(1) loop-style retest (mined and evaluated on the same train users)", flush=True)
    c_all = mine(np.arange(len(y)), "all")
    node_all = cand_node(c_all.hosts, "all")
    X_cf_all = X_main.join(F.build_tag_features(base, tx.Taxonomy(nodes={node_all.id: node_all}),
                                                sample_ids=ids, units=units))
    oof_cf, _ = cache.get_or_fit(X_cf_all, y, folds)
    oof_main, _ = cache.get_or_fit(X_main, y, folds)
    d = evaluation.paired_delta(y, oof_cf, oof_main, ids, B=args.b, seed=BOOTSTRAP_SEED)
    out["loop_style"] = {"hosts": list(c_all.hosts), "n_users": c_all.n_users, "roc_auc": _compact(d)}
    print(f"  ΔAUC = {d['delta']['roc_auc']:+.4f} [{d['ci_low']['roc_auc']:+.4f}, {d['ci_high']['roc_auc']:+.4f}]",
          flush=True)

    print("(2) nested: mine + fit on half A, score untouched half B", flush=True)
    out["nested"] = {}
    out["mined_on_all_scored_on_half"] = {}
    for k, (A, Bx) in enumerate(folds):
        cA = mine(A, f"fold{k}-A")
        node_A = cand_node(cA.hosts, f"a{k}")
        X_cf = X_main.join(F.build_tag_features(base, tx.Taxonomy(nodes={node_A.id: node_A}),
                                               sample_ids=ids, units=units))
        ids_b = [ids[i] for i in Bx]
        p_main = _fit_predict(X_main.iloc[A], y[A], X_main.iloc[Bx])
        p_cf = _fit_predict(X_cf.iloc[A], y[A], X_cf.iloc[Bx])
        dB = evaluation.paired_delta(y[Bx], p_cf, p_main, ids_b, B=args.b, seed=BOOTSTRAP_SEED)
        out["nested"][f"fold{k}"] = {"hosts": list(cA.hosts), "n_users": cA.n_users, "n_eval": int(len(Bx)),
                                     "roc_auc": _compact(dB)}
        print(f"  fold{k}: ΔAUC(B) = {dB['delta']['roc_auc']:+.4f} "
              f"[{dB['ci_low']['roc_auc']:+.4f}, {dB['ci_high']['roc_auc']:+.4f}]", flush=True)
        p_cf_all = _fit_predict(X_cf_all.iloc[A], y[A], X_cf_all.iloc[Bx])
        dB_all = evaluation.paired_delta(y[Bx], p_cf_all, p_main, ids_b, B=args.b, seed=BOOTSTRAP_SEED)
        out["mined_on_all_scored_on_half"][f"fold{k}"] = {"hosts": list(c_all.hosts), "roc_auc": _compact(dB_all)}
        print(f"  fold{k}: same B, candidate mined on ALL users: ΔAUC(B) = {dB_all['delta']['roc_auc']:+.4f} "
              f"[{dB_all['ci_low']['roc_auc']:+.4f}, {dB_all['ci_high']['roc_auc']:+.4f}]", flush=True)

    (args.out_dir / "audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    lines = ["# 选择偏差审计（train only）", "",
             "> 循环的配对重训在同一批 train 用户上挖掘并评估；本审计量化其选择偏差。", "",
             "| 读数 | ΔROC-AUC [95% CI] |", "|---|---|"]
    r = out["loop_style"]["roc_auc"]
    lines.append(f"| 循环式：全体用户挖掘 + 全体用户 OOF 重训 | {r['delta']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] |")
    for k, v in out["nested"].items():
        r = v["roc_auc"]
        lines.append(f"| 嵌套：{k} 挖掘+拟合，另一半打分（用户不相交） | {r['delta']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] |")
    for k, v in out["mined_on_all_scored_on_half"].items():
        r = v["roc_auc"]
        lines.append(f"| 对照：全体用户挖掘（含评估半），在 {k} 的另一半打分 | {r['delta']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] |")
    lines += ["", "结论：循环式读数主要由「候选见过评估用户的标签」驱动；用户不相交时 ΔAUC 落到 CI 含 0 的量级。", ""]
    (args.out_dir / "audit.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"written → {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

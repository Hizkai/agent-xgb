"""C3 Round 2 (optional item) — a real DSH namer pass on top of the ``struct`` baseline.

What is done here (all on the U discovery pool, train+test only):

1. ``struct`` (C4) 5-fold user-grouped OOF, seed 42 → user-level residuals
   ``g = p - y``, ``h = p(1-p)`` (mean score over the user's windows).
2. W3 miner (``agentxgb.miner.mine_candidates``) on the user × host incidence
   of the pool → anonymous host subgroups with evidence (ledger / enrichment).
3. ``agentxgb.loop.NamerClient`` (DSH ``agentxgb-namer`` preset, cached in
   ``.cache/agentxgb/namer_cache.json``) is asked to name the top mined
   subgroups, plus one hand-picked semantic candidate from C2's EDA
   (remote-access pair ``gotomeeting.com`` / ``logmein.com``).

The point is to see whether an independent semantic agent can turn the
*residual* structure of the strong baseline into a namable, auditable
predicate — not to promote anything.  Output: ``results/campaign/c3_round2_dsh.json``.

Run: ``uv run python -m experiments.campaign.c3_round2_dsh``
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from agentxgb import data, evaluation, loop as L, miner as M
from agentxgb import taxonomy as tx
from experiments.campaign import model1_features as MF
from experiments.campaign import model1_run as MR
from experiments.campaign import semantics_v2 as sv

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "campaign"


def _j(x):
    if isinstance(x, (np.floating, np.integer)):
        x = x.item()
    if isinstance(x, float) and (np.isnan(x) or np.isinf(x)):
        return None
    if isinstance(x, dict):
        return {k: _j(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_j(v) for v in x]
    if isinstance(x, pd.DataFrame):
        return x.to_dict(orient="records")
    return x


def main() -> None:
    t0 = time.time()
    st = {s: pd.read_parquet(MF._cache_path(s)).set_index("sample_id") for s in ("train", "test")}
    st = {s: df[[c for c in df.columns if c.startswith("st_")]].astype(np.float32) for s, df in st.items()}
    lab = {s: data.load_labels(s).sort("sample_id") for s in ("train", "test")}
    U = pd.concat([st["train"], st["test"]], axis=0).reset_index(drop=True)
    y = np.concatenate([lab["train"]["flag"].to_numpy(), lab["test"]["flag"].to_numpy()]).astype(int)
    users = np.concatenate([lab["train"]["sample_id"].to_numpy(), lab["test"]["sample_id"].to_numpy()])
    folds, fold_hash = MR.make_folds(y, users, 42)
    oof = MR.xgb_oof(U.to_numpy(np.float32), y, folds, MR.XGB_FIXED)
    rid = np.array([f"{u}::{s}" for u, s in zip(users, ["train"] * len(st["train"]) + ["test"] * len(st["test"]))])
    print(f"struct U OOF AUC={evaluation.evaluate(y, oof, rid)['roc_auc']:.4f} (fold hash {fold_hash})", flush=True)

    df = pd.DataFrame({"u": users, "y": y, "p": oof}).groupby("u", sort=True).agg(y=("y", "first"), p=("p", "mean"))
    inc = M.user_host_incidence(["train", "test"])
    assert inc.users == df.index.to_list(), "incidence users must match the residual frame"
    yu = df["y"].to_numpy().astype(int)
    p = df["p"].to_numpy()
    g, h = p - yu, p * (1 - p)

    mined = M.mine_candidates(inc, g, h, max_hosts=6, min_users=30, min_set_size=2, max_hit_rate=0.2,
                              top_n=6, per_size=1, pool_frac=0.05, fdr=0.01, max_heterogeneity=0)
    enr = mined["enrichment"]
    sig = enr[enr["significant"]].sort_values("q_value")
    print(f"miner: {len(mined['candidates'])} candidates; significant enriched hosts: {len(sig)}", flush=True)
    for c in mined["candidates"]:
        print(f"  cand {c.source:10s} {c.direction} n_users={c.n_users:<5} score={c.score:.4f} hosts={list(c.hosts)}", flush=True)

    existing = [{"id": p_.id, "name": p_.name, "definition": p_.definition}
                for p_ in sv.PATH_PREDICATES if p_.id in ("intent.leak_doc", "intent.keylogger_any",
                                                         "intent.job_hunt_token", "intent.scenario_page_any")]
    cands = list(mined["candidates"][:2])
    remote = M.candidate_from_hosts(inc, ["gotomeeting.com", "logmein.com"], g, h, source="eda_c2_remote")
    remote.evidence = M.host_evidence(inc, g, h, remote.hosts, enr)
    cands.append(remote)

    client = L.NamerClient(timeout_s=180.0, fallback="skip")
    results = []
    for i, c in enumerate(cands):
        payload = M.namer_payload(c, task_id=f"c3-r2-u-{i}", existing_labels=existing, playbook_rules=[])
        r = client.name(payload)
        results.append({"task_id": payload["task_id"], "hosts": list(c.hosts), "source": c.source,
                        "direction": c.direction, "n_users": c.n_users, "score": c.score,
                        "evidence": c.evidence, "namer": r.to_dict()})
        resp = r.response or {}
        print(f"  namer[{payload['task_id']}] {r.status} ({r.source}, {r.duration_s}s): "
              f"{resp.get('name') or resp.get('reason') or r.error}", flush=True)

    res = {
        "protocol": "v2 U discovery pool (train+test); struct OOF seed 42; user-level residuals",
        "fold_hash": fold_hash,
        "struct_u_auc": evaluation.evaluate(y, oof, rid)["roc_auc"],
        "residual_pool_size": int(mined["pool_mask"].sum()),
        "n_hosts": inc.n_hosts,
        "significant_enriched_hosts": sig.head(15)[["host", "a", "n_users", "enrichment", "p_value", "q_value"]]
        if len(sig) else [],
        "ledger_top_risk_up": mined["ledger"].sort_values("G").head(10)[["host", "G", "H", "n_users", "n_events"]]
        if "n_events" in mined["ledger"].columns else mined["ledger"].sort_values("G").head(10),
        "candidates": results,
        "namer_calls": client.n_calls, "namer_cache_hits": client.n_cache_hits, "namer_errors": client.n_errors,
        "runtime_s": round(time.time() - t0, 1),
    }
    (OUT / "c3_round2_dsh.json").write_text(json.dumps(_j(res), ensure_ascii=False, indent=1))
    print(f"wrote {OUT / 'c3_round2_dsh.json'} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

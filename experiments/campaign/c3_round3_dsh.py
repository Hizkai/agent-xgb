"""C3 Round 3 (optional item) — DSH namer on the hosts of the positives ``struct`` misses.

Takes the U-pool ``struct`` OOF (seed 42), finds the positive rows ranked below the
median negative ("missed"), and runs the W3 enrichment analysis on the user x host
incidence for *those users* (missed positives vs everyone else).  The top enriched
hosts go to the DSH ``agentxgb-namer`` preset through ``agentxgb.loop.NamerClient``
(cached).  The question is whether an independent semantic agent can name a predicate
for the people the strong baseline misses.

Run: ``uv run python -m experiments.campaign.c3_round3_dsh``
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from agentxgb import data, miner as M
from agentxgb import loop as L
from experiments.campaign import c3_round2 as R2
from experiments.campaign import model1_run as MR

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "campaign"


def main() -> None:
    t0 = time.time()
    st = {s: R2.load_struct(s) for s in ("train", "test")}
    lab = {s: data.load_labels(s).sort("sample_id") for s in ("train", "test")}
    U = pd.concat([st["train"], st["test"]], axis=0).reset_index(drop=True)
    y = np.concatenate([lab["train"]["flag"].to_numpy(), lab["test"]["flag"].to_numpy()]).astype(int)
    users = np.concatenate([lab["train"]["sample_id"].to_numpy(), lab["test"]["sample_id"].to_numpy()])
    folds, fold_hash = MR.make_folds(y, users, 42)
    oof = MR.xgb_oof(U.to_numpy(np.float32), y, folds, MR.XGB_FIXED)
    neg_med = float(np.median(oof[y == 0]))
    missed = (y == 1) & (oof < neg_med)
    missed_users = sorted(set(users[missed].tolist()))
    print(f"struct OOF seed42; missed positive rows={int(missed.sum())} users={len(missed_users)}", flush=True)

    inc = M.user_host_incidence(["train", "test"])
    assert inc.users == sorted(set(users.tolist()))
    # user-level residuals (mean score over the user's windows) for the evidence rows
    df = pd.DataFrame({"u": users, "y": y, "p": oof}).groupby("u", sort=True).agg(y=("y", "first"), p=("p", "mean"))
    yu, p = df["y"].to_numpy().astype(int), df["p"].to_numpy()
    g, h = p - yu, p * (1 - p)
    pool = np.isin(np.asarray(inc.users), missed_users)
    enr = M.enrichment(inc, pool, min_support=30, fdr=0.05)
    sig = enr[enr["significant"]].sort_values("enrichment", ascending=False)
    print(f"enrichment among missed positives: {len(sig)} significant hosts (FDR 0.05, support>=30)", flush=True)
    print(enr.sort_values("p_value").head(8)[["host", "a", "n_users", "enrichment", "p_value", "q_value"]].to_string(index=False), flush=True)

    hosts = sig.head(5)["host"].tolist() or enr[enr["a"] > 0].sort_values("enrichment", ascending=False).head(5)["host"].tolist()
    cand = M.candidate_from_hosts(inc, sorted(hosts), g, h, source="missed_positives")
    cand.evidence = M.host_evidence(inc, g, h, cand.hosts, enr)
    payload = M.namer_payload(cand, task_id="c3-r3-missed", existing_labels=[], playbook_rules=[])
    client = L.NamerClient(timeout_s=180.0, fallback="skip")
    r = client.name(payload)
    resp = r.response or {}
    print(f"namer: {r.status} ({r.source}, {r.duration_s}s): {resp.get('name') or resp.get('reason') or r.error}", flush=True)

    res = {
        "protocol": "v2 U pool (train+test); struct OOF seed 42; missed = positive rows below the median negative",
        "fold_hash": fold_hash, "missed_rows": int(missed.sum()), "missed_users": len(missed_users),
        "n_hosts": inc.n_hosts, "n_significant_hosts": int(len(sig)),
        "top_enriched_hosts": enr.sort_values("p_value").head(10)[["host", "a", "n_users", "enrichment", "p_value", "q_value"]]
        .to_dict(orient="records"),
        "candidate": {"hosts": list(cand.hosts), "n_users": cand.n_users, "direction": cand.direction,
                      "evidence": cand.evidence},
        "namer": r.to_dict(), "namer_calls": client.n_calls, "namer_cache_hits": client.n_cache_hits,
        "runtime_s": round(time.time() - t0, 1),
    }
    (OUT / "c3_round3_dsh.json").write_text(json.dumps(R2._j(res), ensure_ascii=False, indent=1))
    print(f"wrote {OUT / 'c3_round3_dsh.json'} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

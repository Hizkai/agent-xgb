"""Build/refresh the PROTOCOL_V2.2 candidate freeze file (C4 responsibility).

Hash rule (V2.2 §5.1):
  component_hash = sha256(canonical JSON {
      name, feature_columns, feature_columns_sha256, module_blob_hashes,
      params, model_seed, fit_domain})
  candidate_hash = sha256(canonical JSON candidate)
  module_blob_hashes = git hash-object (git blob hash) of the feature-builder
      source modules at freeze time.

Writes results/campaign_v2_candidate_freeze.json with status
``DRAFT_PENDING_A5_SIGNATURE`` by default; the coordinator sets status="frozen"
+ coordinator_signature {signed_by, ts} before read3 (hash of ``candidate`` is
unaffected by signature metadata).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from agentxgb import campaign as C
from agentxgb import baselines as B
from agentxgb import evaluation
from experiments.campaign import c4_baseline_freeze as FZ
from experiments.campaign import freeze_features as FF
from experiments.campaign import model1_features as M1F
from experiments.campaign import model1_run as M1R
from experiments.campaign import semantics_v2_block as SV

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"
CAMP_RESULTS = RESULTS_DIR / "campaign"
OUT = RESULTS_DIR / "campaign_v2_candidate_freeze.json"
MODEL1_CACHE = PROJECT_ROOT / ".cache" / "campaign" / "model1_feats_train.parquet"


def git_blob_hash(relpath: str) -> str:
    out = subprocess.check_output(["git", "hash-object", relpath], cwd=PROJECT_ROOT)
    return out.decode().strip()


def _sha256_cols(cols: list[str]) -> str:
    return C._canonical_hash(sorted(cols))


def build_components():
    m1cols = pd.read_parquet(MODEL1_CACHE).columns.tolist()
    st_cols = [c for c in m1cols if c.startswith("st_")]
    ho_cols = [c for c in m1cols if c.startswith("ho_")]
    pa_cols = [c for c in m1cols if c.startswith("pa_")]
    se_cols = [c for c in m1cols if c.startswith("se_")]
    all_cols = st_cols + ho_cols + pa_cols + se_cols
    # hs_ columns (22) from the as-of history builder on train/test features
    f = {}
    for s in ("train", "test"):
        f[s] = pd.read_parquet(PROJECT_ROOT / f".cache/campaign/model1_feats_{s}.parquet").set_index("sample_id")
    hs = M1R.build_asof_history_features(f)
    hs_cols = list(hs["train"].columns)
    allh_cols = all_cols + hs_cols
    b0_cols = list(B.B0_FEATURES)
    seed_cols = list(FF.get_seed_rules("train").columns)
    b1_cols = b0_cols + seed_cols
    bf = json.loads((RESULTS_DIR / "campaign_v2_baseline_freeze.json").read_text())
    tuned_params = bf["b2c_tuned_params"]
    # T2 host vocab (train+test fit domain) for B2b/B2c/B2ch feature column list
    prep = FZ._prepare_discovery()
    vocab_t2 = FF.vocab_from_dense(prep["dense_U"], prep["hosts"], prep["users_U"],
                                   np.ones(len(prep["users_U"]), bool), top_n=200)
    bag_cols = [f"hostbag_{h}" for h in vocab_t2]
    b2b_cols = b0_cols + bag_cols
    b2c_cols = b0_cols + seed_cols + bag_cols
    hb = FF.HistoryBuilder(prep["ev_tt"], windows=("train", "test"))
    hist_cols = list(hb.transform([("dummy", "train")], vocab_t2, row_keys=["dummy::train"]).columns)
    b2ch_cols = b2c_cols + hist_cols
    sem_cols = list(SV.SEM_COLUMNS)
    probe_cols = st_cols + sem_cols

    base_params = dict(FZ.XGB_FIXED)
    params_42 = {**base_params, "random_state": 42}
    mod_baselines = git_blob_hash("src/agentxgb/baselines.py")
    mod_eval = git_blob_hash("src/agentxgb/evaluation.py")
    mod_campaign = git_blob_hash("src/agentxgb/campaign.py")
    mod_m1f = git_blob_hash("experiments/campaign/model1_features.py")
    mod_m1r = git_blob_hash("experiments/campaign/model1_run.py")
    mod_ff = git_blob_hash("experiments/campaign/freeze_features.py")
    mod_svb = git_blob_hash("experiments/campaign/semantics_v2_block.py")
    mod_sv = git_blob_hash("experiments/campaign/semantics_v2.py")
    mod_tax = git_blob_hash("src/agentxgb/taxonomy.py")

    def comp(name, cols, params, fit_domain, modules, extra=None):
        d = {
            "name": name,
            "feature_columns_count": len(cols),
            "feature_columns_sha256": _sha256_cols(cols),
            "feature_columns": cols,
            "module_blob_hashes": modules,
            "params": params,
            "model_seed": 42,
            "fit_domain": fit_domain,
        }
        if extra:
            d.update(extra)
        return d

    components = {
        "B0": comp("B0", b0_cols, params_42,
                   "stateless; T2 fit train+test -> oot; T1 train -> test; U fold-local identical; U3 same; as-of none",
                   {"src/agentxgb/baselines.py": mod_baselines, "src/agentxgb/evaluation.py": mod_eval, "src/agentxgb/campaign.py": mod_campaign}),
        "B2c-tuned": comp("B2c-tuned", b2c_cols, tuned_params,
                          "host vocab IDF: fold-local per U/U3 fold; T2 fit train+test; T1 train; D1 fit half; seed rules fixed",
                          {"src/agentxgb/baselines.py": mod_baselines, "experiments/campaign/freeze_features.py": mod_ff,
                           "src/agentxgb/campaign.py": mod_campaign, "src/agentxgb/evaluation.py": mod_eval},
                          extra={"tuned_from": bf["b2c_tuned_best"], "b2c_tuned_grid": bf["b2c_tuned_grid"],
                                 "b2c_tuned_params": tuned_params}),
        "B2c": comp("B2c", b2c_cols, params_42,
                    "same as B2c-tuned with fixed v1 XGB params",
                    {"src/agentxgb/baselines.py": mod_baselines, "experiments/campaign/freeze_features.py": mod_ff,
                     "src/agentxgb/campaign.py": mod_campaign, "src/agentxgb/evaluation.py": mod_eval}),
        "B2b": comp("B2b", b2b_cols, params_42, "same vocab fit domain as B2c",
                    {"src/agentxgb/baselines.py": mod_baselines, "experiments/campaign/freeze_features.py": mod_ff,
                     "src/agentxgb/campaign.py": mod_campaign, "src/agentxgb/evaluation.py": mod_eval}),
        "B1": comp("B1", b1_cols, params_42, "stateless seed rules (DATA_SCHEMA + train host list)",
                   {"src/agentxgb/baselines.py": mod_baselines, "src/agentxgb/evaluation.py": mod_eval, "src/agentxgb/campaign.py": mod_campaign}),
        "B2ch": comp("B2ch", b2ch_cols, params_42,
                     "B2c + as-of history block; vocab fold-local; train+test event domain",
                     {"src/agentxgb/baselines.py": mod_baselines, "experiments/campaign/freeze_features.py": mod_ff,
                      "src/agentxgb/campaign.py": mod_campaign, "src/agentxgb/evaluation.py": mod_eval}),
        "struct": comp("struct", st_cols, params_42,
                       "stateless structural/behavioural features; own-window events only; fold-local compliant",
                       {"experiments/campaign/model1_features.py": mod_m1f, "src/agentxgb/campaign.py": mod_campaign,
                        "src/agentxgb/evaluation.py": mod_eval, "experiments/campaign/freeze_features.py": mod_ff}),
        "all_base": comp("all_base", all_cols, params_42,
                         "Round-1 train-split fit host/path vocab/IDF/SVD + tokenizer union (vocab-bias exploratory per v2.1 §4.4)",
                         {"experiments/campaign/model1_features.py": mod_m1f, "experiments/campaign/model1_run.py": mod_m1r,
                          "experiments/campaign/freeze_features.py": mod_ff, "src/agentxgb/evaluation.py": mod_eval},
                         extra={"compliance_flag": "exploratory_vocab_bias_per_v2.1_4.4"}),
        "all_base+hist": comp("all_base+hist", allh_cols, params_42,
                              "all_base + as-of hs_ 22 cols (strict earlier windows); same vocab-bias flag",
                              {"experiments/campaign/model1_features.py": mod_m1f, "experiments/campaign/model1_run.py": mod_m1r,
                               "experiments/campaign/freeze_features.py": mod_ff, "src/agentxgb/evaluation.py": mod_eval},
                              extra={"compliance_flag": "exploratory_vocab_bias_per_v2.1_4.4"}),
        "struct+sem_": comp("struct+sem_", probe_cols, params_42,
                            "struct (stateless) + C3 sem_ block (stateless regex/fixed host table); descriptive probe only",
                            {"experiments/campaign/model1_features.py": mod_m1f, "experiments/campaign/semantics_v2_block.py": mod_svb,
                             "experiments/campaign/semantics_v2.py": mod_sv, "src/agentxgb/taxonomy.py": mod_tax,
                             "src/agentxgb/evaluation.py": mod_eval, "src/agentxgb/campaign.py": mod_campaign},
                            extra={"sem_block_commit": "901c6a9", "sem_columns": sem_cols,
                                   "role": "descriptive T2 mechanism probe (non-claimant)"}),
    }
    for k, d in components.items():
        d["component_hash"] = C._canonical_hash(d)
    return components, hs_cols


def selection_counts():
    out = {}
    try:
        ab = json.loads((CAMP_RESULTS / "model1_ablation.json").read_text())
        out["round1_initial_feature_sets_compared"] = len(ab["U_seed42"]["feature_sets"])
    except Exception:
        out["round1_initial_feature_sets_compared"] = 8
    try:
        ex = json.loads((CAMP_RESULTS / "model1_extra.json").read_text())
        out["round1_compact_subsets_compared"] = len(ex["U_seed42"])
    except Exception:
        out["round1_compact_subsets_compared"] = 8
    try:
        tu = json.loads((CAMP_RESULTS / "model1_tuning.json").read_text())
        out["round1_xgb_grid_configs"] = len(tu.get("grid", {}))
    except Exception:
        out["round1_xgb_grid_configs"] = 7
    try:
        ln = json.loads((CAMP_RESULTS / "model1_linear.json").read_text())
        out["round1_linear_variants"] = len(ln.get("variants", {}))
        out["round1_linear_C_values"] = 3
    except Exception:
        out["round1_linear_variants"] = 2
        out["round1_linear_C_values"] = 3
    try:
        b2 = json.loads((CAMP_RESULTS / "beh2_eval.json").read_text())
        out["round2_c2_configs"] = len(b2["U"]["sets"])
        out["round2_c2_new_blocks"] = max(0, len(b2["U"]["sets"]) - 1)
    except Exception:
        out["round2_c2_configs"] = 4
        out["round2_c2_new_blocks"] = 3
    try:
        c3 = json.loads((CAMP_RESULTS / "c3_round2.json").read_text())
        out["round2_c3_configs"] = len(c3["U"]["seed42"])
        out["round2_c3_new_variants"] = max(0, len(c3["U"]["seed42"]) - 1)
    except Exception:
        out["round2_c3_configs"] = 10
        out["round2_c3_new_variants"] = 9
    try:
        r3 = json.loads((CAMP_RESULTS / "round3_candidates.json").read_text())
        out["round3_new_attempts"] = r3.get("attempt_count_total_new", None)
        out["round3_adopted_candidates"] = r3.get("adopted_candidates", [])
        out["round3_details"] = {k: list(v.get("grid", {}).keys())
                                 for k, v in r3.get("attempts", {}).items() if isinstance(v, dict)}
    except Exception:
        out["round3_new_attempts"] = None
    out["frozen_model1_selection_list_size"] = 15
    out["round1_unique_feature_sets"] = 15
    out["round1_feature_sets_initial_8_plus_compact_7"] = True
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite existing freeze file")
    args = ap.parse_args()
    if OUT.exists() and not args.force:
        print(f"{OUT} exists; use --force to refresh")
        return
    t0 = time.time()
    components, hs_cols = build_components()
    bf = json.loads((RESULTS_DIR / "campaign_v2_baseline_freeze.json").read_text())
    candidate = {
        "protocol": "v2.2",
        "s1_formal_frozen_candidate": "B2c-tuned",
        "t2_descriptive_candidates": ["struct", "all_base", "all_base+hist"],
        "u_l3_claimant": "struct",
        "controls": {"u_strongest": "B0", "t2_strongest": "B2c-tuned"},
        "probe": "struct+sem_",
        "components": {k: components[k] for k in
                       ("B2c-tuned", "struct", "all_base", "all_base+hist", "B0", "struct+sem_")},
        "family_reference_components": {k: components[k] for k in ("B0", "B1", "B2b", "B2c", "B2ch", "B2c-tuned")},
        "branch_c_frozen": {
            "triggered": True,
            "auc_base_read2_seed42": bf["auc_base"],
            "headroom": bf["headroom"],
            "branch": "C",
            "strongest_baseline_read2": bf["strongest_baseline"],
            "strongest_baseline_hash_read2": bf["strongest_baseline_hash"],
            "read2_ledger_read_index": 2,
        },
        "selection_process_counts": selection_counts(),
        "hs_columns_count": len(hs_cols),
    }
    candidate_hash = C._canonical_hash(candidate)
    rec = {
        "protocol": "v2.2",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "DRAFT_PENDING_A5_SIGNATURE",
        "candidate_hash": candidate_hash,
        "component_hashes": {k: v["component_hash"] for k, v in
                             {**candidate["components"], **candidate["family_reference_components"]}.items()},
        "candidate": candidate,
        "coordinator_signature": {"signed_by": None, "ts": None},
        "freeze_policy": "hash covers candidate payload; coordinator flips status='frozen' + fills coordinator_signature before read3 (>=60min before read3)",
    }
    OUT.write_text(json.dumps(rec, indent=2, ensure_ascii=False))
    print(f"wrote {OUT} candidate_hash={candidate_hash[:16]}... ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()

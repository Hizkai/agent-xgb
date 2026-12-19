"""E5 · RSI feasibility (stage B, train-only).

Per docs/validation_plan.md §3.5 and method §5.7: what the evidence supports
in this single-task PoC is **feasibility / process metrics**, not statistical
claims about RSI.  No L3 online feedback; no human adjudications exist.

Sections
--------
1. Asset versioning + rollback drill (seed taxonomy and saved round snapshot;
   version / joint_version reproducibility).
2. Case library + playbook process metrics (proposal counts, naming pass rate,
   verdict / reason breakdown, rejection-reason → playbook rule coverage,
   duplicate-proposal rate).
3. Meta-layer Boosting feasibility check: reports whether the sample is
   testable (>= ~150 proposals, >= 2 rounds, accept/reject labels).  With a
   single round / <100 proposals it is feasibility-only and we state why.
4. Judge-first calibration: requires >= 200 human adjudications (method §5.7);
   status not_run with the exact gate thresholds.
5. Strategy strengthening (cross-time / cross-task): explicitly NOT
   establishable on this dataset; recorded with reasons.

Writes results/validation_e5_rsi.json.
"""

from __future__ import annotations

import json
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from agentxgb import BOOTSTRAP_SEED, SEED, data, evaluation, rsi
from agentxgb import features as F
from agentxgb import loop as L
from agentxgb import taxonomy as tx
from experiments import common
from experiments import w3common as W


def _log(msg: str) -> None:
    W.log("E5", msg)


REASON_TO_PLAYBOOK = {
    # mapping of W3/rejection reason codes to the seed playbook rule IDs (loop.SEED_PLAYBOOK)
    "R-DUP": "R-1",
    "R-SENSITIVE": "R-2",
    "R-MATCHER": "R-3",
    "R-NAMER-ABSTAIN": "R-4",
    "R-NAMER-FALLBACK": None,   # fallback naming is not a playbook rule
    "R-PLACEBO": None,          # noise-floor rejection has no rule ID yet
    "R-CTL": None,              # same-cardinality control rejection has no rule ID yet
    "R-NOT-SELECTED": None,
}


def _load_cases(paths: list[Path]) -> tuple[list[dict], list[str]]:
    rows, used = [], []
    for p in paths:
        if not p.exists():
            continue
        used.append(str(p))
        for line in p.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows, used


def _rollback_drill(project_root: Path) -> dict:
    t0 = time.time()
    out = {"success": False}
    try:
        tax = W.train_taxonomy()
        as_of = data.source_sha256("train")
        v0 = tax.version
        j0 = tax.joint_version(F.templates_hash(), as_of)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "tax.json"
            tax.save(p)
            loaded = tx.Taxonomy.load(p)
            v1 = loaded.version
            j1 = loaded.joint_version(F.templates_hash(), as_of)
        out.update({
            "seed_version": v0, "reloaded_version": v1,
            "version_equal": bool(v0 == v1),
            "seed_joint_version": j0, "reloaded_joint_version": j1,
            "joint_version_equal": bool(j0 == j1),
            "n_nodes": len(tax),
            "featured_tags": len(tax.feature_tags()),
        })
        # also verify the saved round snapshot of the formal real-namer loop (if any)
        snap = project_root / "results" / "validation_e4_growth_loop_real_namer_nested" / "taxonomy_round_1.json"
        if snap.exists():
            loaded_round = tx.Taxonomy.load(snap)
            out["formal_loop_round1_snapshot"] = {
                "path": str(snap), "version": loaded_round.version,
                "version_equals_seed": bool(loaded_round.version == v0),
                "n_nodes": len(loaded_round),
            }
        out["success"] = bool(v0 == v1 and j0 == j1)
    except Exception as exc:  # pragma: no cover
        out["error"] = f"{type(exc).__name__}: {exc}"
    out["duration_s"] = round(time.time() - t0, 3)
    return out


def run(project_root: Path | None = None) -> dict:
    t0 = time.time()
    project_root = project_root or common.PROJECT_ROOT
    paths = [
        project_root / "results" / "growth_smoke_case_library.jsonl",
        project_root / "results" / "validation_e4_case_library.jsonl",
    ]
    rows, used_paths = _load_cases(paths)
    _log(f"loaded {len(rows)} case rows from {used_paths}")

    # ------------------------------------------------------------------
    # process metrics
    # ------------------------------------------------------------------
    verdicts = Counter(r["verdict"] for r in rows)
    naming_status = Counter((r.get("naming") or {}).get("status") for r in rows)
    naming_source = Counter((r.get("naming") or {}).get("source") for r in rows)
    reasons = Counter(rc["code"] for r in rows for rc in r.get("reasons", []))
    unique_hostsets = set()
    unique_payloads = set()
    for r in rows:
        hs = tuple(sorted(r["mined"]["hosts"]))
        unique_hostsets.add(hs)
        ph = (r.get("naming") or {}).get("prompt_hash")
        if ph:
            unique_payloads.add(ph)
    rounds = sorted({r["round"] for r in rows})
    # DSH-real naming pass rate: rows whose naming came from DSH/cache (abstain/ok)
    real_rows = [r for r in rows if (r.get("naming") or {}).get("source") in ("dsh", "cache")]
    real_ok = sum(1 for r in real_rows if (r.get("naming") or {}).get("status") == "ok")
    real_abstain = sum(1 for r in real_rows if (r.get("naming") or {}).get("status") == "abstain")
    reason_total = sum(reasons.values())
    mapped = sum(n for code, n in reasons.items() if REASON_TO_PLAYBOOK.get(code))
    reason_coverage = {
        "reason_occurrences_total": reason_total,
        "mapped_to_playbook_rule": mapped,
        "coverage_ratio": (mapped / reason_total) if reason_total else None,
        "mapping": {code: REASON_TO_PLAYBOOK.get(code) for code in reasons},
        "unmapped_reasons": sorted(code for code in reasons if not REASON_TO_PLAYBOOK.get(code)),
        "playbook_n_rules": len(L.SEED_PLAYBOOK),
    }
    process = {
        "n_case_rows": len(rows),
        "n_unique_mined_hostsets": len(unique_hostsets),
        "n_unique_prompt_hashes": len(unique_payloads),
        "rounds": rounds,
        "verdicts": dict(verdicts),
        "naming_status": dict(naming_status),
        "naming_source": dict(naming_source),
        "naming_pass_rate_dsh_real": {
            "n_real_cases": len(real_rows), "n_ok": real_ok, "n_abstain": real_abstain,
            "pass_rate": (real_ok / len(real_rows)) if real_rows else None,
            "pre_registered_target": 0.30,
            "note": "all real DSH namer responses abstained; fallback rows are NOT semantic names",
        },
        "reason_counts": dict(reasons),
        "rejection_reason_to_playbook": reason_coverage,
        "duplicate_proposal_rate": {
            "n_unique_hostsets": len(unique_hostsets), "n_case_rows": len(rows),
            "duplicate_share": (1 - len(unique_hostsets) / len(rows)) if rows else None,
        },
        "proxy_metric_failure_rate": {
            "status": "not_measurable",
            "reason": "requires expert adjudication of business value (no human labels in PoC)",
            "redline": 0.50,
        },
    }

    # ------------------------------------------------------------------
    # meta-layer feasibility
    # ------------------------------------------------------------------
    uniq = {}
    for r in rows:
        hs = tuple(sorted(r["mined"]["hosts"]))
        # choose the most informative row per host set (prefer one with proposal/evidence)
        if hs not in uniq or (r.get("proposal") is not None and uniq[hs].get("proposal") is None):
            uniq[hs] = r
    uniq_rows = list(uniq.values())
    # accepted label in this PoC: verdict == shadow / human-signed (none); proposed = fallback only
    n_shadow = sum(1 for r in uniq_rows if r["verdict"] == "shadow")
    n_proposed = sum(1 for r in uniq_rows if r["verdict"] == "proposed")
    n_rejected = sum(1 for r in uniq_rows if r["verdict"] == "rejected")
    meta_layer = {
        "n_unique_candidates": len(uniq_rows),
        "n_rounds": len(rounds),
        "label_counts": {"shadow_or_human_accepted": n_shadow, "proposed_fallback_only": n_proposed,
                         "rejected": n_rejected},
        "testable": False,
        "status": "feasibility_only",
        "reasons": [
            f"n_unique={len(uniq_rows)} < 100 (method §5.7 needs ~150 proposals for SE≈0.055)",
            f"n_rounds={len(rounds)} -> leave-one-round-out CV has no training round",
            "no human-accepted (shadow/signed) proposals: 0 positives for the accept/reject label",
        ],
        "criterion_if_testable": "permutation p < 0.05 or leave-one-round-out ranking AUC 95% CI lower > 0.5",
        "note": "the meta-layer was NOT computed; doing so would be a fabricated statistic",
    }

    # ------------------------------------------------------------------
    # judge-first calibration
    # ------------------------------------------------------------------
    judge = {
        "status": "not_run",
        "n_human_adjudications": 0,
        "gate": {"n_min": 200, "auc_min": 0.8, "ci_low_min": 0.7},
        "gate_met": False,
        "reason": ("requires >= 200 human adjudications incl. placebo negatives; none collected in the PoC "
                   "(reviewer role not wired; same-model review is a method §5.6 red line without human spot-check)"),
        "consequence": "no automated promotion; every promotion needs human sign-off (G6)",
    }

    # ------------------------------------------------------------------
    # rollback drill
    # ------------------------------------------------------------------
    rollback = _rollback_drill(project_root)

    # ------------------------------------------------------------------
    # feasibility matrix
    # ------------------------------------------------------------------
    feasibility = {
        "asset_versioning_rollback": {"status": "measured", "result": rollback},
        "case_library_playbook": {
            "status": "measured_process_metrics",
            "summary": {
                "n_case_rows": len(rows),
                "naming_pass_rate_dsh_real": process["naming_pass_rate_dsh_real"]["pass_rate"],
                "rejection_reason_playbook_coverage": reason_coverage["coverage_ratio"],
            },
        },
        "meta_layer_boosting": {"status": meta_layer["status"], "n_unique": len(uniq_rows),
                                "n_rounds": len(rounds), "testable": False},
        "judge_first_calibration": {"status": judge["status"], "n": 0, "gate_met": False},
        "product_strengthening": {
            "status": "milestone_only",
            "note": "one OOT read remains (final Go/No-Go); select-side B3 is reported in E4",
        },
        "strategy_strengthening": {
            "status": "cannot_conclude (feasibility only)",
            "reasons": [
                "single task, one train window with a single label definition",
                "test/oot users are 100% overlapping with train (no unseen-user / unseen-task population)",
                "no L3 online feedback -> no reward signal beyond L1/L2",
            ],
        },
        "hitl_invariant": {
            "auto_promotion_occurred": False,
            "note": "loop never promotes; G6 is always pending human sign-off",
        },
    }

    out = {
        "meta": {
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "stage": "B",
            "experiment": "E5 RSI feasibility",
            "metrics_version": evaluation.METRICS_VERSION,
            "seeds": {"model": SEED, "bootstrap": BOOTSTRAP_SEED},
            "splits_used": ["train"],
            "oot_reads_stage_b": 0, "test_reads_stage_b": 0,
            "case_library_paths": used_paths,
            "runtime_seconds": None,
        },
        "process_metrics": process,
        "meta_layer": meta_layer,
        "judge_first": judge,
        "rollback": rollback,
        "feasibility_matrix": feasibility,
        "verdict": {
            "rsI_established": False,
            "what_is_measured": ["asset versioning / rollback reproducibility",
                                 "case-library / playbook process metrics",
                                 f"naming pass rate (real DSH/cached responses: "
                                 f"{process['naming_pass_rate_dsh_real']['n_ok']} / "
                                 f"{process['naming_pass_rate_dsh_real']['n_real_cases']})"],
            "what_is_feasibility_only": ["meta-layer Boosting (n<100, 1 round, 0 accepted labels)",
                                         "judge-first calibration (0 human adjudications)",
                                         "strategy strengthening (single task, overlapping users)",
                                         "product strengthening (OOT final milestone only)"],
        },
    }
    out["meta"]["runtime_seconds"] = round(time.time() - t0, 1)
    common.write_json(common.RESULTS_DIR / "validation_e5_rsi.json", out)
    _log(f"wrote results/validation_e5_rsi.json")
    _log(f"cases={len(rows)} unique={len(uniq_rows)} rounds={rounds} verdicts={dict(verdicts)} "
         f"dsh_pass_rate={process['naming_pass_rate_dsh_real']['pass_rate']} "
         f"rollback_ok={rollback['success']}")
    return out


def main() -> None:
    run()


if __name__ == "__main__":
    main()

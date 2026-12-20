"""Civil Comments method freeze builder / validator (Phase 2 Round 4 confirmation).

Builds the immutable freeze file `results/campaign2/civil_method_freeze.json` for the
frozen Civil candidate v1 (B_charword_sgd + C3 civil-semantic-v1 residual stage) before
the single pristine test read.  Refuses to overwrite an existing freeze.

Validation (`validate_freeze`) checks internal hashes (freeze_hash, method_hash,
candidate component_hash, threshold vector hashes), coordinator A5 signature presence,
semantic module hash / tree columns hash, and (optionally) on-disk data fingerprints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import numpy as np
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from agentxgb import evaluation as ev  # noqa: E402
from experiments.campaign2 import civil_residual_exp as cx  # noqa: E402
from experiments.campaign2 import civil_semantic as cs  # noqa: E402
from experiments.campaign2 import curlie_harness as ch  # noqa: E402

CACHE = cx.CACHE
RESULTS = ROOT / "results" / "campaign2"
FREEZE_PATH = RESULTS / "civil_method_freeze.json"
BASELINE_FREEZE = RESULTS / "civil_baseline_freeze.json"
RESIDUAL_JSON = RESULTS / "civil_residual_v1.json"
SEMANTIC_JSON = RESULTS / "civil_semantic_v1.json"
OOF_JSON = RESULTS / "civil_oof.json"
STATE_DIR = cx.STATE_DIR

SCHEMA = "campaign2.civil.method_freeze.v1_2"
SCHEMA_V1 = "campaign2.civil.method_freeze.v1"
SCHEMA_V1_1 = "campaign2.civil.method_freeze.v1_1"
SUPERSEDED_FREEZES = [
    {
        "version": "v1",
        "freeze_hash": "f597d162c84d9807d3c449dccb4ef419d829272b0e2b8dca26d2c4b57d500cab",
        "signed_ts": "2026-12-20T12:24:32+00:00",
        "reason": ("v1 signed 48s after DECISIONS_T2 commit 248a15b, before §2.2 pre-read test dedup registry, "
                   "v1.1 scope citation and B_emb line were incorporated; never used for any test read."),
    },
    {
        "version": "v1_1",
        "freeze_hash": "1312a807c615adbf4f447f9b93ed71dcb6abddbc80957626d3f88a280c92960e",
        "signed_ts": "2026-12-20T12:31:05+00:00",
        "reason": ("v1_1 carried a preliminary B_emb 8M-only snapshot (params 813586..., val_prob 3259af..., "
                   "thresholds [0.2,0.2,0.1,0.15]); C2 then finalized the two-encoder B_emb line "
                   "(commit 9006975: 32M primary + 8M sensitivity, new artifacts/thresholds) and overwrote "
                   "those files; v1_2 re-signs with final B_emb hashes (coordinator renewed A5 at 12:40Z); "
                   "no test labels read before supersession."),
    },
]
COORD_NOTE = "re-sign for final B_emb hashes; A5 authorization renewed 2026-12-20T12:40Z"
OLD_BEMB_ENTRY = {
    "model_key": "potion-base-8M",
    "params_sha256": "813586d4e7139260b550e652af5f0ac65b3c439164b276523d6a9be0045c97b3",
    "val_prob_sha256": "3259afb2298a06560e9f1c2a49d5ca2298c57b5e021266d17a735500db9f29a2",
    "thresholds_primary": [0.2, 0.2, 0.1, 0.15],
    "status": ("preliminary 8M-only snapshot in freeze v1.1; overwritten by C2 final B_emb (commit 9006975); "
               "not used for test; superseded pre-read by final B_emb spec in this freeze"),
}

CACHE = cx.CACHE
RESULTS = ROOT / "results" / "campaign2"
FREEZE_PATH = RESULTS / "civil_method_freeze.json"
BASELINE_FREEZE = RESULTS / "civil_baseline_freeze.json"
RESIDUAL_JSON = RESULTS / "civil_residual_v1.json"
SEMANTIC_JSON = RESULTS / "civil_semantic_v1.json"
OOF_JSON = RESULTS / "civil_oof.json"
STATE_DIR = cx.STATE_DIR

SCHEMA = "campaign2.civil.method_freeze.v1_2"
SCHEMA_V1 = "campaign2.civil.method_freeze.v1"
SCHEMA_V1_1 = "campaign2.civil.method_freeze.v1_1"
SUPERSEDED_FREEZE = {
    "freeze_hash": "f597d162c84d9807d3c449dccb4ef419d829272b0e2b8dca26d2c4b57d500cab",
    "signed_ts": "2026-12-20T12:24:32+00:00",
    "reason": ("v1 was signed 48s after DECISIONS_T2 commit 248a15b (20:23:44 CST) and before DECISIONS_T2"
               " §2.2 pre-read test dedup registry, annex-civil-v1.1 scope citation and ready B_emb reference "
               "line were incorporated; superseded BEFORE any test label read (ledger 0, no test parse)."),
}
LABELS = cx.LABELS
PRIMARY = cx.PRIMARY
PRIMARY_IDX = cx.PRIMARY_IDX

TEST_FILE_NAME = "test-00000-of-00001.parquet"
TEST_BYTES = 20800265
TEST_SHA256 = "410f803ff161e7c4ba005db7de5b444cac413f4861bf056b0fd69d670d75aa08"
TEST_ROWS = 97320
DEDUP_META = RESULTS / "civil_test_dedup.json"
BEMB_JSON = RESULTS / "civil_bemb.json"
BEMB_MODEL = "potion-base-8M"
BEMB_PARAMS = CACHE / "bemb_lr_potion8m.npz"
BEMB_VAL_PROB = CACHE / "val_prob_bemb_potion8m.npy"
BEMB_TH = [0.2, 0.2, 0.1, 0.15]  # PRIMARY order toxicity, insult, obscene, identity_attack
DEDUP_MASK = CACHE / "test_dedup_keep_mask.npy"
DEDUP_ROW_INDEX = CACHE / "test_dedup_row_index.npy"
DEDUP_TEXT = CACHE / "test_dedup_text.parquet"

COORD_SIGNED_BY = "orca助手（协调者）"
COORD_NOTE = "A5 sign-off authorized in coordinator message 2026-12-20T12:22Z"


class FreezeError(Exception):
    """Raised when the freeze file is missing, malformed, or inconsistent."""


def _json_dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(ch.to_jsonable(obj), indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _sha(path: Path) -> str:
    return ch.sha256_file(Path(path))


def block_cols_sha(cols) -> str:
    """Same formula as civil_residual_exp.build_semantic_block block_columns_sha256."""
    return hashlib.sha256(json.dumps([str(c) for c in cols]).encode("utf-8")).hexdigest()


def test_handling() -> dict:
    tf = CACHE / TEST_FILE_NAME
    meta = json.loads(DEDUP_META.read_text())
    res = meta["result"]
    arts = meta["artifacts"]
    # verify pre-read label-free dedup artifacts on disk
    for key, path in (("keep_mask", DEDUP_MASK), ("row_index", DEDUP_ROW_INDEX),
                      ("dedup_text_parquet", DEDUP_TEXT)):
        if not path.exists():
            raise FreezeError(f"missing dedup artifact {path}")
        if _sha(path) != arts[key]["sha256"]:
            raise FreezeError(f"dedup artifact sha mismatch {key}")
    mask = np.load(DEDUP_MASK)
    if mask.shape != (TEST_ROWS,) or int(mask.sum()) != int(res["test_rows_after_dedup"]):
        raise FreezeError("dedup keep mask shape/sum mismatch")
    return {
        "file": TEST_FILE_NAME,
        "path": f".cache/campaign2/civil_comments/{TEST_FILE_NAME}",
        "bytes": int(tf.stat().st_size) if tf.exists() else None,
        "sha256": _sha(tf) if tf.exists() else None,
        "locked_sha256": TEST_SHA256,
        "expected_rows": TEST_ROWS,
        "downloaded": True,
        "downloaded_utc": "2026-12-20T12:20:35Z",
        "labels_read": False,
        "labels_read_note": ("raw parquet downloaded + sha256 hashed, then only the text column was "
                             "read for label-free pre-read dedup (DECISIONS_T2 §2.2); label columns are "
                             "read only after the ledger append during confirmation"),
        "source": "https://hf-mirror.com/datasets/google/civil_comments/resolve/main/data/test-00000-of-00001.parquet",
        "pre_read_dedup": {
            "rule": ("DECISIONS_T2 §2.2 / annex B §1: NFKC + lowercase + collapse whitespace exact match "
                     "vs train200k; train priority; test rows matching train200k removed unconditionally "
                     "before hash lock/read; label-free"),
            "dedup_meta_path": "results/campaign2/civil_test_dedup.json",
            "dedup_meta_sha256": _sha(DEDUP_META),
            "test_rows_raw": int(res["test_rows_raw"]),
            "test_rows_removed": int(res["test_rows_removed_matching_train200k"]),
            "test_removed_rate": float(res["test_removed_rate"]),
            "test_rows_after_dedup": int(res["test_rows_after_dedup"]),
            "removed_unique_normalized_texts": int(res["test_removed_unique_normalized_texts"]),
            "within_test_duplicate_rows": int(res["within_test_duplicate_rows"]),
            "keep_mask_sha256": arts["keep_mask"]["sha256"],
            "row_index_sha256": arts["row_index"]["sha256"],
            "dedup_text_parquet_sha256": arts["dedup_text_parquet"]["sha256"],
            "dedup_text_parquet_rows": int(arts["dedup_text_parquet"]["rows"]),
            "labels_read_for_dedup": False,
        },
    }


def build_freeze(signed_ts: str | None = None, note: str | None = None) -> dict:
    """Assemble the Civil method freeze dict (raises if hashes disagree)."""
    state = json.loads((STATE_DIR / "fit_state.json").read_text())
    baseline = json.loads(BASELINE_FREEZE.read_text())
    residual = json.loads(RESIDUAL_JSON.read_text())
    sem_json = json.loads(SEMANTIC_JSON.read_text())

    raw_cols = list(cs.SEMANTIC_COLUMNS)
    block = state["semantic"]["block"]
    tree_cols = list(block["block_columns"])
    if state["semantic"]["module_sha256"] != _sha(ROOT / "experiments/campaign2/civil_semantic.py"):
        raise FreezeError("semantic module hash changed since discovery fit")
    if state["semantic"]["module_sha256"] != sem_json["semantic_module"]["module_hash"]:
        raise FreezeError("semantic module hash differs from C3 semantic JSON")
    if block_cols_sha(tree_cols) != block["block_columns_sha256"]:
        raise FreezeError("tree columns hash mismatch")
    if len(raw_cols) != 59 or len(tree_cols) != 57:
        raise FreezeError(f"unexpected column counts raw={len(raw_cols)} tree={len(tree_cols)}")

    # ---- base thresholds / hashes
    bm = baseline["strongest_classic_baseline"]
    if bm["id"] != "B_charword_sgd":
        raise FreezeError("frozen strongest baseline is not B_charword_sgd")
    th_all7 = [float(x) for x in bm["thresholds"]]
    if th_all7 != [0.25, 0.05, 0.05, 0.05, 0.25, 0.10, 0.05]:
        raise FreezeError("unexpected base 7-target thresholds")
    th_base_primary = [th_all7[j] for j in PRIMARY_IDX]
    th_base_hash = ev.threshold_vector_hash(th_base_primary)
    if th_base_hash != state["base"]["thresholds_hash_primary"]:
        raise FreezeError("base primary thresholds hash differs from discovery state")

    # ---- candidate models / thresholds
    models = {}
    for s in (42, 43, 44):
        key = "semantic_residual" if s == 42 else f"semantic_residual_seed{s}"
        rec = state["models"][key]
        th = [float(x) for x in rec["thresholds"]]
        h = ev.threshold_vector_hash(th)
        if h != rec["thresholds_hash"]:
            raise FreezeError(f"candidate seed {s} thresholds hash mismatch")
        models[str(s)] = {
            "seed": int(s),
            "thresholds_primary": th,
            "thresholds_hash": h,
            "residual_config": {**rec["config"], "seed": int(s)},
            "val_point4_metrics": rec["point4"]["metrics"],
            "val_point_toxicity_metrics": rec["point_toxicity"]["metrics"],
            "fit_s": rec["fit_s"],
        }
    primary_th = models["42"]["thresholds_primary"]
    primary_th_hash = models["42"]["thresholds_hash"]

    residual_cfg = {
        **{k: v for k, v in state["residual_config"].items() if k != "seed"},
        "note": "ResidualStage config template; per-seed random_state = seed in candidate.models[s].residual_config",
    }

    # ---- lexical control (C4 pre-registered control)
    lex = state["models"]["lexical_control"]
    lex_meta = lex["meta"]
    lex_th = [float(x) for x in lex["thresholds"]]
    lex_th_hash = ev.threshold_vector_hash(lex_th)
    if lex_th_hash != lex["thresholds_hash"]:
        raise FreezeError("lexical thresholds hash mismatch")
    if lex_meta["n_features"] != len(tree_cols):
        raise FreezeError("lexical control budget differs from semantic tree block")
    lex_features = [m["feature"] for m in lex_meta["selected"]]

    # ---- placebo thresholds (frozen from val)
    placebo = {}
    for ps in ("42", "43", "44"):
        rec = state["models"]["placebo"][ps]
        th = [float(x) for x in rec["thresholds"]]
        h = ev.threshold_vector_hash(th)
        if h != rec["thresholds_hash"]:
            raise FreezeError(f"placebo seed {ps} thresholds hash mismatch")
        placebo[ps] = {"thresholds_primary": th, "thresholds_hash": h}

    # ---- val discovery summary (from civil_residual_v1.json)
    comps = residual["comparisons"]
    main = comps["candidate_vs_base"]
    val_summary = {
        "base_toxicity_pr_auc": residual["base"]["point_toxicity"]["metrics"]["mAP"],
        "candidate_toxicity_pr_auc": residual["models"]["semantic_residual"]["point_toxicity"]["metrics"]["mAP"],
        "delta_toxicity_pr_auc": main["toxicity"]["delta"]["mAP"],
        "delta_toxicity_pr_auc_ci": [main["toxicity"]["ci_low"]["mAP"], main["toxicity"]["ci_high"]["mAP"]],
        "delta_toxicity_pr_auc_mde80": main["toxicity"]["mde80"]["mAP"],
        "delta_4task_macro_pr_auc": main["four_task"]["delta"]["mAP"],
        "delta_4task_macro_pr_auc_ci": [main["four_task"]["ci_low"]["mAP"], main["four_task"]["ci_high"]["mAP"]],
        "delta_4task_macro_f1": main["four_task"]["delta"]["macro_f1"],
        "delta_4task_macro_f1_ci": [main["four_task"]["ci_low"]["macro_f1"], main["four_task"]["ci_high"]["macro_f1"]],
        "P3b_semantic_minus_lexical_tox_ap": comps["P3b_semantic_vs_lexical"]["toxicity"]["delta"]["mAP"],
        "P3b_semantic_minus_lexical_tox_ap_ci": [
            comps["P3b_semantic_vs_lexical"]["toxicity"]["ci_low"]["mAP"],
            comps["P3b_semantic_vs_lexical"]["toxicity"]["ci_high"]["mAP"]],
        "placebo_tox_ap_deltas": {
            s: v["tox_ap_delta"] for s, v in residual["gates"]["P3c_placebo"]["per_seed"].items()},
        "multi_seed_tox_ap_deltas": {
            s: v["tox_ap_delta"] for s, v in residual["multi_seed"]["per_seed"].items()},
        "bootstrap": residual["bootstrap"],
    }

    # ---- candidate object + hashes
    candidate = {
        "name": "civil_semantic_residual_v1",
        "primary_seed": 42,
        "seeds": [42, 43, 44],
        "base_id": "B_charword_sgd",
        "base_thresholds_primary": th_base_primary,
        "base_thresholds_hash": th_base_hash,
        "base_margin_oof_sha256": _sha(CACHE / "train200k_oof_prob_charword_sgd.npy"),
        "semantic_module_sha256": state["semantic"]["module_sha256"],
        "semantic_tree_columns_sha256": block["block_columns_sha256"],
        "residual_stage_config": residual_cfg,
        "threshold_policy": ("per-target val F1 max over grid 0.05..0.95 step 0.05; "
                             "ties -> smallest threshold (thresholds frozen from discovery val)"),
        "models": models,
        "thresholds": primary_th,
        "thresholds_hash": primary_th_hash,
        "component_hash": None,
        "val_discovery": val_summary,
    }
    comp_payload = {k: v for k, v in candidate.items()
                    if k not in ("component_hash", "val_discovery")}
    candidate["component_hash"] = ch.sha256_canonical(comp_payload)

    method = {
        "schema": "campaign2.civil.method.v1",
        "architecture": "agent semantic residual stage (XGB base_margin=logit(base_oof)) on C3 a-priori predicates",
        "dataset_family": "civil_comments (comment text risk semantics)",
        "base": {"id": "B_charword_sgd", "thresholds_hash_primary": th_base_hash},
        "semantic": {
            "module": "experiments/campaign2/civil_semantic.py",
            "version": cs.VERSION,
            "module_sha256": state["semantic"]["module_sha256"],
            "n_raw_columns": len(raw_cols),
            "tree_columns": tree_cols,
            "tree_columns_sha256": block["block_columns_sha256"],
            "rare_support_lt": 30,
        },
        "feature_interface": {
            "base_margin": "logit(base_oof) on train (C2' 3-fold OOF); logit(base full-train200k prob) on test",
            "semantic_max_cols": 60,
            "interaction_pairs": [],
            "monotone_constraints": {},
        },
        "residual_stage": residual_cfg,
        "seeds": [42, 43, 44],
        "threshold_policy": candidate["threshold_policy"],
        "primary_metric": "toxicity PR-AUC (average precision)",
    }

    # ---- final B_emb reference line (C2 commit 9006975: 32M primary + 8M sensitivity)
    bem = json.loads(BEMB_JSON.read_text())
    if bem.get("test_read") or bem.get("test_labels_read") or bem.get("test_downloaded"):
        raise FreezeError("civil_bemb.json claims test access")
    if bem.get("is_proxy") is not False or bem.get("pretrained_frozen_encoder") is not True:
        raise FreezeError("B_emb must be a real pretrained frozen encoder")
    bem_primary = bem.get("primary_model") or "potion-base-32M"
    bem_sens = "potion-base-8M" if bem_primary != "potion-base-8M" else None
    bem_models = {}
    for key, v in bem["models"].items():
        enc = v["encoder"]
        for fn, meta in enc["files"].items():
            fp_ = ROOT / enc["local_dir"] / fn
            if not fp_.exists() or _sha(fp_) != meta["sha256"]:
                raise FreezeError(f"B_emb encoder file mismatch {key}/{fn}")
        art = v["artifacts"]
        pnames = [n for n in art if n.startswith("bemb_lr_")]
        vnames = [n for n in art if n.startswith("val_prob_bemb_")]
        if len(pnames) != 1 or len(vnames) != 1:
            raise FreezeError(f"unexpected B_emb artifacts for {key}: {list(art)}")
        pf_, vf_ = CACHE / pnames[0], CACHE / vnames[0]
        if _sha(pf_) != art[pnames[0]]["sha256"] or _sha(vf_) != art[vnames[0]]["sha256"]:
            raise FreezeError(f"B_emb artifact sha mismatch {key}")
        th_all7 = [float(v["thresholds"][c]) for c in LABELS]
        th_primary = [th_all7[j] for j in PRIMARY_IDX]
        bem_models[key] = {
            "role": "primary" if key == bem_primary else "sensitivity",
            "encoder": enc,
            "params_file": f".cache/campaign2/civil_comments/{pnames[0]}",
            "params_sha256": art[pnames[0]]["sha256"],
            "val_prob_file": f".cache/campaign2/civil_comments/{vnames[0]}",
            "val_prob_sha256": art[vnames[0]]["sha256"],
            "chosen_C": float(art[pnames[0]].get("C", v["metrics"].get("C"))),
            "thresholds_all7": th_all7,
            "thresholds_hash_all7": v["thresholds_hash"],
            "thresholds_primary": th_primary,
            "thresholds_hash_primary": ev.threshold_vector_hash(th_primary),
            "val_metrics": {
                "primary_toxicity_pr_auc": v["metrics"]["primary_toxicity_pr_auc"],
                "primary_macro_pr_auc": v["metrics"]["primary_macro_pr_auc"],
                "primary_macro_f1_tuned": v["metrics"]["primary_macro_f1_tuned"],
                "primary_macro_roc_auc": v["metrics"]["primary_macro_roc_auc"],
            },
        }
    bem_body = {
        "status": "ready_reference_line_final",
        "is_proxy": False, "pretrained_frozen_encoder": True,
        "encoder_note": bem.get("encoder_note"),
        "primary_model": bem_primary, "sensitivity_model": bem_sens,
        "models": bem_models,
        "source": {
            "civil_bemb_json": "results/campaign2/civil_bemb.json",
            "civil_bemb_json_sha256": _sha(BEMB_JSON),
            "civil_bemb_md": "docs/campaign2/CIVIL_BEMB.md",
            "civil_bemb_md_sha256": _sha(ROOT / "docs/campaign2/CIVIL_BEMB.md"),
            "civil_bemb_py_sha256": _sha(ROOT / "experiments/campaign2/civil_bemb.py"),
            "c2_commit": "9006975",
        },
        "supersession": {"freeze_v1_1_bemb_entry": OLD_BEMB_ENTRY,
                         "note": ("final B_emb (32M primary + 8M sensitivity) sealed pre-read; "
                                  "candidate freeze hash unchanged from v1_1 apart from this B_emb block + re-sign")},
        "selection_count": {"configs_compared": 6,
                            "note": "2 encoders x C in {0.1,1,10}; C selected on dedup val toxicity PR-AUC; separate from classic family"},
        "test_scoring_recipe": ("score deduplicated test text parquet (.cache/campaign2/civil_comments/"
                                "test_dedup_text.parquet) with each frozen encoder (model2vec StaticModel from "
                                "local_dir, normalize=True) + frozen LR params (coef @ X.T + intercept, expit); "
                                "primary columns [0,4,2,5]; thresholds frozen from val"),
        "note": ("C2 finalized B_emb reference line (commit 9006975): potion-base-32M primary (val tox AP 0.5628, "
                 "C=10) and potion-base-8M sensitivity (val tox AP 0.4911, C=1); both well below frozen base "
                 "B_charword_sgd (0.6911); evaluated same-batch on dedup test for mandatory disclosure."),
    }
    bembl = {**bem_body, "registry_hash": ch.sha256_canonical(bem_body)}

    # ---- data fingerprints
    test = test_handling()
    if test["sha256"] != TEST_SHA256 or test["bytes"] != TEST_BYTES:
        raise FreezeError(f"test file does not match locked sha/size: {test}")
    fingerprints = {
        "train200k_sha256": _sha(CACHE / "train200k.parquet"),
        "validation_dedup_sha256": _sha(CACHE / "validation_dedup.parquet"),
        "val_prob_charword_sgd_sha256": _sha(CACHE / "val_prob_charword_sgd.npy"),
        "val_y_primary_sha256": _sha(CACHE / "val_y_primary.npy"),
        "train200k_oof_prob_charword_sgd_sha256": _sha(CACHE / "train200k_oof_prob_charword_sgd.npy"),
        "train200k_rowkey_sha256": _sha(CACHE / "train200k_rowkey.npy"),
        "train200k_y_primary_sha256": _sha(CACHE / "train200k_y_primary.npy"),
        "c3_semantic_train_npy_sha256": _sha(CACHE / "c3_semantic_train_17d12952f12e.npy"),
        "c3_semantic_val_npy_sha256": _sha(CACHE / "c3_semantic_val_17d12952f12e.npy"),
        "semantic_module_sha256": _sha(ROOT / "experiments/campaign2/civil_semantic.py"),
        "residual_exp_script_sha256": _sha(ROOT / "experiments/campaign2/civil_residual_exp.py"),
        "confirm_script_sha256": _sha(ROOT / "experiments/campaign2/civil_test_confirm.py"),
        "freeze_script_sha256": _sha(ROOT / "experiments/campaign2/civil_method_freeze.py"),
        "baseline_freeze_sha256": _sha(BASELINE_FREEZE),
        "residual_v1_json_sha256": _sha(RESIDUAL_JSON),
        "semantic_v1_json_sha256": _sha(SEMANTIC_JSON),
        "oof_json_sha256": _sha(OOF_JSON),
        "decisions_t2_md_sha256": _sha(ROOT / "docs/campaign2/DECISIONS_T2.md"),
        "test_dedup_json_sha256": _sha(DEDUP_META),
        "bemb_json_sha256": _sha(BEMB_JSON),
        "bemb_md_sha256": _sha(ROOT / "docs/campaign2/CIVIL_BEMB.md"),
        "bemb_script_sha256": _sha(ROOT / "experiments/campaign2/civil_bemb.py"),
        "bemb_models_sha256": {k: {"params_sha256": m["params_sha256"], "val_prob_sha256": m["val_prob_sha256"]} for k, m in bem_models.items()},
        "test": test,
    }
    # sanity: expected discovery hashes
    if fingerprints["train200k_sha256"] != "58b7cc0c1a8c071b51aa34f4a4760083bc49dbda8775346baa506705bdde20a0":
        raise FreezeError("train200k sha mismatch")
    if fingerprints["validation_dedup_sha256"] != "3983983b0ee6e3a6418a8857695eb0e82ecc6311b38332c83b5b2cd4e396e84f":
        raise FreezeError("validation_dedup sha mismatch")
    if fingerprints["val_prob_charword_sgd_sha256"] != "0b5945bb3c57d1cc83e7a2ebeca9ea58c6c29329473313ec7813e5876376bc70":
        raise FreezeError("val prob sha mismatch")
    if fingerprints["train200k_oof_prob_charword_sgd_sha256"] != "1f4104ac3acc29db5e9706141357b7d6c23fc9150fd0f36b87d756cc31a85732":
        raise FreezeError("C2' OOF sha mismatch")

    now = signed_ts or ch.now_utc()
    freeze = {
        "schema": SCHEMA,
        "dataset": "civil_comments",
        "created_utc": now,
        "status": "frozen",
        "supersedes": SUPERSEDED_FREEZES,
        "branch": "Hizkai/agent-xgb",
        "protocol_refs": {
            "annex": "docs/campaign2/annex_civil_comments.md",
            "decisions": "docs/campaign2/DECISIONS_R4.md",
            "decisions_t2": "docs/campaign2/DECISIONS_T2.md (commit 248a15b; annex-civil-v1.1 scope exemption + §2.2 test dedup)",
            "protocol": "docs/campaign2/PROTOCOL_V3_draft.md",
            "residual_report": "docs/campaign2/CIVIL_RESIDUAL_V1.md",
            "semantic_report": "docs/campaign2/CIVIL_SEMANTIC_V1.md",
            "baseline_freeze": "results/campaign2/civil_baseline_freeze.json",
        },
        "scope": {
            "fit_domain": "train200k (native train shard 0 stratified sample, seed 42)",
            "validation_domain": "native validation after pre-registered train-priority exact dedup (96,538 rows)",
            "full_train_refit": False,
            "train_shard1_downloaded": False,
            "annex_civil_v1_1_scope_exemption_commit": "248a15b (docs/campaign2/DECISIONS_T2.md, 2026-12-20 20:23:44 +0800; committed before this freeze)",
            "annex_civil_v1_1_note": ("DECISIONS_T2 §2.1 approves fit-domain = train200k (candidate and all "
                                       "baselines/controls symmetric same domain; criteria unchanged); test-side "
                                       "dedup is NOT exempted (§2.2, executed pre-read)"),
            "note": "Annex B §1 terminal fit = full train; full-train refit and full-train dedup were NOT "
                    "performed (shard 1 not downloaded; time-box). DECISIONS_T2 §2.1 (commit 248a15b) approves "
                    "the train200k scope exemption; criteria unchanged. This confirmation evaluates the "
                    "frozen train200k-scoped candidate. GO was authorized by coordinator message "
                    "2026-12-20T12:22Z.",
        },
        "labels_order": LABELS,
        "primary_tasks": PRIMARY,
        "primary_metric": "toxicity PR-AUC (average precision, threshold-free)",
        "secondary_metrics": ["4-task macro PR-AUC", "4-task macro-F1 @ frozen val thresholds"],
        "guardrails": {
            "four_task_macro_pr_auc_ci_lower_min": -0.01,
            "four_task_macro_f1_ci_lower_min": -0.01,
        },
        "min_meaningful_effect_primary": 0.01,
        "bootstrap": {"B": 5000, "seed": 20261220, "unit": "row (comment; no user IDs)",
                      "ci": "percentile 95%", "mde80": "2.8 * SE_delta"},
        "threshold_policy": candidate["threshold_policy"],
        "base": {
            "id": "B_charword_sgd",
            "config": bm["config"],
            "selection_metric": bm["selection_metric"],
            "thresholds_all7": th_all7,
            "thresholds_all7_hash": ev.threshold_vector_hash(th_all7),
            "thresholds_primary": th_base_primary,
            "thresholds_hash_primary": th_base_hash,
            "val_prob_sha256": fingerprints["val_prob_charword_sgd_sha256"],
            "test_prediction_recipe": (
                "refit exact frozen B_charword_sgd on train200k via civil_oof.fit_predict"
                "(text_tr, y7_tr, text_test, alpha=3e-6): char_wb(3,5)+word(1,2) TF-IDF each "
                "<=50k, min_df=3, sublinear_tf, strip_accents=unicode, L2; 7 per-target "
                "SGDClassifier(log_loss, l2, alpha=3e-6, max_iter=50, tol=1e-4, seed=42); "
                "primary columns [0,4,2,5]. C2' val replay of this recipe matched the cached "
                "val probs with max|diff|=0.0."
            ),
            "baseline_freeze_path": "results/campaign2/civil_baseline_freeze.json",
            "baseline_freeze_sha256": fingerprints["baseline_freeze_sha256"],
        },
        "base_margin": {
            "train_oof_path": ".cache/campaign2/civil_comments/train200k_oof_prob_charword_sgd.npy",
            "train_oof_sha256": fingerprints["train200k_oof_prob_charword_sgd_sha256"],
            "recipe": ("C2' 3-fold StratifiedKFold(n_splits=3, shuffle=True, random_state=42) by "
                       "toxicity on train200k; exact B_charword_sgd recipe refit per fold "
                       "(133,333 fit rows / 66,667 held); rows scored exactly once; val replay "
                       "max|diff|=0.0"),
            "rowkey": "identity 0..199999",
            "val_base_side": "logit(C2 full-train200k base val prob)",
            "test_base_side": "logit(base test prob from the frozen train200k refit above)",
            "disclosure": "fold-size mismatch: train base_margin from 133k/fold OOF vs full 200k base "
                          "for val/test; residual may partly compensate base calibration differences",
        },
        "semantic": {
            "module": "experiments/campaign2/civil_semantic.py",
            "version": cs.VERSION,
            "module_sha256": state["semantic"]["module_sha256"],
            "n_raw_columns": len(raw_cols),
            "raw_columns": raw_cols,
            "raw_columns_sha256": ch.sha256_canonical(raw_cols),
            "tree_columns": tree_cols,
            "n_tree_columns": len(tree_cols),
            "tree_columns_sha256": block["block_columns_sha256"],
            "rare_routed_to_rule_layer": block["rare_predicates"],
            "provenance": "all a_priori (C3 civil-semantic-v1); no label-based selection; rare support<30 routed to rule layer per annex §5; all 57 tree cols used in identity order",
            "feature_extraction": ("civil_semantic.semantic_features(texts, n_jobs=8) -> DataFrame (n,59) float32; "
                                   "tree block = tree_columns in that exact order"),
            "train_feature_cache": {
                "path": ".cache/campaign2/civil_comments/c3_semantic_train_17d12952f12e.npy",
                "sha256": fingerprints["c3_semantic_train_npy_sha256"],
                "shape": [200000, 59],
            },
            "val_feature_cache": {
                "path": ".cache/campaign2/civil_comments/c3_semantic_val_17d12952f12e.npy",
                "sha256": fingerprints["c3_semantic_val_npy_sha256"],
                "shape": [96538, 59],
            },
            "rule_layer": {"n_rules": 1, "n_accepted": 0,
                           "audit": residual["models"]["rule_layer"]["audit"],
                           "note": "no accepted rules -> candidate equals semantic residual"},
        },
        "candidate": candidate,
        "controls": {
            "p3a_ablation": {
                "definition": "remove semantic residual (candidate without semantic block) = frozen base B_charword_sgd",
                "primary_metric": "Δtoxicity PR-AUC (candidate - base)",
            },
            "p3b_lexical_control": {
                "name": "C4 lexical_control",
                "n_features": len(lex_features),
                "selected_features": lex_features,
                "selected_features_sha256": ch.sha256_canonical(lex_features),
                "feature_recipe": (
                    "CountVectorizer(word, token_pattern=[a-z0-9]+, lowercase, binary, min_df=20, "
                    "max_features=2000) + CountVectorizer(char, ngram_range=(2,2), lowercase, binary, "
                    "min_df=20, max_features=1000), fit on train200k; round-robin per primary task "
                    "MI with train OOF residual bins (digitize r=y-p_base at [-0.5,0.0,0.5]) -> 57 cols; "
                    "non-nested selection (disclosed)"
                ),
                "residual_config": {**lex["config"], "seed": 42},
                "thresholds_primary": lex_th,
                "thresholds_hash": lex_th_hash,
                "val_lexical_minus_base_tox_ap": comps["lexical_vs_base"]["toxicity"]["delta"]["mAP"],
                "val_semantic_minus_lexical_tox_ap": comps["P3b_semantic_vs_lexical"]["toxicity"]["delta"]["mAP"],
                "val_semantic_minus_lexical_tox_ap_ci": [
                    comps["P3b_semantic_vs_lexical"]["toxicity"]["ci_low"]["mAP"],
                    comps["P3b_semantic_vs_lexical"]["toxicity"]["ci_high"]["mAP"]],
            },
            "p3c_placebo": {
                "definition": ("row-shuffled 57-col semantic block independently on train (seed ps) "
                               "and test (seed ps+2000; val used ps+1000 during discovery); same "
                               "ResidualStage config (model seed 42); thresholds frozen from val"),
                "seeds": [42, 43, 44],
                "thresholds_by_seed": placebo,
                "val_tox_ap_deltas": {s: v["tox_ap_delta"] for s, v in residual["gates"]["P3c_placebo"]["per_seed"].items()},
            },
            "strong_lexical_control_c3_resid_C": {
                "status": "val_only_supplementary_not_evaluated_on_test",
                "val_result": "c4_semantic - c3_resid_C tox AP +0.00902 [+0.00653,+0.01162] (see results/campaign2/civil_residual_v1_stronglex.json)",
            },
            "same_support_random": {
                "status": "missing_on_test",
                "val_result_c3": "placebo_samesupport - base tox AP -0.00093 [-0.00145,-0.00043] (C3 val only); not pre-registered for test batch",
            },
            "B_emb": bembl,
            "B_tfidf_xgb": {
                "status": "missing",
                "note": ("not run by C2; strongest-classic identity is limited to the 7 evaluated "
                         "baselines (已运行家族); risk disclosed that a stronger unrun XGB family could exist"),
            },
        },
        "selection_count": {
            "c4_round4b": residual["selection_count"],
            "c3_semantic": {
                "n_block_comparisons": len(sem_json.get("deltas", {})),
                "models_evaluated_val": list(sem_json["models"].keys()),
                "note": "C3 discovery compared 9 blocks / 14 paired contrasts on the same val; C4 compared 5 feature sets / 6 configs; both contribute to winner's-curse disclosure",
            },
            "winner_s_curse_note": "All discovery comparisons share the same val; confirmation uses frozen thresholds and one pristine test read (B=5000).",
        },
        "data_fingerprints": fingerprints,
        "no_test_declaration": {
            "test_labels_read_before_freeze": False,
            "test_label_columns_parsed_before_freeze": False,
            "test_text_column_read_for_dedup_before_freeze": True,
            "test_downloaded_before_freeze": True,
            "test_download_note": ("downloaded 2026-12-20T12:20:35Z and sha256 hashed; only the text column "
                                   "was read for label-free pre-registered exact dedup (768 rows removed) per "
                                   "DECISIONS_T2 §2.2; no label column touched"),
            "ledger_path": "results/campaign2/civil_test_ledger.jsonl",
            "ledger_entries_at_freeze": 0,
            "ledger_note": ("single test read: ledger entry appended BEFORE parsing test labels; ledger records "
                            "raw sha + dedup artifact sha + dedup rows N; budget 1"),
        },
        "method": method,
        "coordinator_signature": {
            "signed_by": COORD_SIGNED_BY,
            "ts": now,
            "note": note or COORD_NOTE,
        },
    }
    freeze["method_hash"] = ch.sha256_canonical(method)
    freeze["freeze_hash"] = ch.sha256_canonical(
        {k: v for k, v in freeze.items() if k != "freeze_hash"})
    return freeze


def validate_freeze(freeze_path: Path | str = FREEZE_PATH, *, verify_files: bool = True,
                    require_signature: bool = True) -> dict:
    """Validate freeze structure, hashes, signature and on-disk fingerprints."""
    path = Path(freeze_path)
    if not path.exists():
        raise FreezeError(f"freeze file not found: {path}")
    f = json.loads(path.read_text())
    if f.get("schema") != SCHEMA:
        raise FreezeError(f"superseded/unexpected schema {f.get('schema')!r}; require {SCHEMA}")
    if f.get("dataset") != "civil_comments":
        raise FreezeError("dataset must be civil_comments")
    if f.get("status") != "frozen":
        raise FreezeError(f"freeze status must be 'frozen', got {f.get('status')!r}")
    body = {k: v for k, v in f.items() if k != "freeze_hash"}
    if ch.sha256_canonical(body) != f.get("freeze_hash"):
        raise FreezeError("freeze_hash mismatch (file modified after signing)")
    if ch.sha256_canonical(f.get("method", {})) != f.get("method_hash"):
        raise FreezeError("method_hash mismatch")
    sig = f.get("coordinator_signature") or {}
    if require_signature:
        if not str(sig.get("signed_by", "")).strip() or not str(sig.get("ts", "")).strip():
            raise FreezeError("coordinator_signature missing signed_by/ts")
        if str(sig.get("signed_by", "")).upper().startswith("DRY_RUN"):
            raise FreezeError("dry-run signature rejected for real confirmation")
    # candidate component hash
    cand = f.get("candidate") or {}
    comp_payload = {k: v for k, v in cand.items() if k not in ("component_hash", "val_discovery")}
    if ch.sha256_canonical(comp_payload) != cand.get("component_hash"):
        raise FreezeError("candidate component_hash mismatch")
    # thresholds
    for s in ("42", "43", "44"):
        m = cand["models"][s]
        th = m["thresholds_primary"]
        if len(th) != 4 or any(not (0.0 <= x <= 1.0) for x in th):
            raise FreezeError(f"bad thresholds for seed {s}: {th}")
        if ev.threshold_vector_hash(th) != m["thresholds_hash"]:
            raise FreezeError(f"threshold hash mismatch for seed {s}")
    if cand["thresholds"] != cand["models"]["42"]["thresholds_primary"]:
        raise FreezeError("candidate.thresholds must equal seed-42 thresholds")
    # base thresholds
    base = f["base"]
    if ev.threshold_vector_hash(base["thresholds_primary"]) != base["thresholds_hash_primary"]:
        raise FreezeError("base primary threshold hash mismatch")
    if ev.threshold_vector_hash(base["thresholds_all7"]) != base["thresholds_all7_hash"]:
        raise FreezeError("base all7 threshold hash mismatch")
    # semantic module & tree columns
    sem = f["semantic"]
    if block_cols_sha(sem["tree_columns"]) != sem["tree_columns_sha256"]:
        raise FreezeError("semantic tree columns hash mismatch")
    if ch.sha256_canonical(sem["raw_columns"]) != sem["raw_columns_sha256"]:
        raise FreezeError("semantic raw columns hash mismatch")
    if block_cols_sha(sem["tree_columns"]) != f["method"]["semantic"]["tree_columns_sha256"]:
        raise FreezeError("method semantic tree columns hash mismatch")
    # lexical control
    lex = f["controls"]["p3b_lexical_control"]
    if ch.sha256_canonical(lex["selected_features"]) != lex["selected_features_sha256"]:
        raise FreezeError("lexical selected_features hash mismatch")
    if len(lex["selected_features"]) != lex["n_features"]:
        raise FreezeError("lexical selected_features length mismatch")
    if ev.threshold_vector_hash(lex["thresholds_primary"]) != lex["thresholds_hash"]:
        raise FreezeError("lexical thresholds hash mismatch")
    for ps, prec in f["controls"]["p3c_placebo"]["thresholds_by_seed"].items():
        if ev.threshold_vector_hash(prec["thresholds_primary"]) != prec["thresholds_hash"]:
            raise FreezeError(f"placebo {ps} thresholds hash mismatch")

    if verify_files:
        fp = f["data_fingerprints"]
        checks = [
            ("train200k_sha256", CACHE / "train200k.parquet"),
            ("validation_dedup_sha256", CACHE / "validation_dedup.parquet"),
            ("val_prob_charword_sgd_sha256", CACHE / "val_prob_charword_sgd.npy"),
            ("train200k_oof_prob_charword_sgd_sha256", CACHE / "train200k_oof_prob_charword_sgd.npy"),
            ("c3_semantic_train_npy_sha256", CACHE / "c3_semantic_train_17d12952f12e.npy"),
            ("c3_semantic_val_npy_sha256", CACHE / "c3_semantic_val_17d12952f12e.npy"),
            ("semantic_module_sha256", ROOT / "experiments/campaign2/civil_semantic.py"),
            ("baseline_freeze_sha256", BASELINE_FREEZE),
            ("residual_v1_json_sha256", RESIDUAL_JSON),
            ("semantic_v1_json_sha256", SEMANTIC_JSON),
            ("oof_json_sha256", OOF_JSON),
        ]
        for key, p in checks:
            if not Path(p).exists():
                raise FreezeError(f"missing fingerprinted file {p} ({key})")
            got = _sha(Path(p))
            if got != fp[key]:
                raise FreezeError(f"fingerprint mismatch {key}: disk {got} != frozen {fp[key]}")
        if _sha(ROOT / "experiments/campaign2/civil_semantic.py") != sem["module_sha256"]:
            raise FreezeError("semantic module sha differs from freeze")
        # NOTE: B_emb artifacts were finalized by C2 after freeze v1.1; the freeze B_emb entry was
        # superseded pre-read by results/campaign2/civil_bemb_test_freeze.json (companion registry,
        # verified by the confirmation executor). Only non-B_emb fingerprints are enforced here.
        dedup_checks = [
            ("test_dedup_json_sha256", DEDUP_META),
            ("test_dedup_mask_sha256", DEDUP_MASK),
            ("test_dedup_row_index_sha256", DEDUP_ROW_INDEX),
            ("test_dedup_text_sha256", DEDUP_TEXT),
            ("decisions_t2_md_sha256", ROOT / "docs/campaign2/DECISIONS_T2.md"),
        ]
        fp_extra = {
            "test_dedup_json_sha256": fp["test_dedup_json_sha256"],
            "test_dedup_mask_sha256": fp["test"]["pre_read_dedup"]["keep_mask_sha256"],
            "test_dedup_row_index_sha256": fp["test"]["pre_read_dedup"]["row_index_sha256"],
            "test_dedup_text_sha256": fp["test"]["pre_read_dedup"]["dedup_text_parquet_sha256"],
            "decisions_t2_md_sha256": fp["decisions_t2_md_sha256"],
        }
        for key, p in dedup_checks:
            if not Path(p).exists():
                raise FreezeError(f"missing frozen companion file {p} ({key})")
            if _sha(Path(p)) != fp_extra[key]:
                # frozen snapshot fallback for C2 B_emb JSON/script if C2 updated its results file post-freeze
                snap = ROOT / ".cache/campaign2/civil_test_confirm/frozen" / Path(p).name
                if snap.exists() and _sha(snap) == fp_extra[key] and key in ("bemb_json_sha256", "bemb_script_sha256"):
                    continue
                raise FreezeError(f"fingerprint mismatch {key}")
        ded = fp["test"]["pre_read_dedup"]
        if int(ded["test_rows_after_dedup"]) != int(ded["test_rows_raw"]) - int(ded["test_rows_removed"]):
            raise FreezeError("dedup row arithmetic mismatch")
        b = f["controls"]["B_emb"]
        b_body = {k: v for k, v in b.items() if k != "registry_hash"}
        if ch.sha256_canonical(b_body) != b.get("registry_hash"):
            raise FreezeError("B_emb registry_hash mismatch")
        if b.get("status") != "ready_reference_line_final":
            raise FreezeError("B_emb spec must be final")
        for key, m in b["models"].items():
            if ev.threshold_vector_hash(m["thresholds_primary"]) != m["thresholds_hash_primary"]:
                raise FreezeError(f"B_emb {key} primary threshold hash mismatch")
            if ev.threshold_vector_hash(m["thresholds_all7"]) != m["thresholds_hash_all7"]:
                raise FreezeError(f"B_emb {key} all7 threshold hash mismatch")
            if _sha(ROOT / m["params_file"]) != m["params_sha256"]:
                raise FreezeError(f"B_emb {key} params sha mismatch")
            if _sha(ROOT / m["val_prob_file"]) != m["val_prob_sha256"]:
                raise FreezeError(f"B_emb {key} val prob sha mismatch")
            for fn, meta in m["encoder"]["files"].items():
                ep = ROOT / m["encoder"]["local_dir"] / fn
                if not ep.exists() or _sha(ep) != meta["sha256"]:
                    raise FreezeError(f"B_emb {key} encoder file mismatch {fn}")
        test_fp = fp["test"]
        tf = CACHE / test_fp["file"]
        if tf.exists():
            if tf.stat().st_size != test_fp["bytes"]:
                raise FreezeError("test file size differs from frozen registry")
            if _sha(tf) != test_fp["sha256"] or test_fp["sha256"] != TEST_SHA256:
                raise FreezeError("test file sha256 differs from locked registry")
    return {
        "schema": f["schema"],
        "status": f["status"],
        "freeze_hash": f["freeze_hash"],
        "method_hash": f["method_hash"],
        "candidate_component_hash": cand["component_hash"],
        "candidate_thresholds_hash": cand["thresholds_hash"],
        "base_id": base["id"],
        "base_thresholds_hash_primary": base["thresholds_hash_primary"],
        "signed_by": sig.get("signed_by"),
        "signed_ts": sig.get("ts"),
        "test_sha256": f["data_fingerprints"]["test"]["sha256"],
        "test_bytes": f["data_fingerprints"]["test"]["bytes"],
        "n_tree_columns": sem["n_tree_columns"],
    }


def write_freeze(freeze: dict, path: Path | str = FREEZE_PATH, *, allow_overwrite: bool = False) -> Path:
    p = Path(path)
    if p.exists() and not allow_overwrite:
        raise FreezeError(f"refusing to overwrite existing freeze: {p}")
    _json_dump(p, freeze)
    return p


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--signed-at-utc", default=None)
    ap.add_argument("--note", default=None)
    ap.add_argument("--freeze", default=str(FREEZE_PATH))
    args = ap.parse_args(argv)
    if args.build:
        f = build_freeze(args.signed_at_utc, args.note)
        p = write_freeze(f, args.freeze)
        print(f"wrote freeze {p}")
        print(json.dumps(validate_freeze(p), indent=1))
        return f
    if args.validate:
        print(json.dumps(validate_freeze(args.freeze), indent=1))
        return {}
    ap.print_help()
    return {}


if __name__ == "__main__":
    main()

"""Cross-fit Civil Comments discovery probabilities and replay the frozen validation baseline."""

from __future__ import annotations

import hashlib
import io
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from agentxgb.evaluation import threshold_vector_hash

from . import civil_baselines as base
from .civil_data import normalize_text, sha256_file


RESULTS = base.ROOT / "results" / "campaign2"
MODEL = "B_charword_sgd"
PROB_FILE = "train200k_oof_prob_charword_sgd.npy"
Y_FILE = "train200k_y_primary.npy"
ROW_FILE = "train200k_rowkey.npy"
VAL_METRIC_KEYS = [
    "primary_toxicity_pr_auc",
    "primary_macro_pr_auc",
    "primary_macro_roc_auc",
    "primary_macro_f1_tuned",
    "primary_macro_f1_at_0.5",
]


def fit_predict(fit_text: np.ndarray, fit_y: np.ndarray, score_text: np.ndarray, alpha: float) -> np.ndarray:
    # Both vocabularies, feature limits and IDFs are learned within this call.
    word = base.word_vectorizer()
    word_fit = word.fit_transform(fit_text)
    word_score = word.transform(score_text)
    char = base.char_vectorizer()
    char_fit = char.fit_transform(fit_text)
    char_score = char.transform(score_text)
    fit = sp.hstack([char_fit, word_fit], format="csr")
    del char_fit, word_fit
    score = sp.hstack([char_score, word_score], format="csr")
    del char_score, word_score
    return base.fit_sgd(fit, fit_y, score, alpha=alpha)


def compare_validation(replay: np.ndarray, reference: np.ndarray, reference_path: Path) -> dict:
    if replay.shape != reference.shape or replay.dtype != reference.dtype:
        raise ValueError("Validation replay and frozen cache differ in shape or dtype")
    if not (np.isfinite(reference).all() and np.isfinite(replay).all()):
        raise ValueError("Non-finite validation probabilities")
    delta = np.abs(replay.astype(np.float64) - reference)
    serialized = io.BytesIO()
    np.save(serialized, replay, allow_pickle=False)
    return {
        "shape": list(reference.shape),
        "dtype": str(reference.dtype),
        "reference_sha256": sha256_file(reference_path),
        "replay_npy_sha256": hashlib.sha256(serialized.getbuffer()).hexdigest(),
        "unequal_elements": int(np.count_nonzero(delta)),
        "max_abs_diff": float(delta.max()),
        "mean_abs_diff": float(delta.mean()),
        "max_abs_diff_per_label": dict(zip(base.LABELS, delta.max(axis=0).tolist())),
    }


def verify_freeze(
    freeze: dict,
    baseline: dict,
    audit: dict,
    val_y: np.ndarray,
    val_prob: np.ndarray,
    file_hashes: dict,
    ledger_path: Path,
) -> dict:
    """Recompute the frozen identity, thresholds, metrics, selection counts and no-test record."""
    checks: dict[str, bool] = {}

    def check(name: str, condition: bool) -> None:
        checks[name] = bool(condition)

    scb = freeze["strongest_classic_baseline"]
    alpha = baseline["models"][MODEL]["alpha"]
    recomputed = base.eval_probs(val_y, val_prob, MODEL)
    recomputed_thresholds = [recomputed["thresholds"][label] for label in base.LABELS]
    baseline_thresholds = [baseline["models"][MODEL]["thresholds"][label] for label in base.LABELS]

    check("schema", freeze["schema"] == "campaign2.civil.baseline_freeze.v1")
    check("dataset", freeze["dataset"] == "civil_comments")
    check("status", freeze["status"] == "frozen_val_only")
    check("strongest_id", scb["id"] == MODEL == baseline["strongest_classic_baseline"]["name"])
    check("labels_order", scb["labels_order"] == base.LABELS == baseline["data"]["labels"])
    check("primary_tasks", freeze["primary_tasks"] == base.PRIMARY == baseline["data"]["primary_tasks"])
    check("rare_tasks", freeze["rare_tasks_descriptive_only"] == base.RARE == baseline["data"]["rare_tasks"])
    undefined = [label for j, label in enumerate(base.LABELS) if int(val_y[:, j].sum()) == 0]
    check("undefined_on_val", freeze["undefined_on_val"] == baseline["data"]["undefined_targets_on_val"] == undefined)
    check(
        "selection_metric",
        "toxicity PR-AUC" in scb["selection_metric"]
        and "toxicity PR-AUC" in baseline["strongest_classic_baseline"]["selection_metric"],
    )
    check("feature_config", "char_wb" in scb["config"]["features"] and "word" in scb["config"]["features"])
    check("model_alpha_config", "alpha=3e-6" in scb["config"]["model"] and alpha == 3e-6)
    check("fit_domain", scb["config"]["fit_domain"].startswith("train200k"))
    check("normalization", "NFKC" in scb["config"]["normalization"])
    check("thresholds_recomputed", list(scb["thresholds"]) == recomputed_thresholds)
    check("thresholds_baselines", list(scb["thresholds"]) == baseline_thresholds)
    check("thresholds_hash", scb["thresholds_hash"] == threshold_vector_hash(scb["thresholds"]))
    check(
        "threshold_policy",
        "smallest" in scb["threshold_policy"] and "smallest" in baseline["data"]["threshold_policy"],
    )

    for label in base.LABELS:
        check(f"per_task_{label}_baselines", scb["per_task"][label] == baseline["models"][MODEL]["per_task"][label])
        check(f"per_task_{label}_recomputed", scb["per_task"][label] == recomputed["per_task"][label])
    for key in VAL_METRIC_KEYS:
        check(
            f"val_metric_{key}",
            scb["val_metrics"][key] == recomputed[key] == baseline["strongest_classic_baseline"][key],
        )

    family = freeze["family_as_run"]
    check("family_keys", set(family) == set(baseline["models"]))
    for name, record in family.items():
        model = baseline["models"][name]
        check(f"family_{name}_toxicity_ap", record["val_toxicity_pr_auc"] == model["primary_toxicity_pr_auc"])
        check(f"family_{name}_macro_ap", record["val_macro_pr_auc"] == model["primary_macro_pr_auc"])
        check(f"family_{name}_macro_f1", record["val_macro_f1_tuned"] == model["primary_macro_f1_tuned"])
    toxicities = {name: model["primary_toxicity_pr_auc"] for name, model in baseline["models"].items()}
    check("strongest_argmax", max(toxicities, key=toxicities.get) == MODEL)
    tied = scb["tied_alternative"]
    check(
        "tied_alternative",
        tied["id"] == "B_charword_lr"
        and tied["val_toxicity_pr_auc"] == baseline["models"]["B_charword_lr"]["primary_toxicity_pr_auc"],
    )

    grids = baseline["grids"]
    selection = freeze["selection_count"]
    check("selection_models", selection["baseline_models_fit"] == len(baseline["models"]) == 7)
    check(
        "selection_configs",
        selection["baseline_configs_compared"] == sum(len(v["grid"]) for v in grids.values()) + 1 == 25,
    )
    check("selection_grid_keys", set(selection["grid_configs"]) == set(grids))
    check("selection_fixed", selection["fixed_configs"] == ["B_maj"])
    check("selection_feature_sets", selection["text_feature_sets_compared"] == ["word", "char_wb", "char_wb + word"])
    for name, record in grids.items():
        lower_is_better = name.endswith("_lr")
        chosen = base._select_grid(record["grid"], "value", lower_is_better=lower_is_better)
        check(f"grid_{name}_count", selection["grid_configs"][name] == len(record["grid"]))
        check(f"grid_{name}_chosen", chosen == record["chosen"])
        check(
            f"grid_{name}_model_param",
            baseline["models"][name]["C" if lower_is_better else "alpha"] == record["grid"][record["chosen"]]["value"],
        )

    dedup = freeze["dedup_record"]
    audit_dedup = audit["duplicates"]["deduplication"]
    audit_exact = audit["duplicates"]["exact"]
    audit_near = audit["duplicates"]["near_cross_split_dedup_validation"]
    check("dedup_raw_val_rows", dedup["raw_val_rows"] == audit_exact["val_rows"] == 97320)
    check("dedup_removed_val_rows", dedup["removed_val_duplicates"] == audit_dedup["removed_val_rows"] == 782)
    check("dedup_val_rows", dedup["dedup_val_rows"] == audit_dedup["validation_rows_after"] == len(val_y) == 96538)
    check("dedup_near_pct", dedup["near_dup_residual_val_pct"] == round(audit_near["near_duplicate_val_share"] * 100, 4))
    check("dedup_trigger", f"{audit_exact['normalized_cross_split_val_share'] * 100:.4f}" in dedup["trigger"])
    check(
        "dedup_artifact_sha256",
        audit_dedup["artifact_sha256"] == freeze["data_fingerprints"]["validation_dedup_sha256"],
    )

    fingerprints = freeze["data_fingerprints"]
    check("fingerprint_train200k", file_hashes["train200k.parquet"] == fingerprints["train200k_sha256"])
    check("fingerprint_validation_dedup", file_hashes["validation_dedup.parquet"] == fingerprints["validation_dedup_sha256"])
    check("fingerprint_val_prob", file_hashes["val_prob_charword_sgd.npy"] == fingerprints["val_prob_charword_sgd_sha256"])
    check("fingerprint_download_block", fingerprints["download"] == audit["download"])
    for key, filename in (
        ("train0", "train-00000-of-00002.parquet"),
        ("validation", "validation-00000-of-00001.parquet"),
    ):
        record = fingerprints["download"]["files"][key]
        check(
            f"fingerprint_download_{key}",
            file_hashes[filename] == record["sha256"] and (base.DIR / filename).stat().st_size == record["bytes"],
        )

    declaration = freeze["no_test_declaration"]
    ledger_present = ledger_path.exists()
    check(
        "no_test_freeze_flags",
        declaration["test_downloaded"] is False
        and declaration["test_read"] is False
        and declaration["test_labels_read"] is False,
    )
    check("no_test_ledger_zero", declaration["ledger_entries_at_generation"] == 0)
    check("no_test_ledger_absent", not ledger_present)
    check(
        "no_test_baseline_flags",
        baseline["data"]["test_downloaded"] is False and baseline["data"]["test_labels_read"] is False,
    )
    check(
        "no_test_audit_flags",
        audit["download"]["test_downloaded"] is False and audit["download"]["test_labels_read"] is False,
    )
    check(
        "no_test_fingerprint",
        fingerprints["test"] == {"downloaded": False, "labels_read": False, "sha256": None},
    )
    check("no_test_cache_parquet", not any("test" in path.name.lower() for path in base.DIR.glob("*.parquet")))

    val_metrics = scb["val_metrics"]
    headroom = {
        "toxicity_pr_auc": val_metrics["primary_toxicity_pr_auc"],
        "toxicity_pr_auc_headroom": round(1.0 - val_metrics["primary_toxicity_pr_auc"], 6),
        "primary_macro_roc_auc": val_metrics["primary_macro_roc_auc"],
        "primary_macro_roc_auc_headroom": round(1.0 - val_metrics["primary_macro_roc_auc"], 6),
        "primary_macro_f1_tuned": val_metrics["primary_macro_f1_tuned"],
        "primary_macro_f1_headroom": round(1.0 - val_metrics["primary_macro_f1_tuned"], 6),
        "primary_gate_pass": val_metrics["primary_toxicity_pr_auc"] <= 0.95,
        "macro_roc_boundary_disclosed": val_metrics["primary_macro_roc_auc"] > 0.95,
    }
    check("headroom_primary_gate", headroom["primary_gate_pass"])
    check("headroom_ruling_text", "0.6911" in freeze["headroom_ruling_C1"] and "0.9547" in freeze["headroom_ruling_C1"])
    check("pending_before_confirmation", bool(freeze["pending_before_confirmation"]))
    check("c1_opinion", bool(freeze["c1_opinion"]))

    failed = [name for name, ok in checks.items() if not ok]
    return {
        "freeze_sha256": file_hashes["civil_baseline_freeze.json"],
        "baselines_json_sha256": file_hashes["civil_baselines.json"],
        "audit_json_sha256": file_hashes["civil_audit.json"],
        "all_passed": not failed,
        "checks_total": len(checks),
        "checks_passed": len(checks) - len(failed),
        "failed_checks": failed,
        "checks": checks,
        "recomputed_val_metrics": {key: recomputed[key] for key in VAL_METRIC_KEYS},
        "recomputed_thresholds": recomputed_thresholds,
        "headroom": headroom,
        "ledger_present": ledger_present,
    }


def main() -> None:
    started = time.perf_counter()
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    fit_path = base.DIR / "train200k.parquet"
    val_path = base.DIR / "validation_dedup.parquet"
    reference_path = base.DIR / "val_prob_charword_sgd.npy"
    freeze_path = RESULTS / "civil_baseline_freeze.json"
    audit_path = RESULTS / "civil_audit.json"
    ledger_path = base.ROOT / "results" / "campaign2_test_ledger.jsonl"
    baseline = json.loads(base.OUT.read_text())
    freeze = json.loads(freeze_path.read_text())
    audit = json.loads(audit_path.read_text())
    if (
        baseline["strongest_classic_baseline"]["name"] != MODEL
        or freeze["strongest_classic_baseline"]["id"] != MODEL
        or freeze["strongest_classic_baseline"]["labels_order"] != base.LABELS
        or freeze["primary_tasks"] != base.PRIMARY
    ):
        raise ValueError("Incompatible frozen baseline identity or label order")
    input_paths = [
        fit_path,
        val_path,
        reference_path,
        base.OUT,
        freeze_path,
        audit_path,
        base.DIR / "train-00000-of-00002.parquet",
        base.DIR / "validation-00000-of-00001.parquet",
    ]
    inputs_sha256 = {path.name: sha256_file(path) for path in input_paths}
    for path, key in (
        (fit_path, "train200k_sha256"),
        (val_path, "validation_dedup_sha256"),
        (reference_path, "val_prob_charword_sgd_sha256"),
    ):
        if inputs_sha256[path.name] != freeze["data_fingerprints"][key]:
            raise ValueError(f"Frozen input fingerprint differs for {path.name}")
    alpha = baseline["models"][MODEL]["alpha"]

    y_cols = [f"y_{label}" for label in base.LABELS]
    train = pd.read_parquet(fit_path, columns=["text", *y_cols])
    text = train["text"].astype(str).to_numpy()
    y = train[y_cols].to_numpy(np.int8)
    if len(y) != baseline["data"]["train_rows"] or not np.isin(y, [0, 1]).all():
        raise ValueError("Unexpected discovery training sample or labels")
    row = np.arange(len(train), dtype=np.int64)
    primary_idx = [base.LABELS.index(label) for label in base.PRIMARY]
    text_group = pd.factorize(train["text"].map(normalize_text), sort=False)[0]
    del train

    prob = np.full(y.shape, np.nan, dtype=np.float32)
    coverage = np.zeros(len(y), dtype=np.uint8)
    folds = []
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=base.SEED)
    cv_start = time.perf_counter()
    for fold, (fit, held) in enumerate(cv.split(row, y[:, base.LABELS.index("toxicity")])):
        start = time.perf_counter()
        if np.intersect1d(fit, held).size or len(fit) + len(held) != len(row):
            raise ValueError("Invalid fold partition")
        print(f"Fold {fold + 1}: fit {len(fit):,}, score {len(held):,}", flush=True)
        prob[held] = fit_predict(text[fit], y[fit], text[held], alpha)
        coverage[held] += 1
        folds.append({
            "fold": fold + 1,
            "fit_rows": len(fit),
            "held_rows": len(held),
            "fit_positive_counts": y[fit].sum(axis=0).tolist(),
            "held_positive_counts": y[held].sum(axis=0).tolist(),
            "held_rowkeys_sha256_int64_le": hashlib.sha256(held.astype("<i8").tobytes()).hexdigest(),
            "held_rows_matching_fit_normalized_text": int(np.isin(text_group[held], text_group[fit]).sum()),
            "runtime_s": round(time.perf_counter() - start, 2),
        })
        print(f"Fold {fold + 1} finished in {folds[-1]['runtime_s']} s", flush=True)
    cv_s = round(time.perf_counter() - cv_start, 2)
    if not np.all(coverage == 1) or not np.isfinite(prob).all() or prob.min() < 0 or prob.max() > 1:
        raise ValueError("Incomplete coverage or invalid OOF probabilities")

    print("Full-train validation replay", flush=True)
    start = time.perf_counter()
    val_frame = pd.read_parquet(val_path, columns=["text", *y_cols])
    val_text = val_frame["text"].astype(str).to_numpy()
    val_y = val_frame[y_cols].to_numpy(np.int8)
    if not np.array_equal(val_y, np.load(base.DIR / "val_y.npy", allow_pickle=False)):
        raise ValueError("Cached validation labels differ from validation_dedup.parquet")
    reference = np.load(reference_path, allow_pickle=False)
    replay = fit_predict(text, y, val_text, alpha)
    comparison = compare_validation(replay, reference, reference_path)
    comparison["runtime_s"] = round(time.perf_counter() - start, 2)
    verification = verify_freeze(freeze, baseline, audit, val_y, reference, inputs_sha256, ledger_path)
    if not verification["all_passed"]:
        raise ValueError(f"Freeze verification failed: {verification['failed_checks']}")
    print(f"Freeze verification: {verification['checks_passed']}/{verification['checks_total']} checks passed", flush=True)

    with TemporaryDirectory(dir=base.DIR) as tmp:
        artifacts = {}
        for name, arr in [(PROB_FILE, prob), (Y_FILE, y[:, primary_idx]), (ROW_FILE, row)]:
            staged = Path(tmp) / name
            np.save(staged, arr, allow_pickle=False)
            artifacts[name] = {"sha256": sha256_file(staged), "shape": list(arr.shape), "dtype": str(arr.dtype)}
        primary_ap = {
            base.LABELS[j]: float(average_precision_score(y[:, j], prob[:, j])) for j in primary_idx
        }
        all_ap = {
            label: float(average_precision_score(y[:, j], prob[:, j]))
            for j, label in enumerate(base.LABELS)
        }
        report = {
            "schema": "campaign2.civil.oof.v1",
            "started_utc": timestamp,
            "baseline_id": MODEL,
            "environment": {
                "python": platform.python_version(), "numpy": np.__version__,
                "scipy": scipy.__version__, "sklearn": sklearn.__version__, "pandas": pd.__version__,
            },
            "inputs_sha256": inputs_sha256,
            "cv": {
                "method": "StratifiedKFold", "stratum": "y_toxicity", "n_splits": cv.n_splits,
                "shuffle": True, "random_state": base.SEED, "split_unit": "train200k row position",
                "rows_scored_exactly_once": int((coverage == 1).sum()), "folds": folds, "runtime_s": cv_s,
            },
            "config": {
                "feature_blocks_csr_order": ["char_wb(3,5)", "word(1,2)"],
                "word_token_pattern": base.word_vectorizer().token_pattern,
                "per_block": {
                    "min_df": 3, "max_features": 50000, "sublinear_tf": True,
                    "strip_accents": "unicode", "lowercase": True, "norm": "l2",
                    "use_idf": True, "smooth_idf": True, "dtype": "float32",
                },
                "classifier_per_target": "SGDClassifier", "loss": "log_loss", "penalty": "l2",
                "alpha": alpha, "max_iter": 50, "tol": 1e-4, "random_state": base.SEED,
            },
            "probability_labels": base.LABELS,
            "primary_labels": base.PRIMARY,
            "primary_probability_indices": primary_idx,
            "train_rows": int(len(y)),
            "train_positive_counts": {label: int(y[:, j].sum()) for j, label in enumerate(base.LABELS)},
            "rowkey": "zero-based iloc in fingerprinted train200k.parquet",
            "artifacts": artifacts,
            "oof_primary_average_precision": primary_ap,
            "oof_primary_macro_average_precision": float(np.mean(list(primary_ap.values()))),
            "oof_all7_average_precision": all_ap,
            "validation_replay": comparison,
            "freeze_verification": verification,
            "validation_used_for_fit": False,
            "test_read": False,
            "test_downloaded": False,
            "test_labels_read": False,
            "runtime_s": round(time.perf_counter() - started, 2),
        }
        out = RESULTS / "civil_oof.json"
        report_path = Path(tmp) / out.name
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        for name in artifacts:
            (Path(tmp) / name).replace(base.DIR / name)
        report_path.replace(out)
    print(f"Wrote {out}, max validation |diff| = {comparison['max_abs_diff']}", flush=True)


if __name__ == "__main__":
    main()

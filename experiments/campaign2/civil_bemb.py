"""B_emb reference line for Civil Comments: frozen sentence encoder + LogisticRegression.

Encoders: Model2Vec static sentence-embedding models from MinishLab
(``minishlab/potion-base-8M`` 256-d and ``minishlab/potion-base-32M`` 512-d), both
L2-normalized with tokenizer ``baai/bge-base-en-v1.5``. Downloaded from hf-mirror into
``.cache/campaign2/civil_comments/bemb_models/`` and pinned by file SHA-256.

Head: per-target LogisticRegression (solver lbfgs) on train200k embeddings, C selected on
dedup-val toxicity PR-AUC with the same policy as the classic baseline family (0.002 AP tie
tolerance -> strongest regularization), then all 7 targets refit. Validation labels are used only for
the C grid, per-target F1 thresholds and reporting. Test is never read here; use
``--score-parquet`` with the saved frozen LR parameters for the single confirmation batch.
"""

from __future__ import annotations

import argparse
import io
import json
import platform
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import model2vec
import numpy as np
import pandas as pd
import safetensors
import scipy
import sklearn
import tokenizers
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from agentxgb.evaluation import threshold_vector_hash

from . import civil_baselines as base
from .civil_data import sha256_file


RESULTS = base.ROOT / "results" / "campaign2"
BEMB_DIR = base.DIR / "bemb_models"
MODELS = {
    "potion-base-8M": {
        "slug": "potion8m",
        "id": "minishlab/potion-base-8M",
        "revision": "bf8b056651a2c21b8d2565580b8569da283cab23",
        "url": "https://hf-mirror.com/minishlab/potion-base-8M/resolve/main",
        "shape": [29528, 256],
        "files": {
            "model.safetensors": ("f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2", 30236760),
            "tokenizer.json": ("e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50", 683666),
            "config.json": ("2a6ac0e9aaa356a68a5688070db78fc3a464fefe85d2f06a1905ce3718687553", 202),
        },
    },
    "potion-base-32M": {
        "slug": "potion32m",
        "id": "minishlab/potion-base-32M",
        "revision": "1e5a03f8eeb2c98b928fbbd846f22f816360919f",
        "url": "https://hf-mirror.com/minishlab/potion-base-32M/resolve/main",
        "shape": [63091, 512],
        "files": {
            "model.safetensors": ("99f6c33204c9231a7391871b7a3c91409b532c8f587a9ea44fc282303d8dec28", 129210456),
            "tokenizer.json": ("7d75cbc54318138807c401b0f0c9721117c628b39de8e8e0edb6cb17e0ee7d18", 1493150),
            "config.json": ("63c00d90824c832c04ec1d02b6a983fb90489bf049f29fbff15ba481b8a432ee", 202),
        },
    },
}
PRIMARY_MODEL = "potion-base-32M"
DEFAULT_MODELS = ["potion-base-32M", "potion-base-8M"]


def params_file(model_key: str) -> Path:
    return base.DIR / f"bemb_lr_{MODELS[model_key]['slug']}.npz"


def prob_file(model_key: str) -> Path:
    return base.DIR / f"val_prob_bemb_{MODELS[model_key]['slug']}.npy"


def load_encoder(model_key: str) -> tuple[object, dict]:
    from model2vec import StaticModel

    spec = MODELS[model_key]
    folder = BEMB_DIR / model_key
    files = {}
    for name, (expected_sha, expected_bytes) in spec["files"].items():
        path = folder / name
        if not path.exists():
            raise FileNotFoundError(f"Missing encoder file {path}; download from {spec['url']}/{name}")
        actual_sha = sha256_file(path)
        if actual_sha != expected_sha or path.stat().st_size != expected_bytes:
            raise ValueError(f"Encoder file fingerprint mismatch for {name}")
        files[name] = {"sha256": actual_sha, "bytes": expected_bytes}
    model = StaticModel.from_pretrained(folder, normalize=True)
    if list(model.embedding.shape) != spec["shape"] or not model.normalize:
        raise ValueError("Unexpected encoder shape or normalization")
    info = {
        "id": spec["id"],
        "revision": spec["revision"],
        "family": "Model2Vec static sentence encoder (distilled from sentence-transformers; "
                  "non-transformer inference; not a TF-IDF/SVD proxy)",
        "tokenizer_name": model.config.get("tokenizer_name"),
        "hidden_dim": int(model.embedding.shape[1]),
        "vocab_size": int(model.embedding.shape[0]),
        "normalize": bool(model.normalize),
        "max_length": int(model.max_length),
        "apply_pca": model.config.get("apply_pca"),
        "apply_zipf": model.config.get("apply_zipf"),
        "source": f"hf-mirror.com ({spec['id']} @ {spec['revision']})",
        "local_dir": str(folder.relative_to(base.ROOT)),
        "files": files,
    }
    return model, info


def encode_texts(model: object, texts: np.ndarray) -> np.ndarray:
    embeddings = model.encode(texts.tolist(), normalize=True)
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if embeddings.ndim != 2 or not np.isfinite(embeddings).all():
        raise ValueError("Invalid encoder output")
    return embeddings


def save_npz_deterministic(path: Path, **arrays: np.ndarray) -> None:
    """np.savez-compatible archive with fixed zip timestamps so the SHA-256 is stable."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        for name in sorted(arrays):
            buffer = io.BytesIO()
            np.save(buffer, np.asarray(arrays[name]), allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o600 << 16
            zf.writestr(info, buffer.getvalue())


def fit_logreg_params(
    X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, C: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit the per-target LogReg heads with lbfgs (dense embeddings; same L2 logistic objective)."""
    n_labels = y_tr.shape[1]
    coefs = np.zeros((n_labels, X_tr.shape[1]), dtype=np.float64)
    intercepts = np.zeros(n_labels, dtype=np.float64)
    probs = np.zeros((X_va.shape[0], n_labels), dtype=np.float32)
    for j in range(n_labels):
        clf = LogisticRegression(
            C=C,
            solver="lbfgs",
            max_iter=500,
            tol=1e-5,
            random_state=base.SEED,
        )
        clf.fit(X_tr, y_tr[:, j])
        sklearn_prob = clf.predict_proba(X_va)[:, 1]
        manual_prob = expit(X_va @ clf.coef_[0] + clf.intercept_[0])
        if np.max(np.abs(manual_prob - sklearn_prob)) > 1e-6:
            raise ValueError("Saved LR parameters do not reproduce predict_proba")
        coefs[j] = clf.coef_[0]
        intercepts[j] = clf.intercept_[0]
        probs[:, j] = sklearn_prob
    return coefs, intercepts, probs


def grid_tune_linear(
    X_tr: np.ndarray, X_va: np.ndarray, y_tr: np.ndarray, y_va_tox: np.ndarray
) -> tuple[str, dict]:
    """C grid on toxicity only; same values and tie policy as civil_baselines.grid_tune."""
    grid = {}
    for C in (0.1, 1.0, 10.0):
        t = time.perf_counter()
        _, _, p = fit_logreg_params(X_tr, y_tr[:, [0]], X_va, C)
        ap = float(average_precision_score(y_va_tox, p[:, 0]))
        auc = float(roc_auc_score(y_va_tox, p[:, 0]))
        key = f"{C:g}"
        grid[key] = {
            "value": C,
            "toxicity_pr_auc": round(ap, 6),
            "toxicity_roc_auc": round(auc, 6),
            "fit_predict_s": round(time.perf_counter() - t, 1),
        }
        print(f"  [{C:g}] tox AP={ap:.4f} AUC={auc:.4f} ({grid[key]['fit_predict_s']}s)", flush=True)
    chosen = base._select_grid(grid, "C", lower_is_better=True)
    return chosen, grid


def score_parquet(parquet_path: Path, out_path: Path, model_key: str) -> None:
    """Score a parquet with frozen encoder + frozen LR params (for the single test batch)."""
    model, info = load_encoder(model_key)
    params_path = params_file(model_key)
    params = np.load(params_path, allow_pickle=False)
    frame = pd.read_parquet(parquet_path, columns=["text"])
    X = encode_texts(model, frame["text"].astype(str).to_numpy())
    logits = X @ params["coef"].T + params["intercept"]
    prob = expit(logits).astype(np.float32)
    if not np.isfinite(prob).all():
        raise ValueError("Non-finite probabilities")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.npy")
    np.save(tmp, prob, allow_pickle=False)
    tmp.replace(out_path)
    print(json.dumps({
        "scored_rows": int(len(prob)),
        "shape": list(prob.shape),
        "dtype": str(prob.dtype),
        "encoder": info["id"],
        "encoder_revision": info["revision"],
        "params_sha256": sha256_file(params_path),
        "out": str(out_path),
        "out_sha256": sha256_file(out_path),
    }, indent=2), flush=True)


def run_model(
    model_key: str,
    tr_text: np.ndarray,
    va_text: np.ndarray,
    y_tr: np.ndarray,
    y_va: np.ndarray,
    baseline: dict,
) -> dict:
    model, model_info = load_encoder(model_key)
    t0 = time.perf_counter()
    X_tr = encode_texts(model, tr_text)
    X_va = encode_texts(model, va_text)
    embedding_s = round(time.perf_counter() - t0, 2)
    print(f"[{model_key}] encoded train {X_tr.shape} and val {X_va.shape} in {embedding_s} s", flush=True)
    norms = np.linalg.norm(X_va, axis=1)
    if X_tr.shape != (200000, model_info["hidden_dim"]) or X_va.shape != (96538, model_info["hidden_dim"]):
        raise ValueError("Unexpected embedding shape")

    t0 = time.perf_counter()
    chosen_C, grid = grid_tune_linear(X_tr, X_va, y_tr, y_va[:, 0])
    grid_s = round(time.perf_counter() - t0, 2)
    t0 = time.perf_counter()
    coefs, intercepts, prob = fit_logreg_params(X_tr, y_tr, X_va, float(chosen_C))
    final_fit_s = round(time.perf_counter() - t0, 2)
    del X_tr

    metrics = base.eval_probs(y_va, prob, f"B_emb_{model_key}")
    metrics["C"] = float(chosen_C)
    thresholds = [metrics["thresholds"][label] for label in base.LABELS]
    th_hash = threshold_vector_hash(thresholds)
    metrics["thresholds_hash"] = th_hash

    bm = baseline["models"]["B_charword_sgd"]
    comparison = {
        "reference_baseline": "B_charword_sgd",
        "bemb_toxicity_pr_auc": metrics["primary_toxicity_pr_auc"],
        "baseline_toxicity_pr_auc": bm["primary_toxicity_pr_auc"],
        "delta_toxicity_pr_auc": round(metrics["primary_toxicity_pr_auc"] - bm["primary_toxicity_pr_auc"], 6),
        "bemb_primary_macro_pr_auc": metrics["primary_macro_pr_auc"],
        "baseline_primary_macro_pr_auc": bm["primary_macro_pr_auc"],
        "delta_primary_macro_pr_auc": round(metrics["primary_macro_pr_auc"] - bm["primary_macro_pr_auc"], 6),
        "bemb_primary_macro_roc_auc": metrics["primary_macro_roc_auc"],
        "baseline_primary_macro_roc_auc": bm["primary_macro_roc_auc"],
        "delta_primary_macro_roc_auc": round(metrics["primary_macro_roc_auc"] - bm["primary_macro_roc_auc"], 6),
        "bemb_primary_macro_f1_tuned": metrics["primary_macro_f1_tuned"],
        "baseline_primary_macro_f1_tuned": bm["primary_macro_f1_tuned"],
        "delta_primary_macro_f1_tuned": round(metrics["primary_macro_f1_tuned"] - bm["primary_macro_f1_tuned"], 6),
        "bemb_primary_macro_f1_at_0.5": metrics["primary_macro_f1_at_0.5"],
        "baseline_primary_macro_f1_at_0.5": bm["primary_macro_f1_at_0.5"],
    }

    params_path = params_file(model_key)
    tmp_params = params_path.with_suffix(".tmp.npz")
    save_npz_deterministic(
        tmp_params,
        coef=coefs,
        intercept=intercepts,
        C=np.float64(float(chosen_C)),
        thresholds=np.asarray(thresholds, dtype=np.float64),
        labels=np.asarray(base.LABELS),
        model_id=np.asarray(model_info["id"]),
        model_revision=np.asarray(model_info["revision"]),
        encoder_hidden_dim=np.int64(model_info["hidden_dim"]),
    )
    tmp_params.replace(params_path)

    out_prob = prob_file(model_key)
    tmp_prob = out_prob.with_suffix(".tmp.npy")
    np.save(tmp_prob, prob, allow_pickle=False)
    tmp_prob.replace(out_prob)

    print(
        f"[{model_key}] chosen C={chosen_C} tox AP={metrics['primary_toxicity_pr_auc']:.4f} "
        f"macro AP={metrics['primary_macro_pr_auc']:.4f} macro F1={metrics['primary_macro_f1_tuned']:.4f}",
        flush=True,
    )
    return {
        "encoder": model_info,
        "config": {
            "embedding": "frozen sentence encoder; normalized output; max_length=512 (model default)",
            "head": "per-target LogisticRegression(solver='lbfgs', max_iter=500, tol=1e-5, random_state=42)",
            "selection_metric": "dedup-val toxicity PR-AUC (same policy as classic baseline family)",
            "selection_rule": "C in {0.1, 1, 10}; highest val toxicity AP, tie tolerance 0.002 -> smallest C; refit all 7 targets",
            "selection_count": {
                "configs_compared": len(grid),
                "fixed": [],
                "scope": "B_emb reference line only; separate from frozen classic baseline selection",
            },
            "fit_domain": "train200k (200,000 rows); thresholds and C selected on dedup val 96,538",
        },
        "grid": {"grid": grid, "chosen": chosen_C},
        "thresholds": metrics["thresholds"],
        "thresholds_hash": th_hash,
        "metrics": metrics,
        "comparison_to_frozen_classic_baseline": comparison,
        "artifacts": {
            out_prob.name: {"sha256": sha256_file(out_prob), "shape": list(prob.shape), "dtype": str(prob.dtype)},
            params_path.name: {
                "sha256": sha256_file(params_path),
                "shape": {"coef": list(coefs.shape), "intercept": list(intercepts.shape)},
                "C": float(chosen_C),
            },
        },
        "runtime_s": {"embedding": embedding_s, "grid": grid_s, "final_fit": final_fit_s},
        "val_embedding_norm_min": float(norms.min()),
        "val_embedding_norm_max": float(norms.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", nargs="+", default=DEFAULT_MODELS, choices=sorted(MODELS))
    parser.add_argument("--score-parquet", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.score_parquet is not None:
        model_key = args.model[0] if args.model else PRIMARY_MODEL
        out = args.out or (base.DIR / f"scored_prob_bemb_{MODELS[model_key]['slug']}.npy")
        score_parquet(args.score_parquet, out, model_key)
        return
    if len(args.model) != len(set(args.model)):
        raise ValueError("Duplicate model keys")

    started = time.perf_counter()
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    train_path = base.DIR / "train200k.parquet"
    val_path = base.DIR / "validation_dedup.parquet"
    freeze_path = RESULTS / "civil_baseline_freeze.json"
    freeze = json.loads(freeze_path.read_text())
    baseline = json.loads(base.OUT.read_text())
    if freeze["strongest_classic_baseline"]["labels_order"] != base.LABELS:
        raise ValueError("Frozen label order differs")
    inputs_sha256 = {
        train_path.name: sha256_file(train_path),
        val_path.name: sha256_file(val_path),
        base.OUT.name: sha256_file(base.OUT),
        freeze_path.name: sha256_file(freeze_path),
    }
    if inputs_sha256[train_path.name] != freeze["data_fingerprints"]["train200k_sha256"]:
        raise ValueError("train200k fingerprint differs from freeze")
    if inputs_sha256[val_path.name] != freeze["data_fingerprints"]["validation_dedup_sha256"]:
        raise ValueError("validation_dedup fingerprint differs from freeze")

    y_cols = [f"y_{label}" for label in base.LABELS]
    tr = pd.read_parquet(train_path, columns=["text", *y_cols])
    va = pd.read_parquet(val_path, columns=["text", *y_cols])
    tr_text = tr["text"].astype(str).to_numpy()
    va_text = va["text"].astype(str).to_numpy()
    y_tr = tr[y_cols].to_numpy(np.int8)
    y_va = va[y_cols].to_numpy(np.int8)
    del tr, va
    if len(y_tr) != 200000 or len(y_va) != 96538 or not np.isin(y_tr, [0, 1]).all() or not np.isin(y_va, [0, 1]).all():
        raise ValueError("Unexpected discovery data shape or labels")

    model_reports = {}
    for model_key in args.model:
        model_reports[model_key] = run_model(model_key, tr_text, va_text, y_tr, y_va, baseline)
    if PRIMARY_MODEL in model_reports:
        primary_model = PRIMARY_MODEL
        primary_reason = "a priori larger encoder (potion-base-32M); potion-base-8M reported as a smaller sensitivity line"
    else:
        primary_model = max(
            model_reports, key=lambda key: model_reports[key]["metrics"]["primary_toxicity_pr_auc"]
        )
        primary_reason = "only requested encoder(s); primary = highest dedup-val toxicity PR-AUC"

    report = {
        "schema": "campaign2.civil.bemb.v1",
        "started_utc": timestamp,
        "reference_line": "B_emb",
        "is_proxy": False,
        "pretrained_frozen_encoder": True,
        "encoder_note": "Model2Vec static sentence embeddings (distilled from sentence-transformers; "
                        "token-lookup mean pooling, non-transformer inference): real pretrained encoders, "
                        "not TF-IDF/SVD proxies. A transformer sentence encoder was not run within the timebox "
                        "(no torch/sentence-transformers in env; CPU inference for 296k comments too slow).",
        "primary_model": primary_model,
        "primary_reason": primary_reason,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "pandas": pd.__version__,
            "model2vec": model2vec.__version__,
            "tokenizers": tokenizers.__version__,
            "safetensors": safetensors.__version__,
        },
        "data": {
            "train_rows": int(len(y_tr)),
            "val_rows": int(len(y_va)),
            "labels": base.LABELS,
            "primary_tasks": base.PRIMARY,
            "rare_tasks": base.RARE,
            "train_positive_counts": {label: int(y_tr[:, j].sum()) for j, label in enumerate(base.LABELS)},
            "val_positive_counts": {label: int(y_va[:, j].sum()) for j, label in enumerate(base.LABELS)},
        },
        "inputs_sha256": inputs_sha256,
        "models": model_reports,
        "test_scoring_command": f".venv/bin/python -m experiments.campaign2.civil_bemb --score-parquet <test.parquet> --out <prob.npy> --model {primary_model}",
        "validation_used_for_fit": False,
        "validation_used_for": ["C grid selection", "per-target F1 thresholds", "reporting"],
        "test_read": False,
        "test_downloaded": False,
        "test_labels_read": False,
        "runtime_s": round(time.perf_counter() - started, 2),
    }
    legacy = model_reports.get("potion-base-8M")
    if legacy is not None:
        report["flat_view_note"] = (
            "Top-level encoder/config/grid/thresholds/thresholds_hash/metrics/artifacts mirror "
            "models['potion-base-8M'] for compatibility with the 20:31 signed civil_method_freeze.py "
            "reader; the primary reference line is primary_model (potion-base-32M)."
        )
        for key in ("encoder", "config", "grid", "thresholds", "thresholds_hash", "metrics", "artifacts"):
            report[key] = legacy[key]
    out = RESULTS / "civil_bemb.json"
    tmp_report = out.with_suffix(".json.tmp")
    tmp_report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp_report.replace(out)
    print(json.dumps({
        "primary_model": primary_model,
        "models": {
            key: {
                "chosen_C": rep["grid"]["chosen"],
                "toxicity_pr_auc": rep["metrics"]["primary_toxicity_pr_auc"],
                "primary_macro_pr_auc": rep["metrics"]["primary_macro_pr_auc"],
                "primary_macro_roc_auc": rep["metrics"]["primary_macro_roc_auc"],
                "primary_macro_f1_tuned": rep["metrics"]["primary_macro_f1_tuned"],
            }
            for key, rep in model_reports.items()
        },
        "runtime_s": report["runtime_s"],
        "wrote": str(out),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()

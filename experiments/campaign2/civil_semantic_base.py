"""Fallback fold-local base OOF for the Civil Comments residual stage (C3', Round 4).

C2' (`experiments/campaign2/civil_oof.py`) writes the official 7-column 3-fold OOF
(`train200k_oof_prob_charword_sgd.npy`).  When that file is not on disk yet, this module
produces an equivalent 3-fold OOF restricted to the five targets the semantic residual
stage is fitted on, with the same split (`StratifiedKFold(3, shuffle, random_state=42)` on
`y_toxicity`), the same vectorizers and the same SGD heads as the frozen baseline
`B_charword_sgd`.  Output goes to a C3'-private file so it can never collide with C2'.

    .venv/bin/python -m experiments.campaign2.civil_semantic_base

train200k + validation_dedup only; the test split is never opened.
"""

from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.model_selection import StratifiedKFold

from . import civil_baselines as base

ROOT = base.ROOT
DIR = base.DIR
OUT = DIR / "c3_train_oof3f_prob_primary5.npy"
META = ROOT / "results" / "campaign2" / "civil_semantic_base_oof.json"

#: residual-stage targets, in column order (index into base.LABELS)
TARGETS = ["toxicity", "insult", "obscene", "identity_attack", "threat"]
TARGET_IDX = [base.LABELS.index(t) for t in TARGETS]
#: the four pre-registered primary tasks are the first four columns
PRIMARY = TARGETS[:4]
ALPHA = 3e-6

_SHARED: dict = {}


def _init(text, y) -> None:
    _SHARED["text"], _SHARED["y"] = text, y


def _fit_predict(fit_text, fit_y, score_text, alpha: float = ALPHA) -> np.ndarray:
    word = base.word_vectorizer()
    wf, ws = word.fit_transform(fit_text), word.transform(score_text)
    char = base.char_vectorizer()
    cf, cs = char.fit_transform(fit_text), char.transform(score_text)
    Xf = sp.hstack([cf, wf], format="csr")
    del cf, wf
    Xs = sp.hstack([cs, ws], format="csr")
    del cs, ws
    return base.fit_sgd(Xf, fit_y, Xs, alpha=alpha)


def _fold(job):
    k, fit, held = job
    t0 = time.time()
    text, y = _SHARED["text"], _SHARED["y"]
    prob = _fit_predict(text[fit], y[fit][:, TARGET_IDX], text[held])
    return k, held, prob, time.time() - t0


def main() -> None:
    t_all = time.time()
    tr = pd.read_parquet(DIR / "train200k.parquet")
    text = tr["text"].astype(str).to_numpy()
    y = np.column_stack([tr[f"y_{c}"].to_numpy(np.int8) for c in base.LABELS])
    del tr
    n = len(text)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=base.SEED)
    jobs = [(k, fit, held) for k, (fit, held) in enumerate(cv.split(np.arange(n), y[:, 0]))]
    oof = np.full((n, len(TARGETS)), np.nan, dtype=np.float32)
    cover = np.zeros(n, dtype=np.int8)
    folds = [None] * len(jobs)
    with ProcessPoolExecutor(max_workers=len(jobs), initializer=_init, initargs=(text, y)) as ex:
        for k, held, prob, secs in ex.map(_fold, jobs):
            oof[held] = prob
            cover[held] += 1
            folds[k] = {"fold": k + 1, "fit_rows": int(len(jobs[k][1])), "held_rows": int(len(held)),
                        "held_positives": y[held][:, TARGET_IDX].sum(0).tolist(),
                        "held_rowkeys_sha256_int64_le": hashlib.sha256(held.astype("<i8").tobytes()).hexdigest(),
                        "runtime_s": round(secs, 1)}
            print(f"fold {k + 1} done in {secs:.1f}s", flush=True)
    if not (cover == 1).all() or not np.isfinite(oof).all():
        raise RuntimeError("incomplete OOF coverage")
    np.save(OUT, oof)
    from sklearn.metrics import average_precision_score

    meta = {
        "schema": "campaign2.civil.semantic_base_oof.v1",
        "note": "C3' fallback OOF (C2' official OOF file was not on disk at run time); same split/config as civil_oof.py",
        "file": str(OUT.relative_to(ROOT)), "shape": list(oof.shape), "targets": TARGETS,
        "target_indices_in_LABELS": TARGET_IDX, "alpha": ALPHA, "folds": folds,
        "train_oof_average_precision": {t: round(float(average_precision_score(y[:, TARGET_IDX[j]], oof[:, j])), 6)
                                        for j, t in enumerate(TARGETS)},
        "test_read": False, "validation_used_for_fit": False,
        "runtime_s": round(time.time() - t_all, 1),
    }
    META.write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta["train_oof_average_precision"]), f"wrote {OUT} in {meta['runtime_s']}s", flush=True)


if __name__ == "__main__":
    main()

"""Supplemental check for CIVIL_RESIDUAL_V1: C4 semantic residual vs C3' stronger
same-budget lexical control (`resid_C_lexical`).

Reads:
  * C4 candidate val probabilities + thresholds from `.cache/campaign2/civil_residual_v1/`
    and `results/campaign2/civil_residual_v1.json` (must run `civil_residual_exp` first);
  * C3' cached val probabilities `.cache/campaign2/civil_comments/c3_semantic_v1_val_prob_resid_C.npy`
    (5 targets, first 4 = PRIMARY) and thresholds from `results/campaign2/civil_semantic_v1.json`;
  * base val probabilities + C2 frozen thresholds.
Re-evaluates with the same paired-bootstrap engine as the C4 result JSON (B=2000,
seed 20261220; `agentxgb.evaluation.paired_delta_multilabel`), writes
`results/campaign2/civil_residual_v1_stronglex.json`.

Discovery only: train200k -> dedup val; **the test split is never read**.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from agentxgb import BOOTSTRAP_SEED, evaluation as ev  # noqa: E402
from experiments.campaign2 import civil_residual_exp as cx  # noqa: E402

CACHE = cx.CACHE
STATE_DIR = cx.STATE_DIR
OUT = ROOT / "results" / "campaign2" / "civil_residual_v1_stronglex.json"
C4_JSON = ROOT / "results" / "campaign2" / "civil_residual_v1.json"
C3_JSON = ROOT / "results" / "campaign2" / "civil_semantic_v1.json"
C3_PROB = CACHE / "c3_semantic_v1_val_prob_resid_C.npy"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> dict:
    y = np.load(CACHE / "val_y_primary.npy")
    base_p = np.load(CACHE / "val_prob_charword_sgd.npy")[:, cx.PRIMARY_IDX].astype(np.float64)
    cand_p = np.load(STATE_DIR / "fit_arrays.npz")["semantic_s42"].astype(np.float64)
    lex_all = np.load(C3_PROB)
    if lex_all.shape != (len(y), 5):
        raise ValueError(f"unexpected C3 resid_C prob shape {lex_all.shape}")
    lex_p = lex_all[:, :len(cx.PRIMARY)].astype(np.float64)
    res = json.loads(C4_JSON.read_text())
    c3 = json.loads(C3_JSON.read_text())
    cand_th = np.asarray(res["models"]["semantic_residual"]["thresholds"], dtype=np.float64)
    base_th = np.asarray(res["base"]["thresholds_primary"], dtype=np.float64)
    lex_th = np.asarray(c3["models"]["resid_C_lexical"]["thresholds"], dtype=np.float64)
    B, seed = 2000, BOOTSTRAP_SEED

    def run(label, pa, pb, tha, thb):
        t0 = time.time()
        tox = ev.paired_delta_multilabel(
            y[:, [0]], pa[:, [0]], pb[:, [0]],
            thresholds_a=[float(tha[0])], thresholds_b=[float(thb[0])], metric="mAP",
            metrics=["mAP", "macro_f1", "macro_auc"], labels=["toxicity"],
            B=B, seed=seed)
        four = ev.paired_delta_multilabel(
            y, pa, pb, thresholds_a=tha, thresholds_b=thb, metric="mAP",
            metrics=list(ev.MULTILABEL_METRICS), labels=cx.PRIMARY, B=B, seed=seed)
        log(f"{label}: toxAP d={tox['delta']['mAP']:+.6f} "
            f"[{tox['ci_low']['mAP']:+.6f},{tox['ci_high']['mAP']:+.6f}] "
            f"4mAP d={four['delta']['mAP']:+.6f} "
            f"[{four['ci_low']['mAP']:+.6f},{four['ci_high']['mAP']:+.6f}] "
            f"4macroF1 d={four['delta']['macro_f1']:+.6f} "
            f"[{four['ci_low']['macro_f1']:+.6f},{four['ci_high']['macro_f1']:+.6f}] "
            f"({round(time.time() - t0, 1)}s)")
        return {"toxicity": tox, "four_task": four}

    out = {
        "schema": "campaign2.civil.residual_v1.stronglex_supplement",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": "C4 semantic residual vs C3' stronger same-budget lexical control (resid_C, 59 cols "
                "mined word 1-2g + char_wb 3-5g). Re-evaluated with the same paired bootstrap "
                "engine as the C4 result JSON (B=2000, seed 20261220). Val discovery only; "
                "test never read.",
        "inputs": {
            "c4_candidate": "results/campaign2/civil_residual_v1.json models.semantic_residual",
            "c4_candidate_prob": ".cache/campaign2/civil_residual_v1/fit_arrays.npz semantic_s42",
            "c3_resid_C_prob": ".cache/campaign2/civil_comments/c3_semantic_v1_val_prob_resid_C.npy [:4]",
            "c3_resid_C_prob_sha256": cx._sha256_file(C3_PROB),
            "c3_resid_C_thresholds": [float(x) for x in lex_th],
            "c3_resid_C_source": "results/campaign2/civil_semantic_v1.json models.resid_C_lexical",
            "thresholds_c4_candidate": [float(x) for x in cand_th],
            "thresholds_base": [float(x) for x in base_th],
            "c3_lex_columns": 59, "c4_semantic_columns": 57,
        },
        "comparisons": {},
        "bootstrap": {"B": B, "seed": int(seed),
                      "engine": "agentxgb.evaluation.paired_delta_multilabel"},
        "discipline": {"test_labels_read": False, "val_rows": int(len(y))},
    }
    out["comparisons"]["c4_semantic_minus_c3_resid_C"] = run(
        "c4_semantic - c3_resid_C", cand_p, lex_p, cand_th, lex_th)
    out["comparisons"]["c3_resid_C_minus_base"] = run(
        "c3_resid_C - base", lex_p, base_p, lex_th, base_th)
    cx._json_dump(OUT, out)
    log(f"wrote {OUT}")
    return out


if __name__ == "__main__":
    main()

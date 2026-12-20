"""Print the markdown tables of `docs/campaign2/CIVIL_SEMANTIC_V1.md` from
`results/campaign2/civil_semantic_v1.json` (numbers only; the narrative is written by hand).

    .venv/bin/python -m experiments.campaign2.civil_semantic_report
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "campaign2" / "civil_semantic_v1.json"


def f(x, nd=4, sign=False):
    if x is None:
        return "—"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def ci(d, nd=4):
    return f"{d['delta']:+.{nd}f} [{d['ci_low']:+.{nd}f}, {d['ci_high']:+.{nd}f}]"


def subgroups(R: dict) -> None:
    """Descriptive identity-subgroup sensitivity on val (annex B 6.2): does the semantic block
    change errors on rows that merely MENTION an identity term?  Aggregate numbers only."""
    import sys

    import numpy as np
    import pandas as pd
    from sklearn.metrics import average_precision_score

    sys.path.insert(0, str(ROOT))
    from experiments.campaign2 import civil_baselines as base
    from experiments.campaign2 import civil_semantic as cs

    D = base.DIR
    ycols = [f"y_{c}" for c in cs.TARGETS]
    va = pd.read_parquet(D / "validation_dedup.parquet", columns=ycols)
    y = va[ycols].to_numpy(np.int8)
    F = np.load(D / f"c3_semantic_val_{cs.module_hash()[:12]}.npy")
    idx = {c: i for i, c in enumerate(cs.SEMANTIC_COLUMNS)}
    p_base = np.load(D / "val_prob_charword_sgd.npy")[:, [base.LABELS.index(c) for c in cs.TARGETS]].astype(np.float64)
    p_A = np.load(D / "c3_semantic_v1_val_prob_resid_A.npy").astype(np.float64)
    th_b = np.array(R["models"]["base"]["thresholds"])
    th_a = np.array(R["models"]["resid_A"]["thresholds"])
    ia = cs.TARGETS.index("identity_attack")
    tx = cs.TARGETS.index("toxicity")
    rows = []
    for name in ["id_religion", "id_race_ethnicity", "id_sexual_orientation", "id_gender", "id_disability",
                 "id_immigrant", "id_any"]:
        m = F[:, idx[name]] > 0
        n = int(m.sum())
        if n < 50 or y[m, ia].sum() < 5:
            continue
        neg = m & (y[:, ia] == 0)
        rows.append({
            "subgroup": name, "n_val": n, "toxicity_rate": float(y[m, tx].mean()),
            "identity_attack_rate": float(y[m, ia].mean()),
            "tox_ap_base": float(average_precision_score(y[m, tx], p_base[m, tx])),
            "tox_ap_resid_A": float(average_precision_score(y[m, tx], p_A[m, tx])),
            "ia_ap_base": float(average_precision_score(y[m, ia], p_base[m, ia])),
            "ia_ap_resid_A": float(average_precision_score(y[m, ia], p_A[m, ia])),
            "ia_fpr_base": float((p_base[neg, ia] >= th_b[3]).mean()),
            "ia_fpr_resid_A": float((p_A[neg, ia] >= th_a[3]).mean()),
            "ia_fnr_base": float((p_base[m & (y[:, ia] == 1), ia] < th_b[3]).mean()),
            "ia_fnr_resid_A": float((p_A[m & (y[:, ia] == 1), ia] < th_a[3]).mean()),
        })
    (ROOT / "results" / "campaign2" / "civil_semantic_v1_subgroups.json").write_text(json.dumps(rows, indent=1))
    print("\n### identity-subgroup sensitivity (val, descriptive)\n")
    print("| subgroup (val rows mentioning the identity vocabulary) | n | toxicity rate | identity_attack rate | tox AP base → resid_A | identity_attack AP base → resid_A | identity_attack FPR base → resid_A | identity_attack FNR base → resid_A |")
    print("|---|---:|---:|---:|---|---|---|---|")
    for r in rows:
        print(f"| `{r['subgroup']}` | {r['n_val']} | {r['toxicity_rate']:.4f} | {r['identity_attack_rate']:.4f} | "
              f"{r['tox_ap_base']:.4f} → {r['tox_ap_resid_A']:.4f} | {r['ia_ap_base']:.4f} → {r['ia_ap_resid_A']:.4f} | "
              f"{r['ia_fpr_base']:.4f} → {r['ia_fpr_resid_A']:.4f} | {r['ia_fnr_base']:.4f} → {r['ia_fnr_resid_A']:.4f} |")


def main() -> None:
    R = json.loads(RES.read_text())
    M, D = R["models"], R["deltas"]
    order = ["base", "resid_A", "resid_A_frames", "resid_A_lexicons", "resid_C_lexical", "resid_struct",
             "placebo_shuffled", "placebo_samesupport", "A_alone"]
    print("### models\n")
    print("| model | cols | toxicity AP (primary) | 4-task macro PR-AUC | 4-task macro-F1 (val-tuned) | macro-F1@0.5 | macro ROC-AUC | threat AP (descriptive) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    cols = {"base": "—", "resid_A": 59, "resid_A_frames": 28, "resid_A_lexicons": 31, "resid_C_lexical": 59,
            "resid_struct": 8, "placebo_shuffled": 59, "placebo_samesupport": 59, "A_alone": 59}
    for k in order:
        m = M[k]
        print(f"| `{k}` | {cols[k]} | {f(m['tox_ap'])} | {f(m['macro_ap4'])} | {f(m['macro_f1'])} | "
              f"{f(m['macro_f1_at_0.5'])} | {f(m['macro_auc4'])} | {f(m['threat_ap_descriptive'])} |")
    print("\n### per-task AP\n")
    tasks = ["toxicity", "insult", "obscene", "identity_attack"]
    print("| model | " + " | ".join(tasks) + " |")
    print("|---|" + "---:|" * 4)
    for k in order:
        m = M[k]
        print(f"| `{k}` | " + " | ".join(f(m["per_task_ap"][t]) for t in tasks) + " |")
    print("\n### per-task F1 (val-tuned thresholds)\n")
    print("| model | " + " | ".join(tasks) + " |")
    print("|---|" + "---:|" * 4)
    for k in order:
        m = M[k]
        print(f"| `{k}` | " + " | ".join(f(m["per_task_f1"][t]) for t in tasks) + " |")
    print("\n### deltas\n")
    print("| comparison (val, paired bootstrap B=%d) | Δtoxicity AP [95%% CI] | MDE80 | p | Δ4-task macro PR-AUC [95%% CI] | Δ4-task macro-F1 [95%% CI] |" % R["evaluation"]["B"])
    print("|---|---|---:|---:|---|---|")
    for k, d in D.items():
        print(f"| `{k}` | {ci(d['tox_ap'])} | {f(d['tox_ap']['mde80'])} | {f(d['tox_ap']['p_two_sided'], 3)} | "
              f"{ci(d['macro_ap4'])} | {ci(d['macro_f1'])} |")
    print("\n### per-task F1 deltas (resid_A - base)\n")
    d = D["resid_A - base"]
    print("| task | ΔF1 [95% CI] |")
    print("|---|---|")
    for t in tasks:
        print(f"| {t} | {d['per_task_f1_delta'][t]:+.4f} [{d['per_task_f1_ci_low'][t]:+.4f}, {d['per_task_f1_ci_high'][t]:+.4f}] |")
    print("\n### lexical control top features\n")
    print("| feature | target | train support | residual gain |")
    print("|---|---|---:|---:|")
    for x in R["lexical_control"]["features"][:20]:
        print(f"| `{x['gloss']}` | {x['target']} | {x['support_train']} | {x['score']:.2f} |")
    print(f"\nlexical candidates: {R['lexical_control']['n_candidates']}")
    print("\n### predicate support / precision (train, top by support)\n")
    st = sorted(R["predicate_stats_train"], key=lambda s: -s["support"])
    print("| predicate | family | train support | rate | first-target precision | lift | coverage of positives |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for s in st:
        t = next(iter(s["targets"].values()))
        print(f"| `{s['id']}` | {s['family']} | {s['support']} | {s['support_rate']:.4f} | {f(t['precision'])} | "
              f"{f(t['lift'], 2)} | {f(t['coverage'])} |")
    subgroups(R)


if __name__ == "__main__":
    main()

"""Assemble docs/campaign2/CURLIE_SEMANTIC_V1.md from results/campaign2/curlie_semantic_v1*.json.

Usage: ``uv run python -I experiments/campaign2/curlie_semantic_report.py``
Narrative template: ``docs/campaign2/_curlie_semantic_v1_narrative.md``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "campaign2"
DOC = ROOT / "docs" / "campaign2"
NAMES = ["Arts", "Business", "Computers", "Games", "Health", "Home", "Kids and Teens", "News", "Recreation",
         "Reference", "Science", "Shopping", "Society", "Sports"]


def f(x, n=4):
    return "—" if x is None else f"{x:.{n}f}"


def sg(x, n=4):
    return "—" if x is None else f"{x:+.{n}f}"


def ci(d):
    if d is None:
        return "—"
    return f"{sg(d['delta'])} [{sg(d['ci_low'])}, {sg(d['ci_high'])}]"


def pred_table(rows, top=30):
    rows = sorted(rows, key=lambda r: -r["n_hit_train"])
    out = ["| 谓词 | 类型 | 期望类 | 词条数 | train 命中 | 覆盖率 | 精确率（期望类） | 实际最多类 |", "|---|---|---|---:|---:|---:|---:|---|"]
    for r in rows[:top]:
        out.append(f"| `{r['id']}` | {r['kind']} | {NAMES[r['expected_class']]} | {r['n_terms']} | {r['n_hit_train']} | "
                   f"{f(r['coverage_train'], 4)} | {f(r['precision_expected'], 3)} | "
                   f"{NAMES[r['argmax_class']] if r['argmax_class'] is not None else '—'} |")
    return "\n".join(out)


def class_table(rows):
    out = ["| 期望类 | 谓词数 | 命中行合计（去重前） | 覆盖率最高谓词 | 类内精确率中位数 |", "|---|---:|---:|---|---:|"]
    for c in range(14):
        rs = [r for r in rows if r["expected_class"] == c]
        if not rs:
            continue
        top = max(rs, key=lambda r: r["n_hit_train"])
        precs = sorted(r["precision_expected"] for r in rs if r["precision_expected"] is not None)
        med = precs[len(precs) // 2] if precs else None
        out.append(f"| {NAMES[c]} | {len(rs)} | {sum(r['n_hit_train'] for r in rs)} | `{top['id']}`（{f(top['coverage_train'], 4)}） | {f(med, 3)} |")
    return "\n".join(out)


def model_table(res):
    out = ["| 模型 | val accuracy | val macro-F1 |", "|---|---:|---:|"]
    for name, m in res["models"].items():
        out.append(f"| `{name}` | {f(m['accuracy'])} | {f(m['macro_f1'])} |")
    return "\n".join(out)


def delta_table(res):
    out = ["| 比较 | Δaccuracy [95% CI] | MDE80 | Δmacro-F1 [95% CI] | MDE80 |", "|---|---|---:|---|---:|"]
    for name, d in res["deltas"].items():
        out.append(f"| `{name}` | {ci(d['accuracy'])} | {f(d['accuracy']['mde80'])} | {ci(d['macro_f1'])} | {f(d['macro_f1']['mde80'])} |")
    return "\n".join(out)


def per_class_table(res):
    names = list(res["models"].keys())
    out = ["| 类别 | train 先验 | " + " | ".join(f"`{n}`" for n in names) + " |", "|---|---:|" + "---:|" * len(names)]
    pcs = {n: res["models"][n]["per_class_f1"] for n in names}
    for c in range(14):
        out.append(f"| {NAMES[c]} | {f(res['class_prior_train'][c], 3)} | " + " | ".join(f(pcs[n][c], 3) for n in names) + " |")
    return "\n".join(out)


def weak_table(res):
    out = ["| 最弱类（`sem_xgb`） | val F1 | train 先验 |", "|---|---:|---:|"]
    for c in res["error_analysis"]["sem_xgb_weakest_classes"]:
        out.append(f"| {c['name']} | {f(c['f1'], 3)} | {f(c['prior'], 4)} |")
    return "\n".join(out)


def conf_table(res):
    out = ["| 真实类 | 被判为 | 行数 |", "|---|---|---:|"]
    for c in res["error_analysis"]["top_confusions_sem_xgb"][:8]:
        out.append(f"| {c['true']} | {c['pred']} | {c['n']} |")
    return "\n".join(out)


def main() -> None:
    v1 = json.loads((RES / "curlie_semantic_v1.json").read_text())
    v11 = json.loads((RES / "curlie_semantic_v1_1.json").read_text())
    text = (DOC / "_curlie_semantic_v1_narrative.md").read_text(encoding="utf-8")
    tables = {
        "T_PRED_V1": pred_table(v1["predicates"], 30),
        "T_CLASS_V1": class_table(v1["predicates"]),
        "T_MODEL_V1": model_table(v1),
        "T_DELTA_V1": delta_table(v1),
        "T_PERCLASS_V1": per_class_table(v1),
        "T_PRED_V11": pred_table([r for r in v11["predicates"] if r["id"].startswith("kw2_")], 20),
        "T_MODEL_V11": model_table(v11),
        "T_DELTA_V11": delta_table(v11),
        "T_PERCLASS_V11": per_class_table(v11),
        "T_WEAK_V1": weak_table(v1),
        "T_CONF_V1": conf_table(v1),
        "T_WEAK_V11": weak_table(v11),
    }
    def m(res, model, metric):
        return f(res["models"][model][metric])

    def d(res, comp, metric):
        return ci(res["deltas"][comp][metric])

    for ver, res in (("V1", v1), ("V11", v11)):
        for model in ("B_maj", "sem_rule", "sem_lr", "sem_xgb", "B_tfidf", "B_tfidf+sem", "B_xgb_svd", "B_xgb_svd+sem"):
            for metric in ("accuracy", "macro_f1"):
                tables[f"{ver}_{model.upper()}_{metric.upper()}"] = m(res, model, metric)
        for comp, short in (("sem_rule - B_maj", "DRULE"), ("sem_xgb - B_tfidf", "DSEMXGB"), ("B_tfidf+sem - B_tfidf", "DCOMB"),
                            ("B_xgb_svd+sem - B_xgb_svd", "DXGB")):
            for metric in ("accuracy", "macro_f1"):
                tables[f"{ver}_{short}_{metric.upper()}"] = d(res, comp, metric)
    for k, v in tables.items():
        text = text.replace("{{" + k + "}}", v)
    left = [ln for ln in text.splitlines() if "{{" in ln]
    if left:
        raise SystemExit(f"unresolved placeholders: {left[:3]}")
    (DOC / "CURLIE_SEMANTIC_V1.md").write_text(text, encoding="utf-8")
    print("wrote", DOC / "CURLIE_SEMANTIC_V1.md", len(text), "chars")


if __name__ == "__main__":
    main()

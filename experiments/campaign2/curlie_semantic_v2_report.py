"""Assemble docs/campaign2/CURLIE_SEMANTIC_V2.md from results/campaign2/curlie_semantic_v2.json.

Usage: ``uv run python -I experiments/campaign2/curlie_semantic_v2_report.py``
Narrative template: ``docs/campaign2/_curlie_semantic_v2_narrative.md``.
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


def main() -> None:
    r = json.loads((RES / "curlie_semantic_v2.json").read_text())
    M = r["models"]
    order = [k for k in ("B_char_lr", "resid_A", "resid_B", "resid_C", "resid_A+rules", "concat_A", "concat_B") if k in M]
    t = ["| 模型 | macro-F1 | micro-F1 | mAP | macro-AUC | exact-match |", "|---|---:|---:|---:|---:|---:|"]
    for k in order:
        m = M[k]["metrics"]
        t.append(f"| `{k}` | {f(m['macro_f1'])} | {f(m['micro_f1'])} | {f(m['mAP'])} | {f(m['macro_auc'])} | {f(m['exact_match'])} |")
    T_MODELS = "\n".join(t)

    t = ["| 比较（val，配对 bootstrap B=2000） | Δmacro-F1 [95% CI] | MDE80 | p | Δmicro-F1 [95% CI] |", "|---|---|---:|---:|---|"]
    for k, d in r["deltas"].items():
        t.append(f"| `{k}` | {ci(d['macro_f1'])} | {f(d['macro_f1']['mde80'])} | {f(d['macro_f1']['p_two_sided'], 3)} | {ci(d['micro_f1'])} |")
    T_DELTAS = "\n".join(t)

    def pc(model, cls):
        v = M[model]["per_class_f1"]
        if not isinstance(v, dict):
            return None
        return v.get(cls, v.get(str(NAMES.index(cls))))      # evaluator keys are "0".."13" by default

    dB = r["deltas"].get("resid_A - B_char_lr", {})
    dC = r["deltas"].get("resid_B - B_char_lr", {})
    t = ["| 类 | `B_char_lr` F1 | `resid_A` | `resid_B` | `resid_C` | Δ(`resid_A` − base) [95% CI] | Δ(`resid_B` − base) |", "|---|---:|---:|---:|---:|---|---:|"]
    for c in NAMES:
        key = str(NAMES.index(c))
        dd = (dB.get("per_class_f1_delta") or {}).get(key) if isinstance(dB.get("per_class_f1_delta"), dict) else None
        lo = (dB.get("per_class_f1_ci_low") or {}).get(key) if isinstance(dB.get("per_class_f1_ci_low"), dict) else None
        hi = (dB.get("per_class_f1_ci_high") or {}).get(key) if isinstance(dB.get("per_class_f1_ci_high"), dict) else None
        dstr = f"{sg(dd)} [{sg(lo)}, {sg(hi)}]" if dd is not None else "—"
        d2 = (dC.get("per_class_f1_delta") or {}).get(key) if isinstance(dC.get("per_class_f1_delta"), dict) else None
        t.append(f"| {c} | {f(pc('B_char_lr', c), 3)} | {f(pc('resid_A', c), 3)} | {f(pc('resid_B', c), 3)} | {f(pc('resid_C', c), 3)} | {dstr} | {sg(d2) if d2 is not None else '—'} |")
    T_PERCLASS = "\n".join(t)

    def block_table(name, top=15):
        feats = sorted(r["blocks"][name]["features"], key=lambda x: -x["score"])[:top]
        out = [f"| 谓词（{r['blocks'][name]['desc']}） | 目标类 | train 支撑 | 残差增益 |", "|---|---|---:|---:|"]
        for x in feats:
            out.append(f"| {x['gloss']} | {NAMES[x['target_class']]} | {x['support_train']} | {f(x['score'], 2)} |")
        return "\n".join(out)

    rl = r.get("rule_layer", {})
    T_RULES = (f"- 稀有候选（支撑 5–29）满足「≥3 正例、精确率 ≥0.8、lift ≥2」：{rl.get('n_candidates', '—')} 个；送入规则层 {rl.get('n_specs', '—')} 条，"
               f"审计接受 {rl.get('n_accepted', '—')} 条。\n- 备注：{rl.get('note') or rl.get('error') or '见 JSON'}")
    rules = rl.get("rules") or []
    if rules:
        T_RULES += "\n\n| 规则 | 类 | 匹配 | 模式 |\n|---|---|---|---|\n" + "\n".join(
            f"| `{x['rule_id']}` | {NAMES[x['class_index']]} | {x['note']} | {x['mode']} |" for x in rules[:20])

    ba = r["base_alignment"]
    T_BASE = (f"- 基线配置：{ba['base']}\n- 本轮重拟合的 val 概率与 C2 缓存（`val_prob_char_lr.npy`）的最大绝对差：{ba['c2_val_prob_max_abs_diff_vs_my_refit']:.2e}\n"
              f"- base OOF：{len(ba['oof_folds'])} 折（{ba['oof_folds']}）；残差阶段 {ba['residual_stage']['n_estimators']} 棵树（{ba['residual_stage']['note']}）")

    def mm(model, metric):
        return f(M[model]["metrics"][metric]) if model in M else "—"

    def dd(comp, metric="macro_f1"):
        return ci(r["deltas"][comp][metric]) if comp in r["deltas"] else "—"

    tables: dict = {}
    for model in order:
        for metric in ("macro_f1", "micro_f1", "mAP"):
            tables[f"{model.upper()}_{metric.upper()}"] = mm(model, metric)
    for comp, short in (("resid_A - B_char_lr", "DA"), ("resid_B - B_char_lr", "DB"), ("resid_C - B_char_lr", "DC"),
                        ("resid_B - resid_C (composition vs lexical control)", "DBC"),
                        ("resid_A - resid_C (a-priori semantic vs lexical control)", "DAC"),
                        ("resid_A - resid_B (a-priori vs composition)", "DAB"),
                        ("resid_A+rules - resid_A", "DRULES"), ("concat_A - B_char_lr", "DCONA"), ("concat_B - B_char_lr", "DCONB")):
        tables[f"{short}_MACRO"] = dd(comp)
        tables[f"{short}_MICRO"] = dd(comp, "micro_f1")
        tables[f"{short}_MDE"] = f(r["deltas"][comp]["macro_f1"]["mde80"]) if comp in r["deltas"] else "—"
    tables.update({"T_MODELS": T_MODELS, "T_DELTAS": T_DELTAS, "T_PERCLASS": T_PERCLASS,
                   "T_BLOCK_A": block_table("A"), "T_BLOCK_B": block_table("B"), "T_BLOCK_C": block_table("C"),
                   "T_RULES": T_RULES, "T_BASE": T_BASE})
    for k, v in tables.items():
        if not k.startswith("T_"):
            continue
        print(f"--- {k} ---\n{v}\n")
    text = (DOC / "_curlie_semantic_v2_narrative.md").read_text(encoding="utf-8") if (DOC / "_curlie_semantic_v2_narrative.md").exists() else ""
    if text:
        for k, v in tables.items():
            text = text.replace("{{" + k + "}}", v)
        left = [ln for ln in text.splitlines() if "{{" in ln]
        if left:
            raise SystemExit(f"unresolved placeholders: {left[:5]}")
        (DOC / "CURLIE_SEMANTIC_V2.md").write_text(text, encoding="utf-8")
        print("wrote", DOC / "CURLIE_SEMANTIC_V2.md", len(text), "chars")


if __name__ == "__main__":
    main()

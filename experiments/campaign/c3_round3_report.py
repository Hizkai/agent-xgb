"""Assemble docs/campaign/SEMANTICS_3.md from results/campaign/c3_round3*.json.

Usage: ``uv run python experiments/campaign/c3_round3_report.py``
Narrative template: ``docs/campaign/_semantics_3_narrative.md`` (``{{T_*}}`` placeholders).
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "campaign"
DOC = ROOT / "docs" / "campaign"
SEEDS = ["42", "20261220", "7"]


def f(x, n=4):
    return "—" if x is None else f"{x:.{n}f}"


def sg(x, n=4):
    return "—" if x is None else f"{x:+.{n}f}"


def ci(d, n=4):
    if d is None:
        return "—"
    return f"{sg(d['delta'], n)} [{sg(d['ci_low'], n)}, {sg(d['ci_high'], n)}]"


def main() -> None:
    r = json.loads((RES / "c3_round3.json").read_text())
    dsh = json.loads((RES / "c3_round3_dsh.json").read_text())
    e = r["error_analysis_struct_seed42"]
    U = r["U"]

    # ---- error analysis: cue table ---------------------------------------
    t = ["| 线索（行级，U 池） | 行数 | 正例行 | precision | 命中行的平均百分位 | 正例行的平均百分位 | 正例行在前 5% | 正例行低于负例中位数 |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c in e["cues"]:
        t.append(f"| `{c['cue']}` | {c['rows']} | {c['pos_rows']} | {f(c['precision'], 3)} | {f(c['mean_pct_all'], 3)} | "
                 f"{f(c['pos_mean_pct'], 3)} | {c['pos_in_top5pct']} | {c['pos_below_neg_median']} |")
    T_CUES = "\n".join(t)

    w = e["pos_rows_by_window"]
    T_WIN = ("| 窗口 | 正例行 | 进前 5%（caught） | 低于负例中位数（missed） | R@5% |\n|---|---:|---:|---:|---:|\n"
             + "\n".join(f"| {k} | {v['pos']} | {v['caught_top5pct']} | {v['missed']} | {f(v['caught_top5pct'] / v['pos'], 3)} |"
                         for k, v in w.items())
             + f"\n| 合计 | {e['n_pos_rows']} | {e['caught_top5pct_rows']} | {e['missed_below_neg_median_rows']} | "
               f"{f(e['caught_top5pct_rows'] / e['n_pos_rows'], 3)} |")

    keys = list(e["missed_vs_caught_struct_d"].keys())
    T_STRUCT = ("| struct 特征 | d（missed − caught，正例内） | d（正例 − 负例） |\n|---|---:|---:|\n"
                + "\n".join(f"| `{k}` | {sg(e['missed_vs_caught_struct_d'][k], 2)} | "
                            f"{sg(e['pos_vs_neg_struct_d'].get(k), 2) if k in e['pos_vs_neg_struct_d'] else '—'} |" for k in keys))

    # ---- U hybrids --------------------------------------------------------
    t = ["| 候选 | seed 42 AUC | ΔAUC vs struct [95% CI] | MDE80 | ΔAP [CI] | ΔR@5% [CI] | seed 20261220 Δ | seed 7 Δ | 3-seed 均值 Δ | Δ>0 种子数 |",
         "|---|---:|---|---:|---|---|---:|---:|---:|---:|"]
    t.append(f"| `struct`（基线） | {f(U['struct']['42']['roc_auc'])} | — | — | — | — | — | — | — | — |")
    for name, per in U["hybrids"].items():
        d = U["deltas_vs_struct"][name]
        oth = d.get("auc_other_seeds", {})
        t.append(f"| `{name}` | {f(per['42']['roc_auc'])} | {ci(d['roc_auc'])} | {f(d['roc_auc']['mde80'])} | "
                 f"{ci(d['average_precision'])} | {ci(d['recall_at_5pct'], 3)} | "
                 f"{sg(oth.get('20261220', {}).get('delta'))} | {sg(oth.get('7', {}).get('delta'))} | "
                 f"{sg(per['mean_delta_3seed'])} | {per['n_seeds_positive']}/3 |")
    T_U = "\n".join(t)

    # ---- D1 ---------------------------------------------------------------
    t = ["| 切点 | 候选 | ROC-AUC | AP | R@5% | ΔAUC vs struct [95% CI] | MDE80 |", "|---|---|---:|---:|---:|---|---:|"]
    for cut, o in r["D1"].items():
        t.append(f"| {cut} | `struct`（基线） | {f(o['struct']['roc_auc'])} | — | — | — | — |")
        for name, v in o["hybrids"].items():
            t.append(f"| {cut} | `{name}` | {f(v['roc_auc'])} | {f(v['average_precision'])} | {f(v['recall_at_5pct'], 3)} | "
                     f"{ci(v['delta_auc'])} | {f(v['delta_auc']['mde80'])} |")
    T_D1 = "\n".join(t)
    T_D1FLAGS = ("| 切点 | 评分窗行数 / 正例 | 泄密页行（正例） | 键盘记录行（正例） | after-hours 行（正例） |\n|---|---:|---|---|---|\n"
                 + "\n".join(f"| {cut} | {o['n_score']} / {o['n_score_pos']} | {o['flag_rows']['leak']}（{o['flag_pos_rows']['leak']}） | "
                             f"{o['flag_rows']['keyl']}（{o['flag_pos_rows']['keyl']}） | {o['flag_rows']['night']}（{o['flag_pos_rows']['night']}） |"
                             for cut, o in r["D1"].items()))

    # ---- gates ------------------------------------------------------------
    g = U["deltas_vs_struct"]["gate_scen_night"]
    d1g = r["D1"]["2010-06-30"]["hybrids"]["gate_scen_night"]["delta_auc"]
    d1s = r["D1"]["2010-04-30"]["hybrids"]["gate_scen_night"]["delta_auc"]
    ok = lambda b: "过" if b else "**不过**"  # noqa: E731
    T_GATES = "\n".join([
        "| 门 | 阈值（PROTOCOL_V2 §7.2） | `gate_scen_night` 读数 | 结论 |", "|---|---|---|---|",
        f"| A1 | D1 主切点 ΔAUC > 0 且 CI 下界 > −0.01 | {ci(d1g)} | {ok(d1g['delta'] > 0 and d1g['ci_low'] > -0.01)} |",
        f"| A2 | U（seed 42）整簇 ΔAUC CI 下界 ≥ −0.02 | {ci(g['roc_auc'])} | {ok(g['roc_auc']['ci_low'] >= -0.02)} |",
        f"| A3 | U ΔAP CI 下界 ≥ −0.03；ΔR@5% CI 下界 ≥ −0.05 | ΔAP {ci(g['average_precision'])}；ΔR@5% {ci(g['recall_at_5pct'], 3)} | "
        f"{ok(g['average_precision']['ci_low'] >= -0.03 and g['recall_at_5pct']['ci_low'] >= -0.05)} |",
        f"| （参考）D1 敏感性切点 | 非门，仅方向 | {ci(d1s)} | 同号 |",
    ])

    # ---- DSH --------------------------------------------------------------
    n = dsh["namer"]
    resp = n.get("response") or {}
    T_DSH = ("\n".join([
        "| 项 | 值 |", "|---|---|",
        f"| 被漏掉的正例 | {dsh['missed_rows']} 行 / {dsh['missed_users']} 用户（正例行低于负例中位数） |",
        f"| 显著富集 host（FDR 0.05，支撑 ≥30 用户） | {dsh['n_significant_hosts']} 个 / {dsh['n_hosts']} 个 host |",
        "| 交给 namer 的 host | " + "、".join(f"`{h}`" for h in dsh["candidate"]["hosts"]) + " |",
        f"| namer 结论 | **{n['status']}**（{n['source']}，{n.get('duration_s')}s） |",
        f"| 理由 | {resp.get('reason') or resp.get('name') or n.get('error')} |",
    ]))
    T_DSHTOP = ("| host | 被漏正例中的命中用户数 | 总用户数 | 富集倍数 | p | q(BH) |\n|---|---:|---:|---:|---:|---:|\n"
                + "\n".join(f"| `{h['host']}` | {h['a']} | {h['n_users']} | {f(h['enrichment'], 2)} | {f(h['p_value'], 4)} | {f(h['q_value'], 2)} |"
                            for h in dsh["top_enriched_hosts"][:8]))

    out = (DOC / "_semantics_3_narrative.md").read_text(encoding="utf-8")
    for k, v in {"T_CUES": T_CUES, "T_WIN": T_WIN, "T_STRUCT": T_STRUCT, "T_U": T_U, "T_D1": T_D1,
                 "T_D1FLAGS": T_D1FLAGS, "T_GATES": T_GATES, "T_DSH": T_DSH, "T_DSHTOP": T_DSHTOP}.items():
        out = out.replace("{{" + k + "}}", v)
    left = [ln for ln in out.splitlines() if "{{" in ln]
    if left:
        raise SystemExit(f"unresolved placeholders: {left[:3]}")
    (DOC / "SEMANTICS_3.md").write_text(out, encoding="utf-8")
    print("wrote", DOC / "SEMANTICS_3.md", len(out), "chars")


if __name__ == "__main__":
    main()

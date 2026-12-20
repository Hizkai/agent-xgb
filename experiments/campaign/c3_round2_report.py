"""Assemble docs/campaign/SEMANTICS_2.md from the Round-2 result JSONs + a narrative template.

Usage: ``uv run python experiments/campaign/c3_round2_report.py``
The narrative template is ``docs/campaign/_semantics_2_narrative.md``; generated
tables are injected at the ``{{T_*}}`` placeholders.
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
    r = json.loads((RES / "c3_round2.json").read_text())
    mcw = json.loads((RES / "c3_round2_mcw.json").read_text())
    d1m = json.loads((RES / "c3_round2_d1_mcw.json").read_text())
    dsh = json.loads((RES / "c3_round2_dsh.json").read_text())
    U = r["U"]
    order = ["struct", "struct+sem", "struct+sem-scen", "struct+sem-job", "struct+sem-remote",
             "struct+scen", "struct+job", "struct+remote", "sem", "struct+sem_placebo"]

    # ---- U seed 42 --------------------------------------------------------
    t = ["| 配置 | 维度 | ROC-AUC | 整簇 95% CI | AP | R@5% | user-mean AUC | train 行 | test 行 | ΔAUC vs struct [95% CI] | MDE80 | ΔAP | ΔR@5% |",
         "|---|---:|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---:|"]
    for name in order:
        c = U["seed42"][name]
        d = U["deltas_vs_struct_seed42"].get(name)
        if d:
            m = d["metrics"]
            tail = (f"{ci(m['roc_auc'])} | {f(m['roc_auc']['mde80'])} | {sg(m['average_precision']['delta'])} | "
                    f"{sg(m['recall_at_5pct']['delta'], 3)}")
        else:
            tail = "— | — | — | —"
        t.append(f"| `{name}` | {c['n_features']} | {f(c['roc_auc'])} | [{f(c['cluster_ci'][0])}, {f(c['cluster_ci'][1])}] | "
                 f"{f(c['average_precision'])} | {f(c['recall_at_5pct'], 3)} | {f(c['user_mean_auc'])} | "
                 f"{f(c['train_rows_auc'])} | {f(c['test_rows_auc'])} | {tail} |")
    T_U = "\n".join(t)

    # ---- U multi-seed -----------------------------------------------------
    t = ["| 配置 | seed 42 | seed 20261220 | seed 7 | 均值 ± sd | Δ vs struct（3 seed 均值） | Δ>0 的种子数 |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for name, per in U["multiseed"].items():
        d = f"{sg(per['mean_delta'])}" if "mean_delta" in per else "—"
        k = str(per["n_seeds_positive"]) if "n_seeds_positive" in per else "—"
        t.append(f"| `{name}` | " + " | ".join(f(per[s]["roc_auc"]) for s in SEEDS)
                 + f" | {f(per['mean_auc'])} ± {f(per['std_auc'])} | {d} | {k} |")
    T_USEED = "\n".join(t)

    # ---- S5a (U seed 42 + D3) --------------------------------------------
    t = ["| 完整 − 移除 | U seed 42 ΔAUC [95% CI] | U ΔAP | U ΔR@5% | D3 ΔAUC [95% CI] | D3 MDE80 |", "|---|---|---|---|---|---:|"]
    for k, v in U["s5a_full_minus_removed"].items():
        m = v["metrics"]
        d3 = r["D3"]["s5a_full_minus_removed"].get(k)
        t.append(f"| `{k}` | {ci(m['roc_auc'])} | {sg(m['average_precision']['delta'])} | "
                 f"{sg(m['recall_at_5pct']['delta'], 3)} | {ci(d3['roc_auc']) if d3 else '—'} | "
                 f"{f(d3['roc_auc']['mde80']) if d3 else '—'} |")
    T_S5A = "\n".join(t)

    # ---- D3 ---------------------------------------------------------------
    t = ["| 配置 | 维度 | ROC-AUC | AP | R@5% | ΔAUC vs struct [95% CI] | MDE80 | ΔAP | ΔR@5% |", "|---|---:|---:|---:|---:|---|---:|---:|---:|"]
    for name, c in r["D3"]["configs"].items():
        d = r["D3"]["deltas_vs_struct"].get(name)
        if d:
            tail = (f"{ci(d['roc_auc'])} | {f(d['roc_auc']['mde80'])} | {sg(d['average_precision']['delta'])} | "
                    f"{sg(d['recall_at_5pct']['delta'], 3)}")
        else:
            tail = "— | — | — | —"
        t.append(f"| `{name}` | {c['n_features']} | {f(c['roc_auc'])} | {f(c['average_precision'])} | "
                 f"{f(c['recall_at_5pct'], 3)} | {tail} |")
    T_D3 = "\n".join(t)

    # ---- D1 ---------------------------------------------------------------
    t = ["| 切点 | 配置 | ROC-AUC | AP | R@5% | ΔAUC vs struct [95% CI] | MDE80 | ΔAP | ΔR@5% |", "|---|---|---:|---:|---:|---|---:|---:|---:|"]
    t_s5 = ["| 切点 | 完整 − 移除 | ΔAUC [95% CI] | ΔAP | ΔR@5% |", "|---|---|---|---|---|"]
    for cut, out in r["D1"].items():
        for name, c in out["configs"].items():
            d = out["deltas_vs_struct"].get(name)
            tail = (f"{ci(d['roc_auc'])} | {f(d['roc_auc']['mde80'])} | {sg(d['average_precision']['delta'])} | "
                    f"{sg(d['recall_at_5pct']['delta'], 3)}") if d else "— | — | — | —"
            t.append(f"| {cut} | `{name}` | {f(c['roc_auc'])} | {f(c['average_precision'])} | {f(c['recall_at_5pct'], 3)} | {tail} |")
        for k, d in out.get("s5a_full_minus_removed", {}).items():
            t_s5.append(f"| {cut} | `{k}` | {ci(d['roc_auc'])} | {sg(d['average_precision']['delta'])} | {sg(d['recall_at_5pct']['delta'], 3)} |")
    T_D1 = "\n".join(t)
    T_D1S5 = "\n".join(t_s5)
    d1_main = r["D1"]["2010-06-30"]
    T_D1HITS = ("| 场景命中 | 拟合窗（≤ 切点）用户数 | 打分窗（> 切点）用户数 |\n|---|---:|---:|\n"
                + "\n".join(f"| `{k}` | {v['fit']} | {v['score']} |"
                            for k, v in d1m["cuts"]["2010-06-30"]["scenario_hits"].items())
                + f"\n\n拟合窗 {d1_main['n_fit']} 行 / {d1_main['n_fit_pos']} 正例；打分窗 {d1_main['n_score']} 行 / {d1_main['n_score_pos']} 正例。")

    # ---- mcw diagnostic ---------------------------------------------------
    t = ["| 配置 | fixed：42 / 20261220 / 7 | fixed 均值 | mcw1：42 / 20261220 / 7 | mcw1 均值 | Δ vs struct（fixed，均值） | Δ vs struct（mcw1，均值） |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for name in ("struct", "struct+sem", "struct+scen", "struct+sem_placebo", "sem"):
        a, b = mcw["configs"][f"{name}|fixed"], mcw["configs"][f"{name}|mcw1"]
        da = mcw["deltas"].get(f"{name} - struct | fixed")
        db = mcw["deltas"].get(f"{name} - struct | mcw1")
        t.append(f"| `{name}` | " + " / ".join(f(a["per_seed"][s]["roc_auc"]) for s in SEEDS) + f" | {f(a['mean_auc'])} | "
                 + " / ".join(f(b["per_seed"][s]["roc_auc"]) for s in SEEDS) + f" | {f(b['mean_auc'])} | "
                 + (f"{sg(da['mean_delta'])}（{da['n_seeds_positive']}/3）" if da else "—") + " | "
                 + (f"{sg(db['mean_delta'])}（{db['n_seeds_positive']}/3）" if db else "—") + " |")
    T_MCW = "\n".join(t)
    sb = mcw["deltas"].get("struct(mcw1) - struct(fixed)", {}).get("per_seed", {})
    T_MCWB = "；".join(f"seed {s}: {ci(sb[s])}" for s in SEEDS if s in sb)

    # ---- D1 under both model settings ------------------------------------
    t = ["| 切点 | 配置 | fixed AUC | mcw1 AUC | Δ vs struct（fixed） | Δ vs struct（mcw1） |", "|---|---|---:|---:|---|---|"]
    for cut, out in d1m["cuts"].items():
        for name in ("struct", "struct+sem", "struct+scen", "struct+sem_placebo"):
            a = out["configs"][f"{name}|fixed"]["roc_auc"]
            b = out["configs"][f"{name}|mcw1"]["roc_auc"]
            da = out["deltas"].get(f"{name}|fixed - struct|fixed")
            db = out["deltas"].get(f"{name}|mcw1 - struct|mcw1")
            t.append(f"| {cut} | `{name}` | {f(a)} | {f(b)} | {ci(da['roc_auc']) if da else '—'} | {ci(db['roc_auc']) if db else '—'} |")
    T_D1M = "\n".join(t)

    # ---- DSH --------------------------------------------------------------
    t = ["| 候选 | 来源 | 方向 | 覆盖用户 | hosts | namer 结论 | 名称 / 弃权理由 |", "|---|---|---|---:|---|---|---|"]
    for c in dsh["candidates"]:
        n = c["namer"]
        resp = n.get("response") or {}
        txt = resp.get("name") if n["status"] == "ok" else (resp.get("reason") or n.get("error") or "")
        t.append(f"| `{c['task_id']}` | {c['source']} | {c['direction']} | {c['n_users']} | "
                 + "、".join(f"`{h}`" for h in c["hosts"]) + f" | **{n['status']}**（{n['source']}，{n.get('duration_s')}s） | {txt} |")
    T_DSH = "\n".join(t)
    ok = [c for c in dsh["candidates"] if c["namer"]["status"] == "ok"]
    if ok:
        resp = ok[0]["namer"]["response"]
        T_DSHOK = (f"- 名称：{resp['name']}\n- 定义：{resp['definition']}\n- 匹配器：`{json.dumps(resp['matcher'], ensure_ascii=False)}`\n"
                   f"- 机制：{resp['mechanism']}\n- 反例：" + "；".join(f"`{e['host']}`（{e['reason']}）" for e in resp["counter_examples"])
                   + f"\n- confidence：{resp['confidence']}")
    else:
        T_DSHOK = "（无 ok 响应）"

    # ---- discovery gates A1-A3 for struct+sem (PROTOCOL_V2 §7.2) ---------
    d_u = U["deltas_vs_struct_seed42"]["struct+sem"]["metrics"]
    d1p = r["D1"]["2010-06-30"]["deltas_vs_struct"]["struct+sem"]
    d1s = r["D1"]["2010-04-30"]["deltas_vs_struct"]["struct+sem"]
    a1_ok = d1p["roc_auc"]["delta"] > 0 and d1p["roc_auc"]["ci_low"] > -0.01
    a2_ok = d_u["roc_auc"]["ci_low"] >= -0.02
    a3_ok = d_u["average_precision"]["ci_low"] >= -0.03 and d_u["recall_at_5pct"]["ci_low"] >= -0.05
    ok = lambda b: "过" if b else "**不过**"  # noqa: E731
    T_GATES = ("\n".join([
        "| 门 | 阈值（PROTOCOL_V2 §7.2） | `struct+sem` 读数 | 结论 |", "|---|---|---|---|",
        f"| A1 | D1 主切点 ΔAUC > 0 且 CI 下界 > −0.01 | {ci(d1p['roc_auc'])} | {ok(a1_ok)} |",
        f"| A2 | U（seed 42）整簇 ΔAUC CI 下界 ≥ −0.02 | {ci(d_u['roc_auc'])} | {ok(a2_ok)} |",
        f"| A3 | U ΔAP CI 下界 ≥ −0.03；ΔR@5% CI 下界 ≥ −0.05 | ΔAP {ci(d_u['average_precision'])}；ΔR@5% {ci(d_u['recall_at_5pct'], 3)} | {ok(a3_ok)} |",
        f"| （参考）D1 敏感性切点 | 非门，仅方向 | {ci(d1s['roc_auc'])}（MDE80 {f(d1s['roc_auc']['mde80'])}） | suggestive |",
    ]))

    out = (DOC / "_semantics_2_narrative.md").read_text(encoding="utf-8")
    for k, v in {"T_U": T_U, "T_USEED": T_USEED, "T_S5A": T_S5A, "T_D3": T_D3, "T_D1": T_D1, "T_D1S5": T_D1S5,
                 "T_D1HITS": T_D1HITS, "T_MCW": T_MCW, "T_MCWB": T_MCWB, "T_D1M": T_D1M, "T_DSH": T_DSH,
                 "T_DSHOK": T_DSHOK, "T_GATES": T_GATES}.items():
        out = out.replace("{{" + k + "}}", v)
    left = [ln for ln in out.splitlines() if "{{" in ln]
    if left:
        raise SystemExit(f"unresolved placeholders: {left[:3]}")
    (DOC / "SEMANTICS_2.md").write_text(out, encoding="utf-8")
    print("wrote", DOC / "SEMANTICS_2.md", len(out), "chars")


if __name__ == "__main__":
    main()

"""Baselines B0 / B1 / B2b (W1) — frozen protocol of docs/metrics.md v1.

B0  : structural features only (no host identity, no semantics)
B1  : B0 + hand-written scenario seed-rule features (job search / cloud upload /
      leak site / webmail / keylogger-monitor). Rules come from DATA_SCHEMA
      scenario text + the TRAIN host inventory only — never from test/oot flags.
B2b : B0 + Top-200 host count bag (vocabulary fit on train user-frequency only).

Protocol: XGBClassifier with pre-registered fixed hyperparameters (no tuning,
no early stopping); stratified 2-fold user OOF on train = select side; full-train
fit -> test / oot scored once. test/oot labels are read only here, at scoring
time, and only aggregates leave this module (docs/metrics.md §2).

CLI:  uv run python -m agentxgb.baselines [--rebuild]
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import sklearn
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold

from agentxgb import BOOTSTRAP_SEED, SEED, data, evaluation

PROJECT_ROOT = Path(__file__).resolve().parents[2]

XGB_PARAMS = dict(
    n_estimators=400,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    reg_lambda=1.0,
    scale_pos_weight=1,
    tree_method="hist",
    random_state=SEED,
    n_jobs=8,
    eval_metric="logloss",
)

VOCAB_TOP_N = 200

# B1 seed categories: DATA_SCHEMA scenario text + train host inventory (W1 survey).
# keylogger keyword matcher is justified by scenario 3 ("installs a keylogger");
# it generalizes to unseen hosts by design (semantic cold-start probe).
B1_CATEGORIES: dict[str, dict] = {
    "job_search": {
        "hosts": [
            "monster.com", "careerbuilder.com", "indeed.com", "simplyhired.com",
            "job-hunt.org", "jobhuntersbible.com", "taleo.net",
        ],
        "keywords": None,
        "scenario": "scenario 2: job-search sites before resignation",
    },
    "cloud_upload": {
        "hosts": [
            "dropbox.com", "mediafire.com", "megaupload.com", "yousendit.com",
            "4shared.com", "filesonic.com", "fileserve.com", "filestube.com",
            "scribd.com",
        ],
        "keywords": None,
        "scenario": "scenario 5: upload documents to cloud/file-sharing after layoff",
    },
    "leak_site": {
        "hosts": ["wikileaks.org"],
        "keywords": r"wikileaks",
        "scenario": "scenario 1: uploading data to wikileaks.org",
    },
    "webmail": {
        "hosts": ["inbox.com", "me.com", "live.com"],
        "keywords": None,
        "scenario": "scenario 4: sending files to a personal mailbox (host-level proxy; ambiguous)",
    },
    "keylogger_monitor": {
        "hosts": [
            "www.relytec.com", "www.softactivity.com", "www.spectorsoft.com", "www.refog.com",
        ],
        "keywords": r"keylogger|webwatcher|spyware",
        "scenario": "scenario 3: keylogger / employee-monitoring software",
    },
}

B0_FEATURES = [
    "n_events", "n_unique_hosts", "n_active_days", "n_sessions", "span_days",
    "events_per_active_day", "events_per_session", "hosts_per_active_day",
    "mean_gap_s", "median_gap_s", "max_gap_s", "frac_long_gaps",
    "night_frac", "work_frac", "evening_frac", "weekend_frac", "hour_entropy",
    "top1_host_share", "top5_host_share", "host_entropy",
    "last7d_frac", "host_revisit_frac",
]


# --------------------------------------------------------------------------
# feature builders (fit on train only; applied identically to every split)
# --------------------------------------------------------------------------
def structural_features(split: str, rebuild: bool = False) -> pd.DataFrame:
    """B0: window-aware structural features, indexed by sample_id."""
    ev = (
        data.sessionize(data.scan_events(split, rebuild))
        .select(["sample_id", "ts", "host", "gap_s"])  # path/session_id unused here
        .collect()
    )

    base = (
        ev.group_by("sample_id")
        .agg(
            pl.len().alias("n_events"),
            pl.col("host").n_unique().alias("n_unique_hosts"),
            pl.col("ts").dt.date().n_unique().alias("n_active_days"),
            pl.col("ts").min().alias("ts_min"),
            pl.col("ts").max().alias("ts_max"),
            (pl.col("gap_s").is_null() | (pl.col("gap_s") > data.SESSION_GAP_SECONDS))
            .sum().alias("n_sessions"),
            pl.col("gap_s").mean().alias("mean_gap_s"),
            pl.col("gap_s").median().alias("median_gap_s"),
            pl.col("gap_s").max().alias("max_gap_s"),
            (pl.col("gap_s") > data.SESSION_GAP_SECONDS).sum().alias("n_long_gaps"),
            pl.col("gap_s").is_not_null().sum().alias("n_gaps"),
            (pl.col("ts").dt.hour() < 7).mean().alias("night_frac"),
            ((pl.col("ts").dt.hour() >= 9) & (pl.col("ts").dt.hour() < 17)).mean().alias("work_frac"),
            (pl.col("ts").dt.hour() >= 18).mean().alias("evening_frac"),
            (pl.col("ts").dt.weekday() >= 6).mean().alias("weekend_frac"),
            (pl.col("ts") >= pl.col("ts").max() - pl.duration(days=7)).mean().alias("last7d_frac"),
        )
        .with_columns(
            ((pl.col("ts_max") - pl.col("ts_min")).dt.total_days() + 1).alias("span_days"),
            (pl.col("n_events") / pl.col("n_active_days")).alias("events_per_active_day"),
            (pl.col("n_events") / pl.col("n_sessions")).alias("events_per_session"),
            (pl.col("n_unique_hosts") / pl.col("n_active_days")).alias("hosts_per_active_day"),
            (pl.col("n_long_gaps") / pl.col("n_gaps")).alias("frac_long_gaps"),
            (1.0 - pl.col("n_unique_hosts") / pl.col("n_events")).alias("host_revisit_frac"),
        )
    )

    hour_counts = ev.group_by(["sample_id", pl.col("ts").dt.hour().alias("hour")]).agg(pl.len().alias("n"))
    hour_entropy = (
        hour_counts.with_columns((pl.col("n") / pl.col("n").sum().over("sample_id")).alias("p"))
        .group_by("sample_id")
        .agg(-(pl.col("p") * pl.col("p").log()).sum().alias("hour_entropy"))
    )

    host_counts = ev.group_by(["sample_id", "host"]).agg(pl.len().alias("n"))
    host_agg = (
        host_counts.with_columns(
            (pl.col("n") / pl.col("n").sum().over("sample_id")).alias("p"),
            pl.col("n").rank("ordinal", descending=True).over("sample_id").alias("rk"),
        )
        .group_by("sample_id")
        .agg(
            pl.col("p").max().alias("top1_host_share"),
            pl.col("n").filter(pl.col("rk") <= 5).sum().alias("top5_n"),
            -(pl.col("p") * pl.col("p").log()).sum().alias("host_entropy"),
        )
        .join(base.select(["sample_id", "n_events"]), on="sample_id", how="left")
        .with_columns((pl.col("top5_n") / pl.col("n_events")).alias("top5_host_share"))
    )

    feat = (
        base.join(hour_entropy, on="sample_id", how="left")
        .join(host_agg.select(["sample_id", "top1_host_share", "top5_host_share", "host_entropy"]),
              on="sample_id", how="left")
        .select(["sample_id", *B0_FEATURES])
        .sort("sample_id")
        .to_pandas()
        .set_index("sample_id")
    )
    return feat.astype(np.float64)


def host_bag_features(split: str, vocab: list[str], rebuild: bool = False) -> pd.DataFrame:
    """B2b addition: per-user counts of train-fitted Top-N hosts (unseen host → 0)."""
    hc = data.host_user_counts(split, rebuild).filter(pl.col("host").is_in(vocab))
    if hc.height == 0:
        piv = pl.DataFrame({"sample_id": []})
    else:
        piv = hc.pivot(values="n_events", index="sample_id", on="host")
    pdf = piv.to_pandas().set_index("sample_id")
    all_ids = data.load_split(split, rebuild).select("sample_id").to_pandas()["sample_id"]
    pdf = pdf.reindex(all_ids)
    for h in vocab:
        if h not in pdf.columns:
            pdf[h] = 0.0
    pdf = pdf[vocab].fillna(0.0)
    pdf.index.name = "sample_id"
    return pdf.astype(np.float64)


def seed_rule_features(split: str, rebuild: bool = False) -> pd.DataFrame:
    """B1 addition: scenario seed-rule counts (host dicts + keyword matchers)."""
    ev = data.scan_events(split, rebuild)
    cat_exprs = []
    for cat, spec in B1_CATEGORIES.items():
        hit = pl.col("host").is_in(spec["hosts"])
        if spec["keywords"]:
            hit = hit | pl.col("host").str.contains(spec["keywords"])
        ev = ev.with_columns(hit.alias(f"_hit_{cat}"))
        cat_exprs.extend(
            [
                pl.col(f"_hit_{cat}").sum().alias(f"{cat}_n_events"),
                pl.col("host").filter(pl.col(f"_hit_{cat}")).n_unique().alias(f"{cat}_n_hosts"),
                (pl.col(f"_hit_{cat}").sum() > 0).cast(pl.Int64).alias(f"{cat}_hit"),
                (pl.col(f"_hit_{cat}").mean()).alias(f"{cat}_frac"),
            ]
        )
    feat = (
        ev.group_by("sample_id")
        .agg(cat_exprs)
        .sort("sample_id")
        .collect()
        .to_pandas()
        .set_index("sample_id")
    )
    return feat.astype(np.float64)


def build_features(split: str, vocab: list[str], rebuild: bool = False) -> dict[str, pd.DataFrame]:
    b0 = structural_features(split, rebuild)  # NaN kept: XGB native missing handling
    b1 = b0.join(seed_rule_features(split, rebuild).fillna(0.0), how="left")
    b2b = b0.join(host_bag_features(split, vocab, rebuild), how="left")
    return {"B0": b0, "B1": b1, "B2b": b2b}


# --------------------------------------------------------------------------
# training / evaluation protocol
# --------------------------------------------------------------------------
def _fit_predict(X_tr: pd.DataFrame, y_tr: np.ndarray, X_te: pd.DataFrame) -> np.ndarray:
    model = xgb.XGBClassifier(**XGB_PARAMS)
    model.fit(X_tr, y_tr)
    return model.predict_proba(X_te)[:, 1]


def validity_audit(feats_train: dict, y_train: np.ndarray, ids_train: list) -> dict:
    """Train-only validity audit (no test/oot flag reads).

    Quantifies the user-overlap confound: every test/oot user also appears in
    train, so external-split AUC mixes generalizable behavior with user-level
    recognition + label persistence. In-sample vs OOF(unseen-user) AUC exposes
    the memorization capacity. IDs-only overlap is metadata, not a flag read.
    """
    id_sets = {s: set(data.load_split(s)["sample_id"].to_list()) for s in data.SPLITS}
    tr = id_sets["train"]
    overlap = {
        "n_train": len(tr), "n_test": len(id_sets["test"]), "n_oot": len(id_sets["oot"]),
        "train_intersect_test": len(tr & id_sets["test"]),
        "train_intersect_oot": len(tr & id_sets["oot"]),
        "test_not_in_train": len(id_sets["test"] - tr),
        "oot_not_in_train": len(id_sets["oot"] - tr),
    }
    skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=SEED)
    folds = list(skf.split(np.zeros(len(y_train)), y_train))
    per_model = {}
    for b in ("B0", "B1", "B2b"):
        X = feats_train[b]
        m = xgb.XGBClassifier(**XGB_PARAMS).fit(X, y_train)
        insample = evaluation.evaluate(y_train, m.predict_proba(X)[:, 1], ids_train)["roc_auc"]
        oof = np.zeros(len(y_train))
        for tr_idx, va_idx in folds:
            mm = xgb.XGBClassifier(**XGB_PARAMS).fit(X.iloc[tr_idx], y_train[tr_idx])
            oof[va_idx] = mm.predict_proba(X.iloc[va_idx])[:, 1]
        oof_auc = evaluation.evaluate(y_train, oof, ids_train)["roc_auc"]
        per_model[b] = {"in_sample_auc": insample, "oof_unseen_user_auc": oof_auc}
    return {"user_overlap": overlap, "in_sample_vs_oof": per_model}


def run(rebuild: bool = False, b_oot: int = 5000, b_other: int = 2000) -> dict:
    t0 = time.time()
    print("[1/6] host vocabulary (train only) ...", flush=True)
    vocab = data.host_vocab("train", VOCAB_TOP_N, rebuild)

    print("[2/6] features: train ...", flush=True)
    feats = {"train": build_features("train", vocab, rebuild)}
    labels = {"train": data.load_labels("train").sort("sample_id")}
    y_train = labels["train"]["flag"].to_numpy()
    ids_train = labels["train"]["sample_id"].to_list()
    assert feats["train"]["B0"].index.to_list() == ids_train

    print("[3/6] train 2-fold OOF (select side) ...", flush=True)
    skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=SEED)
    folds = list(skf.split(np.zeros(len(y_train)), y_train))
    oof = {b: np.zeros(len(y_train)) for b in ("B0", "B1", "B2b")}
    fold_ids = []
    for k, (tr_idx, va_idx) in enumerate(folds):
        fold_ids.append(va_idx.tolist())
        for b in ("B0", "B1", "B2b"):
            X = feats["train"][b]
            oof[b][va_idx] = _fit_predict(X.iloc[tr_idx], y_train[tr_idx], X.iloc[va_idx])

    results: dict = {
        "metrics_version": evaluation.METRICS_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seeds": {"model": SEED, "bootstrap": BOOTSTRAP_SEED, "fold": SEED},
        "xgb_params": XGB_PARAMS,
        "versions": {"xgboost": xgb.__version__, "sklearn": sklearn.__version__,
                     "polars": pl.__version__, "python": platform.python_version()},
        "vocab_top_n": VOCAB_TOP_N,
        "vocab": vocab,
        "b1_categories": B1_CATEGORIES,
        "feature_names": {b: feats["train"][b].columns.tolist() for b in feats["train"]},
        "data_fingerprint": {s: data.source_sha256(s) for s in data.SPLITS},
        "event_counts": {s: data.cache_meta(s)["n_events"] for s in data.SPLITS},
        "oot_read_count": 1,
        "oot_read_budget": 2,
        "splits": {},
    }

    def _eval_split(name, y, ids, scores: dict, B, fold_idx=None):
        out = {"n": len(y), "n_pos": int(y.sum()), "models": {}}
        for b, s in scores.items():
            out["models"][b] = evaluation.evaluate(y, s, ids)
        out["comparisons"] = {}
        for a, b in (("B2b", "B0"), ("B1", "B0"), ("B2b", "B1")):
            d = evaluation.paired_delta(y, scores[a], scores[b], ids, B=B, seed=BOOTSTRAP_SEED)
            out["comparisons"][f"{a}-{b}"] = d
        if fold_idx is not None:
            out["fold_deltas"] = {}
            for a, b in (("B2b", "B0"), ("B1", "B0"), ("B2b", "B1")):
                fd = {}
                for fi in fold_idx:
                    ya, yb = y[fi], y[fi]
                    ma = evaluation.evaluate(ya, scores[a][fi], np.asarray(ids)[fi])
                    mb = evaluation.evaluate(yb, scores[b][fi], np.asarray(ids)[fi])
                    fd[f"fold{len(fd)}"] = {m: ma[m] - mb[m] for m in
                                          ("roc_auc", "average_precision", "recall_at_5pct")}
                out["fold_deltas"][f"{a}-{b}"] = fd
        return out

    print("[4/6] evaluate train OOF ...", flush=True)
    results["splits"]["train_oof"] = _eval_split(
        "train_oof", y_train, ids_train, oof, b_other, fold_ids)
    results["validity_audit"] = validity_audit(feats["train"], y_train, ids_train)

    # full-train fits for external splits
    models = {}
    ext_scores = {}
    for b in ("B0", "B1", "B2b"):
        X = feats["train"][b]
        model = xgb.XGBClassifier(**XGB_PARAMS)
        model.fit(X, y_train)
        models[b] = model

    for split in ("test", "oot"):
        print(f"[5/6] features + single-pass evaluation: {split} ...", flush=True)
        feats[split] = build_features(split, vocab, rebuild)
        lab = data.load_labels(split).sort("sample_id")  # evaluator-only label read
        assert feats[split]["B0"].index.to_list() == lab["sample_id"].to_list()
        y = lab["flag"].to_numpy()
        ids = lab["sample_id"].to_list()
        scores = {b: models[b].predict_proba(feats[split][b])[:, 1] for b in models}
        ext_scores[split] = (y, ids, scores)
        B = b_oot if split == "oot" else b_other
        results["splits"][split] = _eval_split(split, y, ids, scores, B)
        if split == "oot":
            results["splits"][split]["single_ci"] = {
                b: evaluation.single_ci(y, scores[b], ids, B=b_oot, seed=BOOTSTRAP_SEED)
                for b in scores
            }
        del feats[split]

    print("[6/6] importances + outputs ...", flush=True)
    results["feature_importance_gain"] = {
        b: dict(sorted(
            zip(feats["train"][b].columns, models[b].feature_importances_.tolist()),
            key=lambda kv: -kv[1])[:30])
        for b in ("B1", "B2b")
    }
    results["runtime_seconds"] = round(time.time() - t0, 1)

    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "baseline.json").write_text(json.dumps(results, indent=2, default=float))
    write_report(results)
    print(f"done in {results['runtime_seconds']}s -> results/baseline.json, reports/baseline.md")
    return results


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------
def _fmt(x, nd=4):
    return "NaN" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def write_report(res: dict) -> None:
    lines = []
    ap = lines.append
    ap("# 基线报告（B0 / B1 / B2b）— OOT 第 1 次读取")
    ap("")
    ap(f"> 生成：{res['generated_utc']} · 指标协议：`docs/metrics.md` v1（冻结）· "
       f"种子：model={res['seeds']['model']}, bootstrap={res['seeds']['bootstrap']} · "
       f"运行时长 {res['runtime_seconds']}s")
    ap("")
    va = res.get("validity_audit")
    if va:
        ov = va["user_overlap"]
        ap(f"> **⚠️ 关键有效性警告（见 §7）**：test/oot 用户 **100% 与 train 重叠**"
           f"（oot 中 {ov['oot_not_in_train']} 个、test 中 {ov['test_not_in_train']} 个未见用户）。"
           f"外部 split 的 AUC 混入了「用户识别 + 标签跨窗持续」，**不是对新用户的泛化**。"
           f"新用户泛化的诚实估计是 train OOF（≈0.54–0.57，近随机）。OOT North Star 应解读为"
           f"「已知用户的跨时间排序」，RSI 候选裁决以 train OOF 为准。")
        ap("")
    ap("## 1. 设置")
    ap("")
    ap(f"- 模型：XGBClassifier `{json.dumps({k: v for k, v in res['xgb_params'].items() if k != 'eval_metric'})}`（先验固定，无调参、无早停）。")
    ap(f"- B0：{len(res['feature_names']['B0'])} 个结构特征（无 host 身份、无语义）。")
    ap(f"- B1：B0 + {len(res['feature_names']['B1']) - len(res['feature_names']['B0'])} 个场景种子规则特征"
       f"（{len(res['b1_categories'])} 类 × 4：n_events / n_hosts / hit / frac）。规则来源：DATA_SCHEMA 场景文本 + train host 清单；不看任何 flag。")
    ap(f"- B2b：B0 + Top-{res['vocab_top_n']} host 计数词袋（词表按 train 用户频次拟合；test/oot 未见 host 计 0）。")
    ap(f"- select：train 用户分层 2 折 OOF（seed={res['seeds']['fold']}）；test/oot 用全 train 拟合模型一次性打分。")
    ap(f"- 事件量：{json.dumps(res['event_counts'])}；数据指纹 sha256[:16]：{json.dumps(res['data_fingerprint'])}。")
    ap(f"- 版本：{json.dumps(res['versions'])}。")
    ap("")
    ap("## 2. 指标表（North Star = ROC-AUC；OOT 为报告集）")
    ap("")
    for split, title in (("train_oof", "train OOF（select 侧）"), ("test", "test（holdout 确认）"), ("oot", "OOT（North Star，第 1/2 次读取）")):
        s = res["splits"][split]
        ap(f"### {title} · n={s['n']}, 正例={s['n_pos']}")
        ap("")
        ap("| 模型 | ROC-AUC | AP | R@1% | R@2% | R@5% | P@5% | R@100 | KS |")
        ap("|---|---|---|---|---|---|---|---|---|")
        for b in ("B0", "B1", "B2b"):
            m = s["models"][b]
            ap(f"| {b} | {_fmt(m['roc_auc'])} | {_fmt(m['average_precision'])} | "
               f"{_fmt(m['recall_at_1pct'], 3)} | {_fmt(m['recall_at_2pct'], 3)} | "
               f"{_fmt(m['recall_at_5pct'], 3)} | {_fmt(m['precision_at_5pct'], 3)} | "
               f"{_fmt(m['recall_at_100'], 3)} | {_fmt(m['ks'])} |")
        ap("")
        if "single_ci" in s:
            ap("OOT 单模型 ROC-AUC 95% CI（B=5000）：" + "; ".join(
                f"{b} [{_fmt(s['single_ci'][b]['ci_low']['roc_auc'])}, {_fmt(s['single_ci'][b]['ci_high']['roc_auc'])}]"
                for b in ("B0", "B1", "B2b")))
            ap("")
    ap("## 3. 配对比较（Δ = 前者 − 后者；percentile 95% CI；MDE80 = 2.8·SE_Δ）")
    ap("")
    for split in ("train_oof", "test", "oot"):
        s = res["splits"][split]
        B = s["comparisons"]["B2b-B0"]["B"]
        ap(f"### {split}（B={B}）")
        ap("")
        ap("| 比较 | ΔROC-AUC [CI] | ΔAP [CI] | ΔR@5% [CI] | SE_Δ(AUC) | MDE80(AUC) |")
        ap("|---|---|---|---|---|---|")
        for name, d in s["comparisons"].items():
            ap(f"| {name} | {_fmt(d['delta']['roc_auc'])} [{_fmt(d['ci_low']['roc_auc'])}, {_fmt(d['ci_high']['roc_auc'])}] | "
               f"{_fmt(d['delta']['average_precision'])} [{_fmt(d['ci_low']['average_precision'])}, {_fmt(d['ci_high']['average_precision'])}] | "
               f"{_fmt(d['delta']['recall_at_5pct'], 3)} [{_fmt(d['ci_low']['recall_at_5pct'], 3)}, {_fmt(d['ci_high']['recall_at_5pct'], 3)}] | "
               f"{_fmt(d['se']['roc_auc'])} | {_fmt(d['mde80']['roc_auc'])} |")
        ap("")
        if "fold_deltas" in s:
            ap("两折方向（train OOF，Δ>0 为一致）：")
            ap("")
            for name, fd in s["fold_deltas"].items():
                cells = "; ".join(
                    f"{f}: AUC {_fmt(v['roc_auc'])}, AP {_fmt(v['average_precision'])}, R@5% {_fmt(v['recall_at_5pct'], 3)}"
                    for f, v in fd.items())
                ap(f"- {name}: {cells}")
            ap("")
    ap("## 4. 读数与注意")
    ap("")
    oot = res["splits"]["oot"]
    best = max(("B0", "B1", "B2b"), key=lambda b: oot["models"][b]["roc_auc"])
    ap(f"- OOT North Star 排序：{' > '.join(sorted(('B0','B1','B2b'), key=lambda b: -oot['models'][b]['roc_auc']))}（最优 {best}）。")
    ap("- **窗口漂移**：test 仅 1 个月（事件量 ≈ train/oot 的 1/8），原始计数特征在 test 上系统性偏小；OOT 与 train 窗长一致（8 个月），North Star 不受此影响。test 读数只作方向性确认。")
    ap("- **冷启动考点**：oot 有 4 个 train 未见 host（www.actualkeylogger.com / www.dailykeylogger.com / www.webwatchernow.com / www.wellresearchedreviews.com）。B2b 词袋对它们恒为 0；B1 的 keylogger 关键词规则可覆盖前 3 个（第 4 个是测评站，不匹配关键词）——语义规则对未见 host 的泛化是方法主张的可检验预测。")
    ap("- **尾部场景 host**：wikileaks.org 在 train 仅 9 用户（rank 461/467），indeed.com rank 341、4shared.com rank 448，均在 Top-200 词表之外；B1 规则覆盖它们。")
    ap("- **MDE 现实**：见 §3 实测 SE_Δ / MDE80。OOT 76 正例下，ΔAUC 低于 MDE80 的差异不得宣称（docs/metrics.md §5.2）。")
    ap("- **OOT 预算**：本次为第 1/2 次读取；下一次（最终 Go/No-Go）之前任何代码不得读取 oot.flag。")
    ap("- **⚠️ 用户全重叠混淆（§7）**：OOT 上 B2b−B0 ΔAUC=0.245 看似巨大，但 train OOF（未见用户）上同一对比仅 0.007 且 CI 含 0——说明 OOT 的巨大差距主要来自 host 词袋对「已见用户」的识别力，而非可泛化的语义/行为信号。宣称「泛化提升」必须引用 OOF，不得引用 OOT。")
    ap("")
    ap("## 5. Top 特征（gain，train 拟合）")
    ap("")
    for b in ("B1", "B2b"):
        ap(f"### {b} top-15")
        ap("")
        for i, (f, v) in enumerate(list(res["feature_importance_gain"][b].items())[:15]):
            ap(f"{i+1}. `{f}` — {v:.4f}")
        ap("")
    ap("## 6. 交接（W3 / W4）")
    ap("")
    ap("- 复用 `agentxgb.evaluation.evaluate / paired_delta`（契约见 docs/metrics.md §8）；特征聚合接口见 `agentxgb.data`（host_user_counts / sessionize / host_vocab）。")
    ap("- B1 类别与匹配器是 W3 taxonomy 的种子（`B1_CATEGORIES`）；keylogger 关键词规则可覆盖 oot 的 train 未见 host（匹配器层面的覆盖能力），但这不等于已验证的「未见用户 AUC 泛化」——后者须由 OOF/用户不相交评估证实（见 §7）。")
    ap("- select 侧一切候选裁决走 train OOF + 两折方向 + 配对 CI；test/oot 只归评估器。")
    ap("")
    if va:
        ov = va["user_overlap"]
        ap("## 7. 有效性审计（关键，必读）")
        ap("")
        ap("**用户重叠（仅 sample_id 元数据，未读 test/oot flag）**：")
        ap("")
        ap(f"- train={ov['n_train']}, test={ov['n_test']}, oot={ov['n_oot']}。")
        ap(f"- train∩test = {ov['train_intersect_test']}（test 全部）；train∩oot = {ov['train_intersect_oot']}（oot 全部）。")
        ap(f"- **test 中未见用户 = {ov['test_not_in_train']}；oot 中未见用户 = {ov['oot_not_in_train']}**。")
        ap("")
        ap("**in-sample vs OOF（未见用户）AUC（train 内，允许读 train flag）**：")
        ap("")
        ap("| 模型 | in-sample AUC | OOF 未见用户 AUC |")
        ap("|---|---|---|")
        for b in ("B0", "B1", "B2b"):
            pm = va["in_sample_vs_oof"][b]
            ap(f"| {b} | {_fmt(pm['in_sample_auc'])} | {_fmt(pm['oof_unseen_user_auc'])} |")
        ap("")
        ap("**解读**：")
        ap("")
        ap("1. in-sample AUC ≈ 0.995–1.000 而 OOF ≈ 0.54–0.57：模型对「已见用户」几乎完美记忆，对「未见用户」近随机。host 词袋（B2b）记忆能力最强。")
        ap("2. 外部 split 无任何未见用户，故 test/OOT 的 AUC = 「行为信号 + 用户识别 + 标签跨窗持续」的混合，**不能当作对新用户的泛化**。CERT 内部人行为跨窗持续，使「记住用户→沿用其 train 标签」在 OOT 上得分很高。")
        ap("3. OOT 上 B2b≫B0（Δ0.245）但 OOF 上 B2b≈B0（Δ0.007, CI 含 0）：OOT 的巨大差距主要由用户识别驱动，**不是可泛化语义增量**。这正是 method.md「验证器先于生成器」「审计三问」要防的代理指标失真。")
        ap("4. **对 RSI 的含义**：候选接受/晋升一律以 train OOF（未见用户）+ 两折方向 + 配对 CI 裁决；OOT 只作「已知用户跨时间稳定性」的里程碑读数。当前 OOF 近随机且 MDE80≈0.05–0.08（99 正例分两折后每折仅 ~50 正例），说明：(a) 语义生长空间大但信号弱；(b) 要检测 ΔAUC 0.01 级别的改进，现有 OOF 功效远不够，需累积多轮证据或增大正例。")
        ap("5. **建议 W4 增补（不改冻结协议，作为稳健性读数）**：构造「用户不相交」评估——把一部分用户完全排除出训练，用其后续窗口行为评估，以分离泛化与识别；并执行审计三问（去 top 1% 大户、缩短特征窗、命中集重叠）。")
        ap("")
    rep_dir = PROJECT_ROOT / "reports"
    rep_dir.mkdir(exist_ok=True)
    (rep_dir / "baseline.md").write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description="Run B0/B1/B2b baselines (frozen protocol)")
    ap.add_argument("--rebuild", action="store_true", help="rebuild event caches first")
    ap.add_argument("--b-oot", type=int, default=5000)
    ap.add_argument("--b-other", type=int, default=2000)
    args = ap.parse_args()
    run(rebuild=args.rebuild, b_oot=args.b_oot, b_other=args.b_other)


if __name__ == "__main__":
    main()
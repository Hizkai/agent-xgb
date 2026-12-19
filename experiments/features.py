"""Event-parameterised feature builders for W4 robustness audits (train-only).

Motivation: W1's ``agentxgb.baselines`` builds features straight from a split
cache (``data.scan_events(split)``).  The audit-three-questions require the
*same* feature definitions applied to a **filtered event stream** (shortened
feature window / last-month drift).  W1 modules are frozen, so this module
replicates the exact definitions from ``agentxgb.baselines`` over an arbitrary
``pl.LazyFrame`` and is checked for bit-level parity against
``baselines.build_features("train", vocab)`` by
``experiments.exp_robustness --check-parity``.

Never uses any label; host vocab is passed in (fit on train events only).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

from agentxgb import baselines as B
from agentxgb import data


def structural_features_from_events(
    events: pl.LazyFrame, all_ids: list[str] | None = None
) -> pd.DataFrame:
    """B0 structural features (identical formulas to baselines.structural_features)."""
    ev = (
        data.sessionize(events)
        .select(["sample_id", "ts", "host", "gap_s"])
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

    hour_counts = ev.group_by(
        ["sample_id", pl.col("ts").dt.hour().alias("hour")]
    ).agg(pl.len().alias("n"))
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
        .join(
            host_agg.select(["sample_id", "top1_host_share", "top5_host_share", "host_entropy"]),
            on="sample_id",
            how="left",
        )
        .select(["sample_id", *B.B0_FEATURES])
        .sort("sample_id")
        .to_pandas()
        .set_index("sample_id")
    )
    if all_ids is not None:
        feat = feat.reindex(all_ids)
        # users with zero events in the filtered window: counts are 0, ratios NaN
        for c in ("n_events", "n_unique_hosts", "n_active_days", "n_sessions",
                  "n_long_gaps", "n_gaps"):
            if c in feat.columns:
                feat[c] = feat[c].fillna(0.0)
        feat = feat[B.B0_FEATURES]
    return feat.astype(np.float64)


def seed_rule_features_from_events(
    events: pl.LazyFrame, all_ids: list[str] | None = None
) -> pd.DataFrame:
    """B1 seed-rule features (identical formulas to baselines.seed_rule_features)."""
    ev = events
    cat_exprs = []
    for cat, spec in B.B1_CATEGORIES.items():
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
    if all_ids is not None:
        feat = feat.reindex(all_ids).fillna(0.0)
    return feat.astype(np.float64)


def host_bag_features_from_events(
    events: pl.LazyFrame, vocab: list[str], all_ids: list[str]
) -> pd.DataFrame:
    """B2b Top-N host count bag (identical formulas to baselines.host_bag_features)."""
    hc = (
        events.group_by(["sample_id", "host"])
        .agg(pl.len().alias("n_events"))
        .collect()
        .filter(pl.col("host").is_in(vocab))
    )
    if hc.height == 0:
        piv = pl.DataFrame({"sample_id": []})
    else:
        piv = hc.pivot(values="n_events", index="sample_id", on="host")
    pdf = piv.to_pandas().set_index("sample_id")
    pdf = pdf.reindex(all_ids)
    for h in vocab:
        if h not in pdf.columns:
            pdf[h] = 0.0
    pdf = pdf[vocab].fillna(0.0)
    pdf.index.name = "sample_id"
    return pdf.astype(np.float64)


def build_features_from_events(
    events: pl.LazyFrame, vocab: list[str], all_ids: list[str]
) -> dict[str, pd.DataFrame]:
    """B0 / B1 / B2b feature frames from an arbitrary (possibly filtered) event stream."""
    b0 = structural_features_from_events(events, all_ids)
    b1 = b0.join(seed_rule_features_from_events(events, all_ids).fillna(0.0), how="left")
    b2b = b0.join(host_bag_features_from_events(events, vocab, all_ids), how="left")
    return {"B0": b0, "B1": b1, "B2b": b2b}

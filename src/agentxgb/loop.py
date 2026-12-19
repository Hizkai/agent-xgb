"""Growth loop v0 (W3) — method.md §5.5–§5.6 on the select side (train OOF only).

One round::

    seed / current taxonomy
      → B3 features (B0 + tag features of the active leaves)        features.py
      → frozen XGB + stratified 2-fold OOF (docs/metrics.md §6.4)    → p_i, g_i, h_i
      → residual ledger, pool, enrichment, beam search               miner.py
      → DSH namer role: name + definition + matcher + counter-examples   (W2 client, cached)
      → compile matcher → user hits → residual gain + placebo + same-cardinality controls
                                                                     scoring.py
      → verdict: shadow / rejected (cheap pre-screen, never a promotion)
      → best shadow candidate: paired retrain vs main (nested by default; oof is
        the biased option), gates G1–G5 (suggestive only)
      → case library (append-only JSONL) + taxonomy version + run JSON / report

Discipline
----------
* Only the **train** split is read (events + train flag).  ``test`` / ``oot``
  labels are never touched; the loop refuses any other split.
* Every step that looks at ``y`` stays inside the train OOF protocol.
* One edit op per round enters the taxonomy (the best shadow candidate);
  everything else is recorded in the case library.
* Nothing is auto-promoted: ``shadow → active`` needs accumulated evidence
  and a human sign-off (G6).  A single round's ΔAUC is reported with its
  MDE80 and is, per docs/metrics.md §5.2, usually not detectable here.

CLI::

    uv run python -m agentxgb.loop --rounds 1 --max-candidates 5
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold

from agentxgb import BOOTSTRAP_SEED, SEED, baselines, data, dsh_agents, evaluation
from agentxgb import features as F
from agentxgb import miner as M
from agentxgb import scoring as S
from agentxgb import taxonomy as tx

PROJECT_ROOT = Path(__file__).resolve().parents[2]

#: Seed playbook (method §5.5 item 8 / §6.2).  Rejected cases are appended to the
#: case library; turning them into new rule IDs is the RSI phase-2 job.
SEED_PLAYBOOK: list[dict] = [
    {"id": "R-1", "text": "命中集与现有标签高度重叠（Jaccard > 0.7）的提案直接拒绝，除非附差异化机制。"},
    {"id": "R-2", "text": "敏感类目（医疗健康、宗教、博彩、成人、婚恋、金融账户）不入特征。"},
    {"id": "R-3", "text": "跨品类站点必须 host_dict + path_regex 且 matcher_combine=all。"},
    {"id": "R-4", "text": "命名失败（abstain）即丢弃，不做规则回退命名。"},
    {"id": "R-5", "text": "单轮 ΔAUC 低于实测 MDE80 时只记 shadow，不得进入裁决。"},
]

REJECT_REASONS: dict[str, str] = {
    "R-NAMER-ABSTAIN": "namer abstained (no coherent semantic for the host set)",
    "R-NAMER-ERROR": "namer call failed (DSH error / timeout / schema)",
    "R-NAMER-FALLBACK": "rule-named fallback: needs a human name before it can enter shadow",
    "R-SENSITIVE": "touches a sensitive category (method §5.9 blocklist)",
    "R-MATCHER": "matcher cannot be compiled",
    "R-MATCHER-EMPTY": "compiled matcher hits no train user",
    "R-SUPPORT": "support below the minimum (users or ΣH)",
    "R-DUP": "hit set overlaps an existing tag (Jaccard > 0.7)",
    "R-PLACEBO": "gain not above the placebo noise floor (α/(K·T) corrected)",
    "R-CTL": "does not beat the same-cardinality non-semantic controls (ΔG CI includes 0)",
    "R-NOT-SELECTED": "passed the pre-screen but a higher-gain candidate was selected this round",
}

GATE_THRESHOLDS = {  # docs/metrics.md §6.2 — frozen, not tunable here
    "G3_target_delta": 0.01,
    "G4_recall5_ci_low": -0.05,
    "G5_ap_ci_low": -0.03,
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _log(msg: str) -> None:
    print(f"[loop] {msg}", flush=True)


# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------
@dataclass
class LoopConfig:
    split: str = "train"
    rounds: int = 1
    #: K candidates per round (method §5.5: PoC K = 5–10)
    max_candidates: int = 6
    beam_width: int = 30
    max_hosts: int = 6
    max_pool: int = 150
    #: smallest host set the miner may propose (2 = no single-host tags)
    min_set_size: int = 2
    #: upper coverage bound of a candidate (a majority segment is not a tag)
    max_hit_rate: float | None = 0.5
    #: sign-conflict sub-groups of existing tags proposed per round (Split trigger)
    max_heterogeneity: int = 3
    #: minimum support in users (0.5% of 2000)
    min_users: int = 10
    min_child_weight: float = 1.0
    beta: float = 1.0
    lam: float = S.DEFAULT_LAM
    #: maintenance cost of one tag; not measured in v0 → 0 (γ = placebo floor)
    gamma_cost: float = 0.0
    pool_frac: float = 0.05
    fdr: float = 0.01
    n_placebo: int = S.DEFAULT_N_PERM
    n_control_reps: int = S.DEFAULT_N_PERM
    n_boot: int = S.DEFAULT_N_BOOT
    alpha: float = 0.05
    max_jaccard: float = 0.6
    per_size: int = 1
    templates: tuple[str, ...] = F.DEFAULT_TEMPLATES
    windows: tuple[str, ...] = F.DEFAULT_WINDOWS
    use_llm: bool = True
    namer_timeout_s: float = 180.0
    #: "rule": keep the candidate under a rule-generated placeholder name (never
    #: auto-shadowed); "skip": drop it like an abstention.
    namer_fallback: str = "rule"
    split_evaluation: bool = True
    retest: bool = True
    retest_B: int = 2000
    #: "nested" (default): mine and fit on one half of train, score the
    #: untouched half (user-disjoint, unbiased, low power).  "oof": paired OOF
    #: retrain on all train users (docs/metrics.md §6.2) — the candidate was
    #: mined on the same users' OOF residuals, so the number is optimistically
    #: biased by selection (about 3x in the audit) and is only a ranking / gate
    #: reference, never a generalisation estimate.
    retest_mode: str = "nested"
    #: machinery check only: run the paired retest on the best scored candidate
    #: even when nothing entered shadow.  The result is flagged ``forced`` and
    #: never changes the taxonomy or a verdict.
    force_retest: bool = False
    seed: int = SEED
    out_dir: Path | None = None
    case_library: Path | None = None
    taxonomy_path: Path | None = None
    namer_cache: Path | None = None
    oof_cache: bool = True

    def __post_init__(self) -> None:
        if self.split != "train":
            raise ValueError("the growth loop only runs on the train split (select side); "
                             "test/oot labels are evaluator-only (docs/metrics.md §2)")
        if self.namer_fallback not in ("rule", "skip"):
            raise ValueError("namer_fallback must be 'rule' or 'skip'")
        if self.retest_mode not in ("oof", "nested"):
            raise ValueError("retest_mode must be 'oof' or 'nested'")
        if self.rounds < 1 or self.max_candidates < 1:
            raise ValueError("rounds and max_candidates must be >= 1")
        self.templates = tuple(self.templates)
        self.windows = tuple(self.windows)


# --------------------------------------------------------------------------
# frozen training protocol (docs/metrics.md §6.4) + caches
# --------------------------------------------------------------------------
def make_folds(y: np.ndarray, n_splits: int = 2, seed: int = SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stratified user folds of the select protocol."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def oof_predict(X: pd.DataFrame, y: np.ndarray, folds: Sequence[tuple[np.ndarray, np.ndarray]] | None = None) -> np.ndarray:
    """Out-of-fold probabilities with the frozen XGB hyperparameters."""
    folds = list(folds) if folds is not None else make_folds(y)
    oof = np.zeros(len(y), dtype=float)
    for tr_idx, va_idx in folds:
        model = xgb.XGBClassifier(**baselines.XGB_PARAMS)
        model.fit(X.iloc[tr_idx], y[tr_idx])
        oof[va_idx] = model.predict_proba(X.iloc[va_idx])[:, 1]
    return oof


def frame_digest(X: pd.DataFrame, y: np.ndarray) -> str:
    """Content hash of a feature frame + labels + model params (cache key)."""
    return tx.sha256_hex({
        "columns": list(X.columns),
        "x": int(pd.util.hash_pandas_object(X, index=False).sum()),
        "y": int(pd.util.hash_pandas_object(pd.Series(np.asarray(y)), index=False).sum()),
        "params": {k: v for k, v in baselines.XGB_PARAMS.items()},
        "n": len(X),
    }, n=24)


class OofCache:
    """Disk cache of OOF predictions keyed by the frame digest."""

    def __init__(self, cache_dir: Path | None = None, enabled: bool = True) -> None:
        self.dir = Path(cache_dir) if cache_dir is not None else data.CACHE_DIR / "agentxgb"
        self.enabled = enabled

    def get_or_fit(self, X: pd.DataFrame, y: np.ndarray,
                   folds: Sequence[tuple[np.ndarray, np.ndarray]] | None = None) -> tuple[np.ndarray, bool]:
        if not self.enabled:
            return oof_predict(X, y, folds), False
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.dir / f"oof_{frame_digest(X, y)}.npy"
        if path.exists():
            try:
                return np.load(path), True
            except (OSError, ValueError):
                pass
        oof = oof_predict(X, y, folds)
        try:
            np.save(path, oof)
        except OSError:
            pass
        return oof, False


def structural_features(split: str = "train") -> pd.DataFrame:
    """W1's B0 structural features, cached on the event-cache fingerprint."""
    cache_dir = data.CACHE_DIR / "agentxgb"
    out = cache_dir / f"b0_{split}.parquet"
    meta = cache_dir / f"b0_{split}.json"
    ev = data.CACHE_DIR / f"events_{split}.parquet"
    fp = {"size": ev.stat().st_size, "mtime_ns": ev.stat().st_mtime_ns} if ev.exists() else None
    if out.exists() and meta.exists() and fp is not None:
        try:
            if json.loads(meta.read_text()).get("events_cache") == fp:
                return pd.read_parquet(out)
        except (OSError, json.JSONDecodeError):
            pass
    df = baselines.structural_features(split)
    if fp is not None:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            df.to_parquet(out)
            meta.write_text(json.dumps({"events_cache": fp}))
        except OSError:
            pass
    return df


# --------------------------------------------------------------------------
# DSH namer role (W2 client) with a persistent cache
# --------------------------------------------------------------------------
@dataclass
class NamerResult:
    status: str  # "ok" | "abstain" | "error"
    response: dict | None
    source: str  # "dsh" | "cache" | "fallback_rule"
    task_id: str
    error: str | None = None
    duration_s: float | None = None

    def to_dict(self) -> dict:
        return {"status": self.status, "source": self.source, "task_id": self.task_id,
                "error": self.error, "duration_s": self.duration_s, "response": self.response}


class NamerClient:
    """Calls ``dsh_agents.run_agent("namer", payload)`` once per payload and
    caches validated responses, so a re-run does not burn tokens again.

    ``runner`` defaults to ``agentxgb.dsh_agents.run_agent`` resolved at call
    time, which is what tests monkeypatch.
    """

    def __init__(self, cache_path: Path | None = None, timeout_s: float = 180.0, enabled: bool = True,
                 fallback: str = "rule", runner: Callable[..., dict] | None = None) -> None:
        self.cache_path = Path(cache_path) if cache_path is not None else data.CACHE_DIR / "agentxgb" / "namer_cache.json"
        self.timeout_s = timeout_s
        self.enabled = enabled
        self.fallback = fallback
        self.runner = runner
        self._cache: dict[str, dict] = {}
        self.n_calls = 0
        self.n_cache_hits = 0
        self.n_errors = 0
        if self.cache_path.exists():
            try:
                loaded = json.loads(self.cache_path.read_text())
                if isinstance(loaded, dict):
                    self._cache = loaded
            except (OSError, json.JSONDecodeError):
                self._cache = {}

    @staticmethod
    def key(payload: dict) -> str:
        return tx.sha256_hex({"role": "namer", "payload": payload}, n=32)

    def _save(self) -> None:
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self._cache, ensure_ascii=False, indent=1, default=tx._json_default))
        except OSError:
            pass

    def name(self, payload: dict) -> NamerResult:
        task_id = str(payload.get("task_id", ""))
        if not self.enabled:
            return NamerResult("error", None, "disabled", task_id, error="namer disabled (--no-llm)")
        key = self.key(payload)
        hit = self._cache.get(key)
        if hit is not None:
            self.n_cache_hits += 1
            return NamerResult(hit["response"].get("status", "ok"), hit["response"], "cache", task_id,
                               duration_s=hit.get("duration_s"))
        runner = self.runner or dsh_agents.run_agent
        started = time.monotonic()
        self.n_calls += 1
        try:
            response = runner("namer", payload, timeout_s=self.timeout_s)
        except Exception as exc:  # DshError and anything the transport raises
            self.n_errors += 1
            return NamerResult("error", None, "dsh", task_id, error=f"{type(exc).__name__}: {exc}",
                               duration_s=round(time.monotonic() - started, 3))
        duration = round(time.monotonic() - started, 3)
        if not isinstance(response, dict) or response.get("schema_version") != "agentxgb.namer.v1":
            self.n_errors += 1
            return NamerResult("error", None, "dsh", task_id, error="response is not an agentxgb.namer.v1 object",
                               duration_s=duration)
        status = response.get("status")
        if status not in ("ok", "abstain"):
            self.n_errors += 1
            return NamerResult("error", None, "dsh", task_id, error=f"unexpected status {status!r}",
                               duration_s=duration)
        self._cache[key] = {"payload": payload, "response": response, "created_utc": _utc_now(),
                            "duration_s": duration}
        self._save()
        return NamerResult(status, response, "dsh", task_id, duration_s=duration)


def fallback_naming(hosts: Sequence[str], error: str | None) -> dict:
    """Rule-generated placeholder naming used when the DSH call itself failed.

    It is NOT a semantic name: the candidate is capped at ``proposed`` and
    flagged ``requires_human_naming`` (method §5.5: naming failure = drop).
    """
    top = hosts[0] if hosts else "unknown"
    return {
        "schema_version": "agentxgb.namer.v1",
        "status": "ok",
        "name": f"未命名子群（{top} 等 {len(hosts)} 个 host）",
        "definition": "LLM 命名失败后的规则回退：host 集合尚未获得语义命名与反例，需人工命名后方可进入 shadow。",
        "axis": "topic",
        "matcher": {"matchers": [{"type": "host_dict", "expr": list(hosts), "matcher_v": 1}],
                    "matcher_combine": "any"},
        "positive_examples": list(hosts),
        "counter_examples": [{"host": "example.invalid", "reason": "占位反例：回退命名未经语义审查"}],
        "boundary_examples": [],
        "mechanism": "未验证",
        "confidence": 0.0,
        "reason": f"namer_error_fallback: {error}",
    }


def candidate_node(cand: M.MinedCandidate, response: dict, round_no: int, prompt_hash: str,
                   parent: str | None = None, index: int = 0, taken: set[str] | None = None) -> tx.TagNode:
    """Turn a namer response into a ``proposed`` :class:`TagNode`."""
    taken = set(taken or set())
    top_host = cand.hosts[0] if cand.hosts else "tag"
    slug = tx.slugify(response.get("name", ""), "") or tx.slugify(top_host, "tag")
    base_id = f"mined.r{round_no}.{slug}"
    tag_id = base_id
    k = 2
    while tag_id in taken:
        tag_id = f"{base_id}_{k}"
        k += 1
    axis = response.get("axis") if response.get("axis") in tx.AXES else "topic"
    matcher_block = response.get("matcher") or {}
    matchers = []
    for m in matcher_block.get("matchers", []):
        if m.get("type") not in tx.LLM_MATCHER_TYPES:
            raise tx.MatcherError(f"matcher type {m.get('type')!r} is not allowed for an LLM proposal")
        matchers.append(tx.Matcher(type=m["type"], expr=m["expr"], matcher_v=int(m.get("matcher_v", 1))))
    combine = matcher_block.get("matcher_combine", "any")
    if combine not in tx.COMBINES:
        raise tx.MatcherError(f"matcher_combine {combine!r} is not any/all")
    counter = [c.get("host") for c in response.get("counter_examples", []) if isinstance(c, dict)]
    return tx.TagNode(
        id=tag_id, name=str(response.get("name") or tag_id), parent=parent, axis=axis,
        partition="exclusive" if parent else "soft",
        definition=str(response.get("definition") or ""),
        matchers=matchers, matcher_combine=combine,
        anchors={"pos": list(response.get("positive_examples") or []),
                 "neg": [c for c in counter if c], "boundary": list(response.get("boundary_examples") or [])},
        axioms={"monotone": 1 if cand.sign < 0 else -1, "allow_interact": [], "deny_interact": []},
        state="proposed",
        lineage={"op": "derive", "from_nodes": [parent] if parent else [], "round": round_no,
                 "prompt_hash": prompt_hash, "mechanism": response.get("mechanism"),
                 "namer_confidence": response.get("confidence"), "direction": cand.direction},
    )


def _is_host_only(node: tx.TagNode) -> bool:
    return bool(node.matchers) and all(m.type in ("host_dict", "host_regex") for m in node.matchers)


# --------------------------------------------------------------------------
# round context + candidate evaluation
# --------------------------------------------------------------------------
@dataclass
class RoundContext:
    cfg: LoopConfig
    round: int
    tax: tx.Taxonomy
    base: pl.DataFrame
    units: pl.DataFrame
    inc: M.Incidence
    ids: list[str]
    y: np.ndarray
    folds: list[tuple[np.ndarray, np.ndarray]]
    X_main: pd.DataFrame
    oof_main: np.ndarray
    g: np.ndarray
    h: np.ndarray
    active_hits: pd.DataFrame
    namer: NamerClient
    oof_cache: OofCache
    existing_labels: list[dict]
    seen_hosts: set[str] = field(default_factory=set)
    parent_cols: dict[str, list[str]] = field(default_factory=dict)
    #: nested mode only: the untouched half (features, labels, ids)
    X_eval: pd.DataFrame | None = None
    y_eval: np.ndarray | None = None
    ids_eval: list[str] | None = None

    @property
    def n_tests(self) -> int:
        """K × T attempts for the placebo correction (method §5.4)."""
        return self.cfg.max_candidates * self.round


def _reason(code: str, detail: str | None = None) -> dict:
    return {"code": code, "text": REJECT_REASONS.get(code, code), "detail": detail}


def _compact(d: dict, drop: Sequence[str] = ("null", "ctl_hosts", "rand_hosts", "ctl_groups", "children", "parent")) -> dict:
    return {k: v for k, v in d.items() if k not in drop}


def _overlap_audit(ctx: RoundContext, hits: np.ndarray) -> dict:
    """Audit question 1: how much does the hit set overlap existing tags?"""
    best: dict[str, Any] = {"tag": None, "jaccard": 0.0, "containment": 0.0}
    n_hits = int(hits.sum())
    for tag_id in ctx.active_hits.columns:
        other = ctx.active_hits[tag_id].to_numpy()
        inter = int((hits & other).sum())
        if inter == 0:
            continue
        union = int((hits | other).sum())
        jacc = inter / union if union else 0.0
        cont = inter / n_hits if n_hits else 0.0
        if cont > best["containment"] or (cont == best["containment"] and jacc > best["jaccard"]):
            best = {"tag": tag_id, "jaccard": jacc, "containment": cont}
    return best


def _heavy_user_audit(ctx: RoundContext, hits: np.ndarray, hit_units: pl.DataFrame,
                      lam: float, gamma: float) -> dict:
    """Audit question 2: does the gain survive removing the top-1% heavy users?"""
    if hit_units.height == 0:
        return {"gain_ex_top1pct": float("nan"), "drop_ratio": float("nan")}
    counts = (ctx.base.join(hit_units, on=["host", "path"], how="semi")
              .group_by("sample_id").len().to_pandas().set_index("sample_id")["len"]
              .reindex(ctx.ids).fillna(0.0))
    k = max(1, int(np.ceil(0.01 * len(ctx.ids))))
    heavy = set(counts.sort_values(ascending=False).head(k).index.tolist())
    keep = np.array([u not in heavy for u in ctx.ids])
    full = S.residual_gain_for_hits(hits, ctx.g, ctx.h, lam, gamma)["gain"]
    ex = S.residual_gain_for_hits(hits & keep, ctx.g, ctx.h, lam, gamma)["gain"]
    return {"gain_ex_top1pct": ex, "drop_ratio": (full - ex) / full if full else float("nan"),
            "n_heavy": k}


def evaluate_candidate(ctx: RoundContext, cand: M.MinedCandidate, naming: NamerResult,
                       index: int, taken: set[str], prompt_hash: str | None = None) -> dict:
    """Cheap pre-screen of one mined candidate (never a promotion)."""
    cfg = ctx.cfg
    case: dict[str, Any] = {
        "case_id": f"R{ctx.round:03d}-C{index:02d}",
        "round": ctx.round,
        "taxonomy_version": ctx.tax.version,
        "created_utc": _utc_now(),
        "mined": cand.to_dict(),
        "naming": naming.to_dict(),
        "proposal": None,
        "audit": {},
        "evidence": {},
        "verdict": "rejected",
        "reasons": [],
        "retest": None,
    }
    reasons: list[dict] = []
    if naming.status == "abstain":
        reasons.append(_reason("R-NAMER-ABSTAIN", (naming.response or {}).get("reason")))
        case["reasons"] = reasons
        return case
    if naming.status != "ok" or naming.response is None:
        if cfg.namer_fallback != "rule":
            reasons.append(_reason("R-NAMER-ERROR", naming.error))
            case["reasons"] = reasons
            return case
        response = fallback_naming(cand.hosts, naming.error)
        naming = NamerResult("ok", response, "fallback_rule", naming.task_id, error=naming.error)
        case["naming"] = naming.to_dict()
    response = naming.response

    # --- proposal ---------------------------------------------------------
    overlap0: dict[str, Any] = {"tag": None, "jaccard": 0.0, "containment": 0.0}
    prompt_hash = prompt_hash or tx.sha256_hex({"hosts": list(cand.hosts)}, n=16)
    try:
        node = candidate_node(cand, response, ctx.round, prompt_hash, parent=None, index=index, taken=taken)
    except tx.TaxonomyError as exc:
        reasons.append(_reason("R-MATCHER", str(exc)))
        case["reasons"] = reasons
        return case
    taken.add(node.id)

    kw = tx.sensitive_screen(node.id, node.name, node.definition, response.get("mechanism"))
    if kw:
        reasons.append(_reason("R-SENSITIVE", f"keyword {kw!r}"))
    temp = tx.Taxonomy(nodes={node.id: node})
    ct = temp.compile(node.id)
    if not ct.compilable:
        reasons.append(_reason("R-MATCHER", ct.reason))
    if reasons:
        case["proposal"] = {"op": "derive", "node": node.to_dict()}
        case["reasons"] = reasons
        return case

    # --- hits -------------------------------------------------------------
    uh = temp.match_units(ctx.units.select("host", "path"), [node.id])
    hit_units = ctx.units.filter(uh[tx.hit_column(node.id)]).select("host", "path")
    hits = temp.hit_users(ctx.base, tags=[node.id], sample_ids=ctx.ids, units=ctx.units)[node.id].to_numpy()
    n_users = int(hits.sum())
    n_events = int(ctx.units.filter(uh[tx.hit_column(node.id)])["n_events"].sum())
    matcher_hosts = set(ctx.units.filter(uh[tx.hit_column(node.id)])["host"].to_list())
    mined_hosts = set(cand.hosts)
    mined_hits = ctx.inc.hits_for(cand.hosts)
    audit = {
        "n_users": n_users, "n_events": n_events,
        "matcher_host_jaccard": len(matcher_hosts & mined_hosts) / len(matcher_hosts | mined_hosts)
        if (matcher_hosts | mined_hosts) else 0.0,
        "mined_vs_compiled_user_jaccard": M._jaccard(mined_hits, hits),
        "n_matcher_hosts": len(matcher_hosts), "n_mined_hosts": len(mined_hosts),
    }
    if n_users == 0:
        reasons.append(_reason("R-MATCHER-EMPTY"))
        case["proposal"] = {"op": "derive", "node": node.to_dict()}
        case["audit"] = audit
        case["reasons"] = reasons
        return case

    stump = S.residual_gain_for_hits(hits, ctx.g, ctx.h, cfg.lam, cfg.gamma_cost)
    support_ok = n_users >= cfg.min_users and stump["H"] >= cfg.min_child_weight
    audit["support_ok"] = bool(support_ok)
    audit["overlap"] = overlap0 = _overlap_audit(ctx, hits)
    audit["heavy_users"] = _heavy_user_audit(ctx, hits, hit_units, cfg.lam, cfg.gamma_cost)
    case["audit"] = audit
    if not support_ok:
        reasons.append(_reason("R-SUPPORT", f"n_users={n_users}, H={stump['H']:.3f}"))
    if overlap0["jaccard"] > 0.7:
        reasons.append(_reason("R-DUP", f"{overlap0['tag']} jaccard={overlap0['jaccard']:.3f}"))

    # --- derive evidence ---------------------------------------------------
    placebo = S.placebo_gain(hits, ctx.g, ctx.h, cfg.lam, cfg.gamma_cost, n_perm=cfg.n_placebo,
                             seed=BOOTSTRAP_SEED, alpha=cfg.alpha, n_tests=ctx.n_tests)
    controls = S.same_cardinality_controls(hits, ctx.g, ctx.h, ctx.inc.matrix, ctx.inc.hosts,
                                           lam=cfg.lam, gamma=cfg.gamma_cost, n_reps=cfg.n_control_reps,
                                           n_boot=cfg.n_boot, seed=BOOTSTRAP_SEED, alpha=cfg.alpha)
    threshold = max(placebo["null_q_corr"], cfg.gamma_cost)
    derive_ev = {
        "G_tag": stump, "placebo": _compact(placebo), "controls": _compact(controls),
        "threshold": threshold, "gain_net": stump["gain"] - threshold,
        "pass_placebo": bool(stump["gain"] > placebo["null_q_corr"]),
        "pass_controls": bool(controls["ci_low_gate"] > 0),
    }
    case["evidence"]["derive"] = derive_ev
    op = "derive"
    ev = derive_ev

    # --- split evidence (only when the candidate sits inside an active tag) --
    parent_id = cand.parent or (overlap0["tag"] if overlap0["containment"] >= 0.8 else None)
    rest_node = None
    if parent_id is not None and cfg.split_evaluation:
        parent = ctx.tax.get(parent_id)
        if _is_host_only(parent) and _is_host_only(node):
            rest_hosts = sorted(set(parent.host_dict) - set(node.host_dict))
            rest_node = tx.TagNode(
                id=f"{parent_id}.other", name=f"{parent.name}·其他", parent=parent_id, axis=parent.axis,
                partition="exclusive", definition=f"{parent.name} 中未被候选子节点覆盖的其余 host（默认方向）。",
                matchers=[tx.Matcher("host_dict", rest_hosts, 1)], matcher_combine="any",
                state="proposed",
                lineage={"op": "split", "from_nodes": [parent_id], "round": ctx.round, "prompt_hash": None})
            cols = ctx.parent_cols.get(parent_id, [])
            X_wo = ctx.X_main.drop(columns=cols) if cols else ctx.X_main
            oof_wo, _ = ctx.oof_cache.get_or_fit(X_wo, ctx.y, ctx.folds)
            g2, h2 = S.residuals(ctx.y, oof_wo)
            parent_hits = ctx.active_hits[parent_id].to_numpy()
            children = [hits, parent_hits & ~hits]
            sg = S.split_gain(parent_hits, children, g2, h2, cfg.lam, cfg.gamma_cost)
            sp = S.placebo_split_gain(parent_hits, children, g2, h2, cfg.lam, cfg.gamma_cost,
                                      n_perm=cfg.n_placebo, seed=BOOTSTRAP_SEED, alpha=cfg.alpha,
                                      n_tests=ctx.n_tests)
            sc = S.same_cardinality_controls(None, g2, h2, ctx.inc.matrix, ctx.inc.hosts,
                                             pool_hosts=parent.host_dict, children_hits=children,
                                             lam=cfg.lam, gamma=cfg.gamma_cost, n_reps=cfg.n_control_reps,
                                             n_boot=cfg.n_boot, seed=BOOTSTRAP_SEED, alpha=cfg.alpha)
            thr = max(sp["null_q_corr"], cfg.gamma_cost * (sg["m"] - 1))
            split_ev = {
                "parent": parent_id, "removed_columns": cols,
                "oof_auc_without_parent": evaluation.evaluate(ctx.y, oof_wo, ctx.ids)["roc_auc"],
                "G_split": {k: v for k, v in sg.items() if k not in ("children", "parent")},
                "children": [{k: s[k] for k in ("G", "H", "n", "w", "score")} for s in sg["children"]],
                "placebo": _compact(sp), "controls": _compact(sc),
                "threshold": thr, "gain_net": sg["gain"] - thr,
                "pass_placebo": bool(sg["gain"] > sp["null_q_corr"]),
                "pass_controls": bool(sc["ci_low_gate"] > 0),
            }
            case["evidence"]["split"] = split_ev
            op = "split"
            ev = split_ev
            node.parent = parent_id
            node.partition = "exclusive"
    case["proposal"] = {"op": op, "node": node.to_dict(), "parent": parent_id,
                        "rest_node": rest_node.to_dict() if rest_node is not None else None}

    # --- verdict ----------------------------------------------------------
    if not ev["pass_placebo"]:
        reasons.append(_reason("R-PLACEBO", f"gain={ev_gain(ev):.4f} <= floor={ev['placebo']['null_q_corr']:.4f}"))
    if not ev["pass_controls"]:
        c = ev["controls"]
        reasons.append(_reason("R-CTL", f"ΔG={c['delta']:.4f} CI=[{c['ci_low']:.4f}, {c['ci_high']:.4f}] "
                                      f"normal=[{c['normal_ci_low']:.4f}, {c['normal_ci_high']:.4f}]"))
    if reasons:
        case["verdict"] = "rejected"
    elif naming.source == "fallback_rule":
        case["verdict"] = "proposed"
        reasons.append(_reason("R-NAMER-FALLBACK", naming.error))
    else:
        case["verdict"] = "shadow"
    case["reasons"] = reasons
    return case


def ev_gain(ev: dict) -> float:
    """Raw gain of the op-specific evidence (tag stump or split)."""
    if "G_split" in ev:
        return float(ev["G_split"]["gain"])
    return float(ev["G_tag"]["gain"])


def _case_gain(case: dict) -> float:
    """Gain of a case's evidence (``nan`` when it was never scored)."""
    prop = case.get("proposal")
    ev = case.get("evidence", {}).get(prop["op"]) if prop else None
    return ev_gain(ev) if ev else float("nan")


def check_gates(delta: dict, fold_deltas: dict) -> dict:
    """Gates G1–G5 of docs/metrics.md §6.2 (thresholds frozen there)."""
    auc = delta["delta"]["roc_auc"]
    gates = {
        "G1": {"pass": bool(delta["ci_low"]["roc_auc"] > 0), "value": delta["ci_low"]["roc_auc"],
               "rule": "ΔROC-AUC 95% CI lower bound > 0"},
        "G2": {"pass": bool(all(fd["roc_auc"] > 0 for fd in fold_deltas.values())),
               "value": {k: fd["roc_auc"] for k, fd in fold_deltas.items()},
               "rule": "both folds ΔROC-AUC > 0"},
        "G3": {"pass": bool(auc >= delta["mde80"]["roc_auc"] and auc >= GATE_THRESHOLDS["G3_target_delta"]),
               "value": auc, "mde80": delta["mde80"]["roc_auc"],
               "rule": "Δ ≥ measured MDE80 and Δ ≥ 0.01"},
        "G4": {"pass": bool(delta["ci_low"]["recall_at_5pct"] >= GATE_THRESHOLDS["G4_recall5_ci_low"]),
               "value": delta["ci_low"]["recall_at_5pct"], "rule": "ΔRecall@5% CI lower bound ≥ −0.05"},
        "G5": {"pass": bool(delta["ci_low"]["average_precision"] >= GATE_THRESHOLDS["G5_ap_ci_low"]),
               "value": delta["ci_low"]["average_precision"], "rule": "ΔAP CI lower bound ≥ −0.03"},
        "G6": {"pass": False, "value": "pending", "rule": "human sign-off (HITL); the loop never self-approves"},
    }
    gates["all_pass_G1_G5"] = all(gates[k]["pass"] for k in ("G1", "G2", "G3", "G4", "G5"))
    return gates


def _fit_predict(X_tr: pd.DataFrame, y_tr: np.ndarray, X_te: pd.DataFrame) -> np.ndarray:
    model = xgb.XGBClassifier(**baselines.XGB_PARAMS)
    model.fit(X_tr, y_tr)
    return model.predict_proba(X_te)[:, 1]


def retest_candidate(ctx: RoundContext, case: dict) -> dict:
    """Paired retrain of the counterfactual model (main + candidate) vs main.

    ``retest_mode="nested"`` (default): the round was mined on one half of
    train; both models are fitted on that half and scored on the untouched
    half (user-disjoint, so no selection bias).  The direction check uses two
    stratified sub-folds of the evaluation half.

    ``retest_mode="oof"``: OOF predictions of both models on all train users,
    paired bootstrap, gates G1–G5 of docs/metrics.md §6.2.  The candidate was
    mined on the OOF residuals of *these same users*, so the ΔAUC is
    optimistically biased by selection (see docs/growth.md §7.1) and is only a
    ranking / gate reference.
    """
    cfg = ctx.cfg
    node = tx.TagNode.from_dict(case["proposal"]["node"])
    op = case["proposal"]["op"]
    temp = tx.Taxonomy(nodes={node.id: node})
    tags = [node.id]
    if op == "split" and case["proposal"].get("rest_node"):
        rest = tx.TagNode.from_dict(case["proposal"]["rest_node"])
        rest.parent = None  # the throw-away taxonomy only needs the matchers
        temp.add(rest)
        tags.append(rest.id)
    feats = F.build_tag_features(ctx.base, temp, cfg.templates, cfg.windows, tags=tags,
                                 sample_ids=ctx.ids, units=ctx.units)
    drop = ctx.parent_cols.get(case["proposal"]["parent"], []) if op == "split" else []
    X_cf = (ctx.X_main.drop(columns=drop) if drop else ctx.X_main).join(feats)

    def _fold_deltas(yv, p_cf, p_main, ids_v, split_folds) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for k, (_tr, va) in enumerate(split_folds):
            a = evaluation.evaluate(yv[va], p_cf[va], np.asarray(ids_v)[va])
            b = evaluation.evaluate(yv[va], p_main[va], np.asarray(ids_v)[va])
            out[f"fold{k}"] = {m: a[m] - b[m] for m in ("roc_auc", "average_precision", "recall_at_5pct")}
        return out

    if ctx.X_eval is None:
        oof_cf, _ = ctx.oof_cache.get_or_fit(X_cf, ctx.y, ctx.folds)
        delta = evaluation.paired_delta(ctx.y, oof_cf, ctx.oof_main, ctx.ids, B=cfg.retest_B, seed=BOOTSTRAP_SEED)
        fold_deltas = _fold_deltas(ctx.y, oof_cf, ctx.oof_main, ctx.ids, ctx.folds)
        m_main = evaluation.evaluate(ctx.y, ctx.oof_main, ctx.ids)
        m_cf = evaluation.evaluate(ctx.y, oof_cf, ctx.ids)
        mode = "oof"
        note = ("single-round paired ΔAUC on train OOF, mined and evaluated on the same users: "
                "selection-biased, below-MDE numbers are suggestive only (docs/metrics.md §5.2)")
    else:
        feats_e = F.build_tag_features(ctx.base, temp, cfg.templates, cfg.windows, tags=tags,
                                       sample_ids=ctx.ids_eval, units=ctx.units)
        X_cf_e = (ctx.X_eval.drop(columns=drop) if drop else ctx.X_eval).join(feats_e)
        p_main = _fit_predict(ctx.X_main, ctx.y, ctx.X_eval)
        p_cf = _fit_predict(X_cf, ctx.y, X_cf_e)
        delta = evaluation.paired_delta(ctx.y_eval, p_cf, p_main, ctx.ids_eval, B=cfg.retest_B, seed=BOOTSTRAP_SEED)
        fold_deltas = _fold_deltas(ctx.y_eval, p_cf, p_main, ctx.ids_eval, make_folds(ctx.y_eval))
        m_main = evaluation.evaluate(ctx.y_eval, p_main, ctx.ids_eval)
        m_cf = evaluation.evaluate(ctx.y_eval, p_cf, ctx.ids_eval)
        mode = "nested"
        note = ("nested: mined and fitted on one half of train, scored on the untouched half "
                "(user-disjoint, unbiased, low power at ~50 positives); below-MDE numbers are "
                "suggestive only (docs/metrics.md §5.2)")
    gates = check_gates(delta, fold_deltas)
    return {
        "mode": mode, "op": op, "counterfactual_columns": int(X_cf.shape[1]), "main_columns": int(ctx.X_main.shape[1]),
        "metrics_main": m_main, "metrics_counterfactual": m_cf,
        "paired_delta": {k: delta[k] for k in ("delta", "ci_low", "ci_high", "se", "mde80", "p_two_sided", "B",
                                               "n", "n_pos", "n_skipped", "seed", "metrics_version")},
        "fold_deltas": fold_deltas,
        "gates": gates,
        "decision": "promote_pending_human" if gates["all_pass_G1_G5"] else "stay_shadow",
        "note": note,
    }


# --------------------------------------------------------------------------
# loop
# --------------------------------------------------------------------------
def _append_cases(path: Path, cases: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for c in cases:
            fh.write(json.dumps(c, ensure_ascii=False, default=tx._json_default) + "\n")


def run_round(ctx: RoundContext) -> tuple[list[dict], tx.Taxonomy, dict]:
    cfg = ctx.cfg
    _log(f"round {ctx.round}: mining candidates (K={cfg.max_candidates})")
    mined = M.mine_candidates(
        ctx.inc, ctx.g, ctx.h, lam=cfg.lam, gamma=cfg.gamma_cost, beta=cfg.beta,
        beam_width=cfg.beam_width, max_hosts=cfg.max_hosts, max_pool=cfg.max_pool,
        min_users=cfg.min_users, min_child_weight=cfg.min_child_weight, top_n=cfg.max_candidates,
        max_jaccard=cfg.max_jaccard, per_size=cfg.per_size, min_set_size=cfg.min_set_size,
        max_hit_rate=cfg.max_hit_rate, pool_frac=cfg.pool_frac, fdr=cfg.fdr,
        exclude_hosts=sorted(ctx.seen_hosts), max_heterogeneity=0)
    cands = list(mined["candidates"])
    if cfg.max_heterogeneity > 0 and cfg.max_candidates > 1:
        # Split trigger: sign-conflict sub-groups of existing tags get the last slots
        tag_hosts = {t: ctx.tax.get(t).host_dict for t in ctx.active_hits.columns
                     if len(ctx.tax.get(t).host_dict) >= 2 * cfg.min_set_size}
        het = M.heterogeneity_candidates(ctx.inc, ctx.g, ctx.h, tag_hosts, lam=cfg.lam, gamma=cfg.gamma_cost,
                                         beta=cfg.beta, min_users=cfg.min_users, min_set_size=cfg.min_set_size)
        n_het = min(cfg.max_heterogeneity, len(het), cfg.max_candidates - 1)
        if n_het:
            for cand in het[:n_het]:
                cand.evidence = M.host_evidence(ctx.inc, ctx.g, ctx.h, cand.hosts, mined["enrichment"])
            cands = cands[:cfg.max_candidates - n_het] + het[:n_het]
    cands = cands[:cfg.max_candidates]
    if not cands:
        _log("no candidate survived the miner")
        return [], ctx.tax, {"n_candidates": 0}
    pool = mined["pool_mask"]
    round_info: dict[str, Any] = {
        "n_candidates": len(cands),
        "residual_pool": {"n_users": int(pool.sum()), "n_pos": int(ctx.y[pool].sum())},
        "n_enriched_hosts": int(mined["enrichment"]["significant"].sum()),
        "top_ledger": mined["ledger"].head(10).to_dict(orient="records"),
        "top_enrichment": mined["enrichment"].head(10).to_dict(orient="records"),
    }

    cases: list[dict] = []
    taken: set[str] = set(ctx.tax.nodes)
    for i, cand in enumerate(cands):
        payload = M.namer_payload(cand, task_id=f"round-{ctx.round:03d}-subgroup-{i}",
                                  existing_labels=ctx.existing_labels, playbook_rules=SEED_PLAYBOOK,
                                  max_hosts=50)
        naming = ctx.namer.name(payload)
        case = evaluate_candidate(ctx, cand, naming, i, taken, prompt_hash=NamerClient.key(payload))
        case["naming"]["prompt_hash"] = NamerClient.key(payload)
        cases.append(case)
        ctx.seen_hosts.update(cand.hosts)
        _log(f"  {case['case_id']} {naming.status:7s} {case['verdict']:9s} "
             f"hosts={len(cand.hosts)} gain={_case_gain(case):.3f} "
             f"{','.join(r['code'] for r in case['reasons'])}")

    # one edit op per round: the best shadow candidate
    shadows = [c for c in cases if c["verdict"] == "shadow"]
    for c in shadows:
        c["selected"] = False
    new_tax = ctx.tax
    if shadows:
        best = max(shadows, key=lambda c: ev_gain(c["evidence"][c["proposal"]["op"]]))
        best["selected"] = True
        for c in shadows:
            if c is not best:
                c["reasons"].append(_reason("R-NOT-SELECTED"))
        node = tx.TagNode.from_dict(best["proposal"]["node"])
        ev = best["evidence"][best["proposal"]["op"]]
        gain = ev_gain(ev)
        evidence = {"case_id": best["case_id"], "gain": gain, "placebo_p": ev["placebo"]["p_value"],
                    "controls": {k: ev["controls"][k] for k in ("G_ctl", "G_rand", "delta", "ci_low", "ci_high",
                                                                "normal_ci_low", "normal_ci_high", "ci_low_gate")},
                    "prompt_hash": best["naming"].get("prompt_hash")}
        if best["proposal"]["op"] == "split":
            rest = tx.TagNode.from_dict(best["proposal"]["rest_node"])
            new_tax = ctx.tax.apply(tx.Split(parent=best["proposal"]["parent"], children=[node, rest],
                                             round=ctx.round, evidence=evidence, gain=gain))
        else:
            new_tax = ctx.tax.apply(tx.Derive(node=node, round=ctx.round, evidence=evidence, gain=gain))
        round_info["selected"] = best["case_id"]
        round_info["op"] = best["proposal"]["op"]
        retest_target = best
    elif cfg.force_retest and cfg.retest:
        scored = [c for c in cases if c["proposal"] and c["evidence"]]
        retest_target = max(scored, key=_case_gain) if scored else None
        if retest_target is not None:
            round_info["forced_retest"] = retest_target["case_id"]
            _log(f"  no candidate entered shadow; FORCED machinery retest of {retest_target['case_id']} "
                 f"(pipeline check only, not evidence)")
    else:
        retest_target = None
    if retest_target is not None and cfg.retest:
        _log(f"  paired OOF retest of {retest_target['case_id']} (B={cfg.retest_B})")
        rt = retest_candidate(ctx, retest_target)
        rt["forced"] = retest_target["verdict"] != "shadow"
        retest_target["retest"] = rt
        _log(f"  ΔAUC={rt['paired_delta']['delta']['roc_auc']:+.4f} "
             f"CI=[{rt['paired_delta']['ci_low']['roc_auc']:+.4f}, "
             f"{rt['paired_delta']['ci_high']['roc_auc']:+.4f}] "
             f"MDE80={rt['paired_delta']['mde80']['roc_auc']:.4f} "
             f"→ {rt['decision']}{' (forced)' if rt['forced'] else ''}")
    return cases, new_tax, round_info


def run_growth_loop(cfg: LoopConfig) -> dict:
    """Run ``cfg.rounds`` rounds and write run JSON / report / taxonomy versions."""
    t0 = time.time()
    out_dir = Path(cfg.out_dir) if cfg.out_dir is not None else PROJECT_ROOT / "results" / \
        f"growth_smoke_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    case_library = Path(cfg.case_library) if cfg.case_library is not None else \
        PROJECT_ROOT / "results" / "growth_smoke_case_library.jsonl"

    _log("labels + folds (train only)")
    labels = data.load_labels("train").sort("sample_id")
    ids = labels["sample_id"].to_list()
    y = labels["flag"].to_numpy().astype(int)
    folds = make_folds(y)

    _log("events → sessionised base + unit table")
    base = F.as_sessionized("train")
    units = tx.unit_table(base)
    inc = M.user_host_incidence(base)
    if inc.users != ids:
        raise RuntimeError("incidence users do not match the label table")
    train_hosts = inc.hosts

    if cfg.taxonomy_path is not None:
        tax = tx.Taxonomy.load(cfg.taxonomy_path)
        tax.meta["continued_from"] = str(cfg.taxonomy_path)
    else:
        tax = tx.seed_taxonomy(restrict_to_hosts=train_hosts)
    _log(f"taxonomy v{tax.version}: {len(tax)} nodes, {len(tax.feature_tags())} featured leaves")

    _log("B3 features (B0 + tag features)")
    X_b0 = structural_features("train").reindex(ids)
    X_tag = F.build_tag_features(base, tax, cfg.templates, cfg.windows, sample_ids=ids, units=units)
    X_main = X_b0.join(X_tag)
    parent_cols = {t: list(cols) for t, cols in X_tag.attrs.get("tag_columns", {}).items()}
    lineage = dict(X_tag.attrs.get("lineage", {}))
    coverage = tax.coverage(base, units=units)
    _log(f"features: {X_main.shape[1]} columns; tag event coverage {coverage['event_coverage']:.3f}")

    oof_cache = OofCache(enabled=cfg.oof_cache)
    oof_main, cached = oof_cache.get_or_fit(X_main, y, folds)
    metrics_main = evaluation.evaluate(y, oof_main, ids)
    g, h = S.residuals(y, oof_main)
    _log(f"main OOF ROC-AUC={metrics_main['roc_auc']:.4f} (cached={cached})")

    active_tags = tax.feature_tags()
    active_hits = tax.hit_users(base, tags=active_tags, sample_ids=ids, units=units)
    existing_labels = [{"id": t, "name": tax.get(t).name, "definition": tax.get(t).definition}
                       for t in active_tags]
    namer = NamerClient(cache_path=cfg.namer_cache, timeout_s=cfg.namer_timeout_s, enabled=cfg.use_llm,
                        fallback=cfg.namer_fallback)

    result: dict[str, Any] = {
        "schema": "agentxgb.growth_run.v1",
        "generated_utc": _utc_now(),
        "metrics_version": evaluation.METRICS_VERSION,
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()},
        "seeds": {"model": SEED, "fold": SEED, "bootstrap": BOOTSTRAP_SEED},
        "data_fingerprint": {"train": data.source_sha256("train")},
        "splits_read": ["train"],
        "oot_read_count": "unchanged (this loop reads train only)",
        "taxonomy": {"version": tax.version, "n_nodes": len(tax), "featured_tags": active_tags,
                     "coverage": coverage},
        "templates_hash": F.templates_hash(cfg.templates, cfg.windows),
        "joint_version": tax.joint_version(F.templates_hash(cfg.templates, cfg.windows),
                                           data.source_sha256("train")),
        "main": {"n_columns": int(X_main.shape[1]), "n_tag_columns": int(X_tag.shape[1]),
                 "oof_metrics": metrics_main, "oof_cached": cached},
        "playbook": SEED_PLAYBOOK,
        "rounds": [],
        "namer": None,
        "out_dir": str(out_dir),
        "case_library": str(case_library),
    }

    seen_hosts: set[str] = set()
    for r in range(1, cfg.rounds + 1):
        common = dict(cfg=cfg, round=r, tax=tax, base=base, units=units, namer=namer, oof_cache=oof_cache,
                      existing_labels=existing_labels, seen_hosts=seen_hosts, parent_cols=parent_cols)
        if cfg.retest_mode == "nested":
            # mine + fit on one frozen fold, score the other one; alternate by round
            mine_idx, eval_idx = folds[(r - 1) % 2][1], folds[r % 2][1]
            ids_m = [ids[i] for i in mine_idx]
            y_m = y[mine_idx]
            folds_m = make_folds(y_m)
            oof_m, _ = oof_cache.get_or_fit(X_main.iloc[mine_idx], y_m, folds_m)
            g_m, h_m = S.residuals(y_m, oof_m)
            inc_m = M.Incidence(users=ids_m, hosts=inc.hosts, matrix=inc.matrix[mine_idx],
                                n_events=inc.n_events[mine_idx])
            ctx = RoundContext(inc=inc_m, ids=ids_m, y=y_m, folds=folds_m, X_main=X_main.iloc[mine_idx],
                               oof_main=oof_m, g=g_m, h=h_m, active_hits=active_hits.iloc[mine_idx],
                               X_eval=X_main.iloc[eval_idx], y_eval=y[eval_idx],
                               ids_eval=[ids[i] for i in eval_idx], **common)
            mine_info = {"n": len(ids_m), "n_pos": int(y_m.sum()),
                         "inner_oof_auc": evaluation.evaluate(y_m, oof_m, ids_m)["roc_auc"],
                         "eval_n": int(len(eval_idx)), "eval_n_pos": int(y[eval_idx].sum())}
            _log(f"round {r}: nested mode — mine on {mine_info['n']} users ({mine_info['n_pos']} positives), "
                 f"evaluate on {mine_info['eval_n']} untouched users")
        else:
            ctx = RoundContext(inc=inc, ids=ids, y=y, folds=folds, X_main=X_main, oof_main=oof_main, g=g, h=h,
                               active_hits=active_hits, **common)
            mine_info = {"n": len(ids), "n_pos": int(y.sum()), "inner_oof_auc": metrics_main["roc_auc"],
                         "eval_n": None, "eval_n_pos": None}
        version_before = tax.version
        cases, new_tax, info = run_round(ctx)
        _append_cases(case_library, cases)
        tax = new_tax
        tax.save(out_dir / f"taxonomy_round_{r}.json")
        result["rounds"].append({
            "round": r, "taxonomy_version_before": version_before, "taxonomy_version_after": tax.version,
            "retest_mode": cfg.retest_mode, "mine_set": mine_info,
            "info": info, "cases": cases,
            "n_shadow": sum(c["verdict"] == "shadow" for c in cases),
            "n_rejected": sum(c["verdict"] == "rejected" for c in cases),
            "n_proposed": sum(c["verdict"] == "proposed" for c in cases),
        })
    result["namer"] = {"calls": namer.n_calls, "cache_hits": namer.n_cache_hits, "errors": namer.n_errors,
                       "cache_path": str(namer.cache_path)}
    result["runtime_seconds"] = round(time.time() - t0, 1)
    (out_dir / "run.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=tx._json_default))
    used = {c["naming"]["prompt_hash"]: {"hosts": c["mined"]["hosts"], "source": c["naming"]["source"],
                                         "response": c["naming"]["response"]}
            for rd in result["rounds"] for c in rd["cases"] if c["naming"].get("prompt_hash")}
    (out_dir / "namer_responses.json").write_text(json.dumps(used, ensure_ascii=False, indent=2,
                                                             default=tx._json_default))
    write_report(result, out_dir / "report.md")
    _log(f"done in {result['runtime_seconds']}s → {out_dir}")
    return result


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------
def _f(x, nd: int = 4) -> str:
    if x is None:
        return "—"
    if isinstance(x, float) and np.isnan(x):
        return "NaN"
    if isinstance(x, (int, float, np.integer, np.floating)):
        return f"{float(x):.{nd}f}"
    return str(x)


def write_report(res: dict, path: Path) -> Path:
    cfg = res["config"]
    lines: list[str] = []
    ap = lines.append
    ap("# 生长循环 v0 运行报告（W3）")
    ap("")
    ap(f"> 生成：{res['generated_utc']} · 指标协议 `docs/metrics.md` {res['metrics_version']}（冻结）· "
       f"只读 `train`（events + train flag）· 种子 model={res['seeds']['model']} / "
       f"bootstrap={res['seeds']['bootstrap']} · 运行时长 {res['runtime_seconds']}s")
    ap("")
    ap("## 1. 设置")
    ap("")
    ap(f"- 体系版本 `{res['taxonomy']['version']}`（联合版本 `{res['joint_version']}`）："
       f"{res['taxonomy']['n_nodes']} 个节点，{len(res['taxonomy']['featured_tags'])} 个 active 叶子；"
       f"种子覆盖 train 事件 {res['taxonomy']['coverage']['event_coverage']:.1%}、用户 "
       f"{res['taxonomy']['coverage']['user_coverage']:.1%}。")
    ap(f"- main = B0（22 结构特征）+ {res['main']['n_tag_columns']} 个标签特征（模板 "
       f"`{','.join(cfg['templates'])}` × 窗口 `{','.join(cfg['windows'])}`，模板库哈希 "
       f"`{res['templates_hash']}`）。")
    ap(f"- select：train 用户分层 2 折 OOF；main OOF ROC-AUC = **{_f(res['main']['oof_metrics']['roc_auc'])}**，"
       f"AP = {_f(res['main']['oof_metrics']['average_precision'])}，"
       f"R@5% = {_f(res['main']['oof_metrics']['recall_at_5pct'], 3)}（n={res['main']['oof_metrics']['n']}，"
       f"正例 {res['main']['oof_metrics']['n_pos']}）。")
    ap(f"- 矿工：束宽 {cfg['beam_width']}，|S| ≤ {cfg['max_hosts']}，最小支撑 {cfg['min_users']} 用户；"
       f"λ={cfg['lam']}，γ(维护成本)={cfg['gamma_cost']}，β={cfg['beta']}；placebo ×{cfg['n_placebo']}，"
       f"对照随机分组 ×{cfg['n_control_reps']}，bootstrap B={cfg['n_boot']}。")
    ap(f"- DSH namer：本次真实调用 {res['namer']['calls']} 次、缓存命中 {res['namer']['cache_hits']} 次、"
       f"错误 {res['namer']['errors']} 次（缓存 `{res['namer']['cache_path']}`；缓存命中 = 此前真实 DSH 调用"
       f"留下并已通过 schema 校验的响应，重跑不重复烧 token）。")
    ap("")
    for rd in res["rounds"]:
        ap(f"## 2.{rd['round']} 第 {rd['round']} 轮")
        ap("")
        info = rd["info"]
        if not rd["cases"]:
            ap("本轮没有候选通过矿工约束。")
            ap("")
            continue
        ms = rd.get("mine_set") or {}
        if rd.get("retest_mode") == "nested":
            ap(f"挖掘集 n={ms.get('n')}（正例 {ms.get('n_pos')}，内部 OOF AUC {_f(ms.get('inner_oof_auc'))}）；"
               f"评估集 n={ms.get('eval_n')}（正例 {ms.get('eval_n_pos')}）。")
        ap(f"候选 {info['n_candidates']} 个；残差池 {info['residual_pool']['n_users']} 人"
           f"（其中正例 {info['residual_pool']['n_pos']}）；富集显著 host {info['n_enriched_hosts']} 个。"
           f"shadow {rd['n_shadow']} / proposed {rd['n_proposed']} / rejected {rd['n_rejected']}。")
        ap("")
        ap("| case | hosts | 名称 | 裁决 | 原因 | G | placebo p | G_ctl | G_rand | ΔG [CI] |")
        ap("|---|---|---|---|---|---|---|---|---|---|")
        for c in rd["cases"]:
            hosts = c["mined"]["hosts"]
            name = (c["naming"].get("response") or {}).get("name") or "—"
            ev = c["evidence"].get(c["proposal"]["op"]) if c["proposal"] else None
            if ev:
                ctl = ev["controls"]
                ap(f"| {c['case_id']}{' ★' if c.get('selected') else ''} | {len(hosts)}: "
                   f"{', '.join(hosts[:4])}{'…' if len(hosts) > 4 else ''} | {name} | {c['verdict']} | "
                   f"{', '.join(r['code'] for r in c['reasons']) or '—'} | {_f(ev_gain(ev), 3)} | "
                   f"{_f(ev['placebo']['p_value'], 4)} | {_f(ctl['G_ctl'], 3)} | {_f(ctl['G_rand'], 3)} | "
                   f"{_f(ctl['delta'], 3)} [{_f(ctl['ci_low'], 3)}, {_f(ctl['ci_high'], 3)}] |")
            else:
                ap(f"| {c['case_id']} | {len(hosts)}: {', '.join(hosts[:4])} | {name} | {c['verdict']} | "
                   f"{', '.join(r['code'] for r in c['reasons'])} | — | — | — | — | — |")
        ap("")
        for c in rd["cases"]:
            if c.get("retest"):
                rt = c["retest"]
                d = rt["paired_delta"]
                ap(f"### 配对重训（{c['case_id']}，{rt['op']}）— 单轮，只作 suggestive"
                   + ("\n\n> **forced**：该候选未进入 shadow（" + c["verdict"] + "），本节只是流程机械校验，不是证据。"
                      if rt.get("forced") else ""))
                ap("")
                ap(f"- 模式 `{rt.get('mode', 'oof')}`；反事实模型 {rt['counterfactual_columns']} 列 vs main "
                   f"{rt['main_columns']} 列；B={d['B']}，seed={d['seed']}。")
                if rt.get("mode", "oof") == "oof":
                    ap("- ⚠️ 候选是在**同一批 train 用户**的 OOF 残差上挖出来的，再在同一批用户上配对重训，"
                       "ΔAUC 受选择偏差抬高（实测约 3 倍，见 `docs/growth.md` §已知限制），只作排序 / 闸门参考；"
                       "无偏读数请用缺省口径 `--retest-mode nested`（用户不相交）。")
                else:
                    ap("- 候选在一半 train 用户上挖掘并拟合，在另一半（未参与挖掘）上打分：用户不相交，无选择偏差；"
                       "正例约减半，功效低。")
                ap(f"- ΔROC-AUC = **{_f(d['delta']['roc_auc'])}** "
                   f"[{_f(d['ci_low']['roc_auc'])}, {_f(d['ci_high']['roc_auc'])}]，"
                   f"SE_Δ={_f(d['se']['roc_auc'])}，MDE80={_f(d['mde80']['roc_auc'])}。")
                ap(f"- ΔAP = {_f(d['delta']['average_precision'])} "
                   f"[{_f(d['ci_low']['average_precision'])}, {_f(d['ci_high']['average_precision'])}]；"
                   f"ΔRecall@5% = {_f(d['delta']['recall_at_5pct'], 3)} "
                   f"[{_f(d['ci_low']['recall_at_5pct'], 3)}, {_f(d['ci_high']['recall_at_5pct'], 3)}]。")
                ap("- 两折 ΔROC-AUC：" + "；".join(f"{k} {_f(v['roc_auc'])}" for k, v in rt["fold_deltas"].items()) + "。")
                ap("- 接受门（docs/metrics.md §6.2）：" + "；".join(
                    f"{k} {'✓' if g['pass'] else '✗'}" for k, g in rt["gates"].items() if k.startswith("G")) + "。")
                ap(f"- 决定：**{rt['decision']}**（G6 人工签署未发生，循环不会自动晋升）。")
                ap("")
    ap("## 3. 读数与限制")
    ap("")
    ap("- 本报告的残差增益 / placebo / 同基数对照是 **select 侧的廉价预筛**，不是晋升依据；"
       "单轮 ΔAUC 低于实测 MDE80 时只记 shadow（docs/metrics.md §5.2）。")
    ap("- 表中 ΔG 的区间是 percentile CI；裁决门用 `ci_low_gate = min(percentile 下界, 正态近似下界)`，"
       "因为增益 ½G²/(H+λ) 对 G 是凸的，percentile 区间会整体上偏（见 `scoring.same_cardinality_controls`）。")
    ap("- 评审（盲评精确率）与提案方同为 DeepSeek-Flash，method §5.6 红线要求评审方换模型 + 人工抽检，"
       "因此 v0 不做自动晋升；reviewer 角色留给后续阶段。")
    ap("- `test` / `oot` 的 flag 未被读取；OOT 读取预算不变。")
    ap("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m agentxgb.loop", description="Growth loop v0 (train only)")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--max-candidates", type=int, default=5)
    ap.add_argument("--max-hosts", type=int, default=6)
    ap.add_argument("--beam-width", type=int, default=30)
    ap.add_argument("--min-users", type=int, default=10)
    ap.add_argument("--no-llm", action="store_true", help="skip the DSH namer (all candidates are dropped)")
    ap.add_argument("--namer-fallback", choices=["rule", "skip"], default="rule")
    ap.add_argument("--namer-timeout", type=float, default=180.0)
    ap.add_argument("--no-retest", action="store_true", help="skip the paired OOF retrain")
    ap.add_argument("--retest-mode", choices=["oof", "nested"], default="nested",
                    help="nested (default): mine+fit on one half of train, score the untouched half "
                         "(user-disjoint, unbiased); oof: paired OOF retest on all train users "
                         "(selection-biased, ranking/gate reference only)")
    ap.add_argument("--force-retest", action="store_true",
                    help="machinery check: retest the best scored candidate even if nothing entered shadow")
    ap.add_argument("--no-split", action="store_true", help="skip split evaluation")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--case-library", type=Path, default=None)
    ap.add_argument("--taxonomy", type=Path, default=None, help="continue from a saved taxonomy JSON")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = LoopConfig(
        rounds=args.rounds, max_candidates=args.max_candidates, max_hosts=args.max_hosts,
        beam_width=args.beam_width, min_users=args.min_users, use_llm=not args.no_llm,
        namer_fallback=args.namer_fallback, namer_timeout_s=args.namer_timeout,
        retest=not args.no_retest, force_retest=args.force_retest, retest_mode=args.retest_mode,
        split_evaluation=not args.no_split,
        out_dir=args.out_dir, case_library=args.case_library, taxonomy_path=args.taxonomy)
    run_growth_loop(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

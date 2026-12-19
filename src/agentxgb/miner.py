"""Residual miner (W3) — method.md §5.5: ledger, residual pool, enrichment, beam search.

The miner turns train-OOF residuals into **evidence for proposals**.  It never
names anything: a mined host set is an anonymous subgroup that the DSH namer
role must name and turn into a matcher before it can be scored as a tag
(method §5.5: "命名失败即丢弃").

Pipeline::

    OOF p_i → g_i = p_i − y_i, h_i = p_i(1 − p_i)
      → residual ledger   (host → Σg, Σh, n_users, n_events)
      → residual pool     (top x% users by |g|)
      → enrichment        P(host | pool) / P(host | all) + Fisher + BH(FDR)
      → beam search       host sets S scored ½(ΣG_S)²/(ΣH_S+λ) − γ|S|^β

Beam-search score note: the method writes the score with host-level sums
(``(Σ_h G_h)²/(Σ_h H_h+λ)``), which double-counts users who visited several
hosts of ``S``.  At CERT scale the exact union is cheap, so this module scores
the **user-level union** of the set instead; the two agree for disjoint hosts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import fisher_exact

from agentxgb import data
from agentxgb.scoring import DEFAULT_LAM, _check_gh, _validate_reg


@dataclass
class Incidence:
    """User × host visit matrix (boolean) with event counts."""

    users: list[str]
    hosts: list[str]
    matrix: np.ndarray  # (n_users, n_hosts) bool
    n_events: np.ndarray  # (n_users, n_hosts) int64

    @property
    def n_users(self) -> int:
        return len(self.users)

    @property
    def n_hosts(self) -> int:
        return len(self.hosts)

    def host_index(self) -> dict[str, int]:
        return {h: i for i, h in enumerate(self.hosts)}

    def hits_for(self, hosts: Iterable[str]) -> np.ndarray:
        """User-level hit vector (bool) of a host set."""
        idx = self.host_index()
        cols = [idx[h] for h in hosts if h in idx]
        if not cols:
            return np.zeros(self.n_users, dtype=bool)
        return self.matrix[:, cols].any(axis=1)


def user_host_incidence(events: str | Sequence[str] | pl.DataFrame | pl.LazyFrame,
                        min_users: int = 1) -> Incidence:
    """Build the user × host incidence from a split name or an event frame.

    Rows are sorted by ``sample_id`` and columns by ``host`` (deterministic).
    Hosts visited by fewer than ``min_users`` users are dropped.
    """
    if isinstance(events, str):
        hc = data.host_user_counts(events)
    elif isinstance(events, (list, tuple)) and events and all(isinstance(e, str) for e in events):
        hc = pl.concat([data.host_user_counts(e) for e in events])
        hc = hc.group_by(["sample_id", "host"]).agg(
            pl.col("n_events").sum(), pl.col("n_days").max(), pl.col("first_ts").min(), pl.col("last_ts").max())
    else:
        lf = events.lazy() if isinstance(events, pl.DataFrame) else events
        hc = lf.group_by(["sample_id", "host"]).agg(pl.len().alias("n_events")).collect()
    users = sorted(hc["sample_id"].unique().to_list())
    keep = (hc.group_by("host").len().filter(pl.col("len") >= min_users)["host"].sort().to_list())
    hc = hc.filter(pl.col("host").is_in(keep))
    if hc.height == 0:
        return Incidence(users=[], hosts=[], matrix=np.zeros((0, 0), dtype=bool), n_events=np.zeros((0, 0), dtype=np.int64))
    piv = hc.pivot(on="host", index="sample_id", values="n_events", aggregate_function="first")
    piv = piv.sort("sample_id")
    pdf = piv.to_pandas().set_index("sample_id").reindex(users)
    hosts = sorted(h for h in pdf.columns if h is not None)
    pdf = pdf[hosts]
    ev = pdf.fillna(0).to_numpy(dtype=np.int64)
    return Incidence(users=users, hosts=hosts, matrix=ev > 0, n_events=ev)


# --------------------------------------------------------------------------
# ledger / pool / enrichment
# --------------------------------------------------------------------------
def residual_ledger(inc: Incidence, g, h, lam: float = DEFAULT_LAM) -> pd.DataFrame:
    """``host → (Σg, Σh, n_users, n_events, score)`` — the residual sufficient statistics."""
    g, h = _check_gh(g, h, inc.n_users)
    _validate_reg(lam, 0.0)
    M = inc.matrix.astype(float)
    G = g @ M
    H = h @ M
    n_users = inc.matrix.sum(axis=0)
    n_events = inc.n_events.sum(axis=0)
    out = pd.DataFrame({
        "host": inc.hosts,
        "G": G,
        "H": H,
        "n_users": n_users.astype(int),
        "n_events": n_events.astype(int),
        "mean_g": np.divide(G, n_users, out=np.zeros_like(G), where=n_users > 0),
        "score": 0.5 * G * G / (H + lam),
        "hit_rate": n_users / inc.n_users if inc.n_users else 0.0,
    })
    return out.sort_values(["score", "host"], ascending=[False, True]).reset_index(drop=True)


def residual_pool(g, frac: float = 0.05, min_size: int = 1) -> np.ndarray:
    """Boolean mask of the ``frac`` users with the largest ``|g|`` (ties by index)."""
    g = np.asarray(g, dtype=float)
    n = g.size
    k = max(min_size, int(math.ceil(frac * n)))
    k = min(k, n)
    order = np.lexsort((np.arange(n), -np.abs(g)))
    mask = np.zeros(n, dtype=bool)
    mask[order[:k]] = True
    return mask


def enrichment(inc: Incidence, pool_mask, min_support: int = 10, fdr: float = 0.01) -> pd.DataFrame:
    """Enrichment of every host in the residual pool.

    ``enrich(host) = P(host | pool) / P(host | all)``; one-sided Fisher exact
    test ("greater") on the 2×2 table ``(pool / not pool) × (hit / no hit)``;
    Benjamini–Hochberg q-values over all hosts; a host is ``significant`` when
    ``q < fdr``, its total support is ≥ ``min_support`` users and it is hit by
    at least one pool user.
    """
    pool = np.asarray(pool_mask, dtype=bool)
    if pool.shape != (inc.n_users,):
        raise ValueError("pool_mask must be a boolean vector aligned with the incidence users")
    n_pool = int(pool.sum())
    n_all = inc.n_users
    if n_pool == 0 or n_pool == n_all:
        return pd.DataFrame(columns=["host", "a", "b", "c", "d", "enrichment", "p_value", "q_value", "significant"])
    M = inc.matrix
    hit_pool = M[pool].sum(axis=0).astype(int)
    hit_all = M.sum(axis=0).astype(int)
    a = hit_pool
    b = n_pool - a
    c = hit_all - a
    d = (n_all - n_pool) - c
    with np.errstate(divide="ignore", invalid="ignore"):
        p_pool = a / n_pool
        p_all = hit_all / n_all
        enrich = np.where(p_all > 0, p_pool / np.where(p_all > 0, p_all, 1.0), 0.0)
    pvals = np.array([fisher_exact([[int(a[i]), int(b[i])], [int(c[i]), int(d[i])]], alternative="greater")[1]
                      for i in range(inc.n_hosts)])
    order = np.argsort(pvals, kind="stable")
    q = np.empty_like(pvals)
    m = len(pvals)
    running = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        running = min(running, pvals[i] * m / rank)
        q[i] = running
    out = pd.DataFrame({
        "host": inc.hosts, "a": a, "b": b, "c": c, "d": d,
        "enrichment": enrich, "p_value": pvals, "q_value": q,
        "n_users": hit_all,
        "significant": (q < fdr) & (hit_all >= min_support) & (a >= 1) & (enrich > 1.0),
    })
    return out.sort_values(["q_value", "enrichment", "host"], ascending=[True, False, True]).reset_index(drop=True)


# --------------------------------------------------------------------------
# beam search
# --------------------------------------------------------------------------
@dataclass
class MinedCandidate:
    """An anonymous host subgroup proposed by the miner (no name, no matcher)."""

    hosts: tuple[str, ...]
    score: float
    gain: float
    G: float
    H: float
    n_users: int
    sign: int
    source: str = "beam"
    evidence: list[dict] = field(default_factory=list)
    #: tag the candidate was carved out of (heterogeneity split), else ``None``
    parent: str | None = None

    @property
    def direction(self) -> str:
        """``risk_up``: covers under-predicted positives (G<0); ``risk_down``: over-predicted."""
        return "risk_up" if self.sign < 0 else "risk_down"

    def to_dict(self) -> dict:
        return {"hosts": list(self.hosts), "score": self.score, "gain": self.gain, "G": self.G, "H": self.H,
                "n_users": self.n_users, "sign": self.sign, "direction": self.direction,
                "source": self.source, "parent": self.parent, "evidence": self.evidence}


def candidate_from_hosts(inc: Incidence, hosts: Sequence[str], g, h, lam: float = DEFAULT_LAM,
                         gamma: float = 0.0, beta: float = 1.0, source: str = "hosts",
                         evidence: list[dict] | None = None) -> MinedCandidate:
    """Exact user-level score of a host set (union of the users who visited any of them)."""
    g, h = _check_gh(g, h, inc.n_users)
    _validate_reg(lam, gamma)
    hits = inc.hits_for(hosts)
    G = float(g[hits].sum())
    H = float(h[hits].sum())
    k = len(tuple(hosts))
    gain = 0.5 * G * G / (H + lam) - gamma
    return MinedCandidate(hosts=tuple(hosts), score=gain - gamma * (k ** beta), gain=gain, G=G, H=H,
                          n_users=int(hits.sum()), sign=int(np.sign(G)) or 1, source=source,
                          evidence=list(evidence or []))


def beam_search(
    inc: Incidence,
    g,
    h,
    *,
    lam: float = DEFAULT_LAM,
    gamma: float = 0.0,
    beta: float = 1.0,
    beam_width: int = 30,
    max_hosts: int = 12,
    max_pool: int = 150,
    min_users: int = 10,
    min_child_weight: float = 1.0,
    top_n: int = 10,
    max_jaccard: float = 0.6,
    per_size: int = 2,
    min_set_size: int = 1,
    max_hit_rate: float | None = None,
    pool_hosts: Sequence[str] | None = None,
    exclude_hosts: Sequence[str] | None = None,
) -> list[MinedCandidate]:
    """Greedy forward beam search over host sets.

    Score ``½ G_S²/(H_S+λ) − γ |S|^β`` on the user-level union of ``S``.
    Constraints: ``H_S ≥ min_child_weight``, ``|hits_S| ≥ min_users``,
    ``|S| ≤ max_hosts`` and, optionally, ``|hits_S| / n_users ≤ max_hit_rate``
    (an upper coverage bound: the method only states a lower bound, but with a
    near-random model the absolute gain grows with the number of positives a
    set covers, so without a ceiling every candidate is a majority segment
    rather than a tag).  The beam keeps the ``beam_width`` best states per
    level; the archive of every visited state is filtered for diversity
    (at most ``per_size`` sets of one size, user-hit Jaccard ≤ ``max_jaccard``
    against already selected candidates, ``|S| ≥ min_set_size``) and the
    ``top_n`` best are returned.  ``min_set_size = 2`` drops single hosts: a
    one-host tag is a host-bag column, not a semantic category, and its
    same-cardinality frequency control is the host itself.

    The per-size cap matters when the residuals are dominated by the label
    (near-random model): the absolute gain grows with the number of positives
    a set covers, so without it every returned set is the broadest one.  Small
    sets are also the ones a namer can turn into a coherent tag.
    """
    g, h = _check_gh(g, h, inc.n_users)
    _validate_reg(lam, gamma)
    if beam_width < 1 or max_hosts < 1 or top_n < 1:
        raise ValueError("beam_width, max_hosts and top_n must be >= 1")
    idx = inc.host_index()
    excluded = {idx[x] for x in (exclude_hosts or []) if x in idx}
    if pool_hosts is None:
        pool_all = list(range(inc.n_hosts))
    else:
        pool_all = [idx[x] for x in pool_hosts if x in idx]
    n_users_h = inc.matrix.sum(axis=0)
    eligible = [c for c in pool_all if n_users_h[c] >= min_users and c not in excluded]
    if not eligible:
        return []
    max_users = None if max_hit_rate is None else int(math.floor(max_hit_rate * inc.n_users))
    eligible = [c for c in eligible if max_users is None or int(n_users_h[c]) <= max_users]
    if not eligible:
        return []
    X = inc.matrix[:, eligible]
    Gh = g @ X.astype(float)
    Hh = h @ X.astype(float)
    single = 0.5 * Gh * Gh / (Hh + lam)
    if len(eligible) > max_pool:
        keep = np.lexsort((np.arange(len(eligible)), -single))[:max_pool]
        eligible = [eligible[i] for i in sorted(keep.tolist())]
        X = inc.matrix[:, eligible]
    P = len(eligible)

    archive: dict[frozenset[int], tuple[float, np.ndarray, float, float]] = {}
    beam: list[tuple[frozenset[int], np.ndarray, float, float, float]] = [
        (frozenset(), np.zeros(inc.n_users, dtype=bool), 0.0, 0.0, 0.0)]
    for _level in range(1, max_hosts + 1):
        next_states: dict[frozenset[int], tuple[frozenset[int], np.ndarray, float, float, float]] = {}
        for S, union, G, H, _score in beam:
            for j in range(P):
                c = eligible[j]
                if c in S:
                    continue
                new_union = union | X[:, j]
                added = new_union & ~union
                if not added.any():
                    continue
                Gn = G + float(g[added].sum())
                Hn = H + float(h[added].sum())
                n_union = int(new_union.sum())
                if Hn < min_child_weight or n_union < min_users:
                    continue
                if max_users is not None and n_union > max_users:
                    continue
                key = S | {c}
                score = 0.5 * Gn * Gn / (Hn + lam) - gamma * (len(key) ** beta)
                if key not in archive or score > archive[key][0]:
                    archive[key] = (score, new_union, Gn, Hn)
                if key not in next_states or score > next_states[key][4]:
                    next_states[key] = (key, new_union, Gn, Hn, score)
        if not next_states:
            break
        beam = sorted(next_states.values(), key=lambda t: (-t[4], tuple(sorted(t[0]))))[:beam_width]
        if _level == max_hosts:
            break

    ranked = sorted(archive.items(), key=lambda kv: (-kv[1][0], tuple(sorted(kv[0]))))
    selected: list[MinedCandidate] = []
    selected_hits: list[np.ndarray] = []
    size_count: dict[int, int] = {}
    for key, (score, union, G, H) in ranked:
        if len(key) < min_set_size:
            continue
        if size_count.get(len(key), 0) >= per_size:
            continue
        if any(_jaccard(union, prev) > max_jaccard for prev in selected_hits):
            continue
        size_count[len(key)] = size_count.get(len(key), 0) + 1
        hosts = tuple(sorted(inc.hosts[c] for c in key))
        k = len(key)
        selected.append(MinedCandidate(
            hosts=hosts, score=score, gain=0.5 * G * G / (H + lam) - gamma, G=G, H=H,
            n_users=int(union.sum()), sign=int(np.sign(G)) or 1, source="beam"))
        selected_hits.append(union)
        if len(selected) >= top_n:
            break
    return selected


def _jaccard(a: np.ndarray, b: np.ndarray) -> float:
    inter = int((a & b).sum())
    union = int((a | b).sum())
    return inter / union if union else 0.0


# --------------------------------------------------------------------------
# heterogeneity diagnosis → Split candidates (method §5.5 item 4 ③)
# --------------------------------------------------------------------------
def heterogeneity_candidates(
    inc: Incidence,
    g,
    h,
    tag_hosts: Mapping[str, Sequence[str]],
    *,
    lam: float = DEFAULT_LAM,
    gamma: float = 0.0,
    beta: float = 1.0,
    min_users: int = 10,
    min_set_size: int = 2,
    max_per_tag: int = 1,
) -> list[MinedCandidate]:
    """Sub-groups of existing tags whose hosts have conflicting residual signs.

    For every tag with at least ``2 * min_set_size`` hosts, the hosts are split
    by the sign of their ledger ``Σg``: hosts covering under-predicted positives
    (``G_h < 0``) versus over-predicted users (``G_h > 0``).  A group becomes a
    candidate when it has enough hosts and users; the *rest* of the tag is the
    default-direction sibling.  The split only becomes an edit op if the namer
    can give the sub-group a definition that explains the statistical split.
    """
    g, h = _check_gh(g, h, inc.n_users)
    _validate_reg(lam, gamma)
    led = residual_ledger(inc, g, h, lam).set_index("host")
    out: list[MinedCandidate] = []
    for tag_id, hosts in tag_hosts.items():
        hosts = [x for x in hosts if x in led.index]
        if len(hosts) < 2 * min_set_size:
            continue
        G = led.loc[hosts, "G"]
        groups = [sorted(G[G < 0].index.tolist()), sorted(G[G > 0].index.tolist())]
        made = 0
        for group in sorted(groups, key=lambda grp: (len(grp), grp)):
            if len(group) < min_set_size or made >= max_per_tag:
                continue
            rest_hosts = [x for x in hosts if x not in set(group)]
            if len(rest_hosts) < min_set_size:
                continue  # a split needs two non-trivial sides, not "tag minus one host"
            cand = candidate_from_hosts(inc, group, g, h, lam, gamma, beta, source="heterogeneity")
            rest_hits = inc.hits_for(rest_hosts)
            if cand.n_users < min_users or int(rest_hits.sum()) < min_users:
                continue
            cand.parent = tag_id
            cand.evidence = host_evidence(inc, g, h, group)
            out.append(cand)
            made += 1
    return sorted(out, key=lambda c: (-c.score, c.parent or "", c.hosts))


# --------------------------------------------------------------------------
# convenience: the whole miner
# --------------------------------------------------------------------------
def host_evidence(inc: Incidence, g, h, hosts: Sequence[str], enrich: pd.DataFrame | None = None) -> list[dict]:
    """Per-host evidence rows for the namer payload: ``host, g, h, n, enrichment``."""
    led = residual_ledger(inc, g, h).set_index("host")
    enr = enrich.set_index("host") if enrich is not None and len(enrich) else None
    rows = []
    for host in hosts:
        if host not in led.index:
            continue
        r = led.loc[host]
        row = {"host": host, "g": round(float(r["G"]), 6), "h": round(float(r["H"]), 6), "n": int(r["n_users"])}
        if enr is not None and host in enr.index:
            row["enrichment"] = round(float(enr.loc[host, "enrichment"]), 4)
        rows.append(row)
    return rows


def mine_candidates(
    inc: Incidence,
    g,
    h,
    *,
    lam: float = DEFAULT_LAM,
    gamma: float = 0.0,
    beta: float = 1.0,
    beam_width: int = 30,
    max_hosts: int = 12,
    max_pool: int = 150,
    min_users: int = 10,
    min_child_weight: float = 1.0,
    top_n: int = 10,
    max_jaccard: float = 0.6,
    per_size: int = 2,
    min_set_size: int = 1,
    max_hit_rate: float | None = None,
    pool_frac: float = 0.05,
    fdr: float = 0.01,
    exclude_hosts: Sequence[str] | None = None,
    tag_hosts: Mapping[str, Sequence[str]] | None = None,
    max_heterogeneity: int = 3,
) -> dict:
    """Ledger + pool + enrichment + beam search → ranked candidates with evidence.

    Returns a dict with ``ledger``, ``pool_mask``, ``enrichment`` and
    ``candidates``: beam-search candidates, then up to ``max_heterogeneity``
    sign-conflict sub-groups of existing tags (``tag_hosts`` = tag → hosts),
    then one "enriched set" candidate when the enrichment analysis is
    significant.  Every candidate is anonymous; naming is the namer's job.
    """
    led = residual_ledger(inc, g, h, lam)
    pool = residual_pool(g, pool_frac)
    enr = enrichment(inc, pool, min_support=min_users, fdr=fdr)
    cands = beam_search(inc, g, h, lam=lam, gamma=gamma, beta=beta, beam_width=beam_width,
                        max_hosts=max_hosts, max_pool=max_pool, min_users=min_users,
                        min_child_weight=min_child_weight, top_n=top_n, max_jaccard=max_jaccard,
                        per_size=per_size, min_set_size=min_set_size, max_hit_rate=max_hit_rate,
                        exclude_hosts=exclude_hosts)
    for c in cands:
        c.evidence = host_evidence(inc, g, h, c.hosts, enr)
    sig = enr[enr["significant"]].copy()
    if len(sig):
        led_idx = led.set_index("host")
        sig["G"] = sig["host"].map(led_idx["G"])
        neg = sig[sig["G"] < 0].sort_values("G").head(max_hosts)["host"].tolist()
        pos = sig[sig["G"] > 0].sort_values("G", ascending=False).head(max_hosts)["host"].tolist()
        extra: list[MinedCandidate] = []
        for hosts in (neg, pos):
            if len(hosts) < 2:
                continue
            cand = candidate_from_hosts(inc, sorted(hosts), g, h, lam, gamma, beta, source="enrichment")
            cand.evidence = host_evidence(inc, g, h, cand.hosts, enr)
            if all(_jaccard(inc.hits_for(cand.hosts), inc.hits_for(x.hosts)) <= max_jaccard for x in cands + extra):
                extra.append(cand)
        cands = cands + extra
    if tag_hosts and max_heterogeneity > 0:
        het = heterogeneity_candidates(inc, g, h, tag_hosts, lam=lam, gamma=gamma, beta=beta,
                                       min_users=min_users, min_set_size=min_set_size)
        for cand in het[:max_heterogeneity]:
            cand.evidence = host_evidence(inc, g, h, cand.hosts, enr)
            cands.append(cand)
    return {"ledger": led, "pool_mask": pool, "enrichment": enr, "candidates": cands}


def namer_payload(cand: MinedCandidate, task_id: str, existing_labels: Sequence[dict] | None = None,
                  playbook_rules: Sequence[dict] | None = None, max_hosts: int = 50) -> dict:
    """``agentxgb.namer.input.v1`` payload for one mined subgroup (docs/dsh.md §2.2).

    Only the documented top-level keys are sent.  The residual direction
    (``risk_up`` = the hosts cover under-predicted positives) travels inside
    the evidence rows, which the role treats as data.
    """
    hosts = list(cand.hosts)[:max_hosts]
    keep = set(hosts)
    hint = {"parent_label": cand.parent} if cand.parent else {}
    ev = [{**e, "direction": cand.direction, **hint} for e in cand.evidence if e.get("host") in keep]
    return {
        "schema_version": "agentxgb.namer.input.v1",
        "task_id": task_id,
        "hosts": hosts,
        "evidence": ev,
        "existing_labels": list(existing_labels or []),
        "playbook_rules": list(playbook_rules or []),
        "constraints": {"max_hosts": int(max_hosts)},
    }

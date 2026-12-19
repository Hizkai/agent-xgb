"""Tag taxonomy: representation, matchers, seed taxonomy, edit operators (W3).

Implements method.md §5.2:

* :class:`TagNode` — one tag (stable id, definition version, matcher versions,
  anchors, feature specs, stats ledger, axioms, state, lineage).
* :class:`Edge` — a typed relation between two nodes (``split | derive |
  merge | subsume | replace``) with the round / gain / evidence that produced it.
* :class:`Taxonomy` — the node set + edges + version hash + JSON/YAML
  (de)serialisation, matcher compilation and hit computation.
* :func:`seed_taxonomy` — the hand-written seed layer (DATA_SCHEMA scenario
  text + the TRAIN host inventory; never looks at any flag).
* Edit operators ``Derive / Split / Refine / Merge / Retire`` applied through
  :meth:`Taxonomy.apply`, each returning a new versioned taxonomy.

Matching semantics
------------------
The *judgment unit* is ``(host, path)`` (method §5.2: "重叠度在判定单元
(host + path 模板) 上算").  Matchers are evaluated on the unit table
(:func:`unit_table`) with Python ``re`` semantics and then joined back to
events, so the same matcher gives identical hits at unit level, event level and
user level.  ``matcher_combine: any`` is OR (default), ``all`` is AND — the
latter is what a cross-category host needs (``host_dict`` + ``path_regex``).

No label of any split is ever read here.
"""

from __future__ import annotations

import copy
import fnmatch
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import polars as pl
import yaml

MATCHER_TYPES = ("host_dict", "host_regex", "path_regex", "url_pattern", "llm_judge")
#: matcher types the DSH roles are allowed to emit (docs/dsh.md)
LLM_MATCHER_TYPES = ("host_dict", "host_regex", "path_regex")
AXES = ("topic", "tier", "intent")
PARTITIONS = ("exclusive", "soft")
COMBINES = ("any", "all")
STATES = ("proposed", "shadow", "active", "dormant", "deprecated", "merged", "rejected")
EDGE_TYPES = ("split", "derive", "merge", "subsume", "replace")
FEATURED_STATES = ("active",)

STATS_KEYS = (
    "G_tag", "G_split", "G_ctl", "G_rand", "p_placebo", "owen", "group_perm",
    "cov", "prec", "prec_ci", "psi", "n_events", "n_users", "importance_history",
)

_ID_RE = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z0-9_]+)*$")

#: Compliance blocklist (method §5.9: 敏感类目不入特征).  Screening is a cheap
#: keyword filter on the tag id / name / definition / mechanism; it is
#: deliberately conservative (false positives are safe, false negatives are not).
#: Long, specific keywords match as substrings; short ambiguous ones ("bet",
#: "sex", "drug") only as whole words.
SENSITIVE_KEYWORDS = (
    "health", "medical", "medicine", "pharmacy", "hospital", "disease", "religion", "religious",
    "church", "bible", "faith", "gambling", "casino", "porn", "adult", "dating", "romance",
    "bank", "banking", "finance", "financial", "payment", "wallet", "credit", "loan", "mortgage",
    "insurance", "invest", "brokerage", "payroll",
    "医疗", "健康", "药", "病", "医院", "宗教", "信仰", "教会", "博彩", "赌",
    "成人", "色情", "约会", "婚恋", "银行", "金融", "信贷", "保险", "理财", "投资",
)
SENSITIVE_WORD_PATTERNS = (
    re.compile(r"\bbet(?:s|ting|ted|tor)?\b"),
    re.compile(r"\bsex(?:y|ual|uality)?\b"),
    re.compile(r"\bdrugs?\b"),
)


class TaxonomyError(ValueError):
    """Invalid taxonomy content or operation."""


class MatcherError(TaxonomyError):
    """A matcher cannot be compiled (bad regex, unsupported type, ...)."""


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=_json_default)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (set, frozenset, tuple)):
        return sorted(obj) if isinstance(obj, (set, frozenset)) else list(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")


def sha256_hex(obj: Any, n: int = 16) -> str:
    """Stable short hash of any JSON-serialisable structure."""
    return hashlib.sha256(_canonical_json(obj).encode("utf-8")).hexdigest()[:n]


# --------------------------------------------------------------------------
# schema
# --------------------------------------------------------------------------
@dataclass
class Matcher:
    """One matcher of a tag. ``expr`` is a list for ``host_dict``, else a string."""

    type: str
    expr: list[str] | str
    matcher_v: int = 1
    note: str | None = None

    def __post_init__(self) -> None:
        if self.type not in MATCHER_TYPES:
            raise TaxonomyError(f"unknown matcher type {self.type!r}; expected one of {MATCHER_TYPES}")
        if self.type == "host_dict":
            if isinstance(self.expr, str):
                self.expr = [self.expr]
            if not isinstance(self.expr, (list, tuple)) or not all(isinstance(x, str) for x in self.expr):
                raise TaxonomyError("host_dict expr must be a string or a list of strings")
            self.expr = [normalize_host(x) for x in self.expr]
        else:
            if not isinstance(self.expr, str) or not self.expr:
                raise TaxonomyError(f"{self.type} expr must be a non-empty string")
            if self.type in ("host_regex", "path_regex"):
                try:
                    re.compile(self.expr)
                except re.error as exc:  # pragma: no cover - defensive
                    raise MatcherError(f"invalid regex {self.expr!r}: {exc}") from exc
        if not isinstance(self.matcher_v, int) or self.matcher_v < 1:
            raise TaxonomyError("matcher_v must be a positive int")

    def to_dict(self) -> dict:
        out: dict[str, Any] = {"type": self.type, "expr": list(self.expr) if isinstance(self.expr, list) else self.expr,
                               "matcher_v": self.matcher_v}
        if self.note:
            out["note"] = self.note
        return out

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Matcher":
        return cls(type=str(d["type"]), expr=d["expr"], matcher_v=int(d.get("matcher_v", 1)), note=d.get("note"))


def normalize_host(host: str) -> str:
    """Lowercase, strip a leading ``www.``-free canonical form (hosts are already
    normalised by :mod:`agentxgb.data`; this only guards hand-written dicts)."""
    return str(host).strip().lower().rstrip(".")


def default_stats() -> dict:
    return {k: ([] if k == "importance_history" else None) for k in STATS_KEYS}


def default_anchors() -> dict:
    return {"pos": [], "neg": [], "boundary": []}


def default_axioms() -> dict:
    return {"monotone": 0, "allow_interact": [], "deny_interact": []}


@dataclass
class TagNode:
    """One tag of the taxonomy (method §5.2 schema)."""

    id: str
    name: str
    parent: str | None = None
    axis: str = "topic"
    partition: str = "soft"
    definition: str = ""
    definition_v: int = 1
    matchers: list[Matcher] = field(default_factory=list)
    matcher_combine: str = "any"
    anchors: dict = field(default_factory=default_anchors)
    features: list[dict] = field(default_factory=list)
    stats: dict = field(default_factory=default_stats)
    axioms: dict = field(default_factory=default_axioms)
    state: str = "proposed"
    lineage: dict = field(default_factory=lambda: {"op": "seed", "from_nodes": [], "round": 0, "prompt_hash": None})

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not _ID_RE.match(self.id):
            raise TaxonomyError(f"invalid tag id {self.id!r} (expected lowercase dotted slug)")
        if not isinstance(self.name, str) or not self.name.strip():
            raise TaxonomyError(f"tag {self.id}: name must be a non-empty string")
        if self.axis not in AXES:
            raise TaxonomyError(f"tag {self.id}: axis must be one of {AXES}")
        if self.partition not in PARTITIONS:
            raise TaxonomyError(f"tag {self.id}: partition must be one of {PARTITIONS}")
        if self.matcher_combine not in COMBINES:
            raise TaxonomyError(f"tag {self.id}: matcher_combine must be one of {COMBINES}")
        if self.state not in STATES:
            raise TaxonomyError(f"tag {self.id}: state must be one of {STATES}")
        self.matchers = [m if isinstance(m, Matcher) else Matcher.from_dict(m) for m in self.matchers]
        self.anchors = {k: list(self.anchors.get(k, [])) for k in ("pos", "neg", "boundary")}
        self.features = [dict(f) for f in self.features]
        stats = default_stats()
        stats.update(self.stats or {})
        self.stats = stats
        axioms = default_axioms()
        axioms.update(self.axioms or {})
        self.axioms = axioms
        lineage = {"op": "seed", "from_nodes": [], "round": 0, "prompt_hash": None}
        lineage.update(self.lineage or {})
        self.lineage = lineage

    # -- helpers ---------------------------------------------------------
    @property
    def matcher_v(self) -> int:
        """Version of the matcher set (max of the individual matcher versions)."""
        return max((m.matcher_v for m in self.matchers), default=0)

    @property
    def host_dict(self) -> list[str]:
        out: list[str] = []
        for m in self.matchers:
            if m.type == "host_dict":
                out.extend(m.expr)
        return out

    def is_compilable(self) -> bool:
        """True when every matcher compiles and at least one is non-empty (a tag
        whose only rule is an empty ``host_dict`` has no rule on this inventory)."""
        return (bool(self.matchers) and all(m.type != "llm_judge" for m in self.matchers)
                and any(m.type != "host_dict" or bool(m.expr) for m in self.matchers))

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "parent": self.parent,
            "axis": self.axis,
            "partition": self.partition,
            "definition": self.definition,
            "definition_v": self.definition_v,
            "matchers": [m.to_dict() for m in self.matchers],
            "matcher_combine": self.matcher_combine,
            "anchors": {k: list(v) for k, v in self.anchors.items()},
            "features": [dict(f) for f in self.features],
            "stats": copy.deepcopy(self.stats),
            "axioms": copy.deepcopy(self.axioms),
            "state": self.state,
            "lineage": copy.deepcopy(self.lineage),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "TagNode":
        return cls(
            id=str(d["id"]),
            name=str(d["name"]),
            parent=d.get("parent"),
            axis=str(d.get("axis", "topic")),
            partition=str(d.get("partition", "soft")),
            definition=str(d.get("definition", "")),
            definition_v=int(d.get("definition_v", 1)),
            matchers=[Matcher.from_dict(m) for m in d.get("matchers", [])],
            matcher_combine=str(d.get("matcher_combine", "any")),
            anchors=d.get("anchors") or default_anchors(),
            features=list(d.get("features") or []),
            stats=d.get("stats") or default_stats(),
            axioms=d.get("axioms") or default_axioms(),
            state=str(d.get("state", "proposed")),
            lineage=d.get("lineage") or {},
        )


@dataclass
class Edge:
    """Typed relation between two nodes, with the evidence that created it."""

    src: str | None
    dst: str
    type: str
    partition: str = "soft"
    round: int = 0
    gain: float | None = None
    evidence: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.type not in EDGE_TYPES:
            raise TaxonomyError(f"unknown edge type {self.type!r}; expected one of {EDGE_TYPES}")
        if self.partition not in PARTITIONS:
            raise TaxonomyError(f"edge partition must be one of {PARTITIONS}")

    def to_dict(self) -> dict:
        return {"src": self.src, "dst": self.dst, "type": self.type, "partition": self.partition,
                "round": self.round, "gain": self.gain, "evidence": copy.deepcopy(self.evidence)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Edge":
        return cls(src=d.get("src"), dst=str(d["dst"]), type=str(d["type"]),
                   partition=str(d.get("partition", "soft")), round=int(d.get("round", 0)),
                   gain=d.get("gain"), evidence=dict(d.get("evidence") or {}))


# --------------------------------------------------------------------------
# matcher compilation
# --------------------------------------------------------------------------
def hit_column(tag_id: str) -> str:
    """Name of the boolean hit column for a tag on event / unit frames."""
    return f"hit::{tag_id}"


def _regex_hits(pattern: str, values: Sequence[str], mask: np.ndarray | None = None) -> np.ndarray:
    rx = re.compile(pattern)
    out = np.zeros(len(values), dtype=bool)
    if mask is None:
        idx = range(len(values))
    else:
        idx = np.flatnonzero(mask)
    for i in idx:
        if rx.search(values[i]) is not None:
            out[i] = True
    return out


def _matcher_hits(m: Matcher, hosts: Sequence[str], paths: Sequence[str],
                  mask: np.ndarray | None = None) -> np.ndarray:
    """Boolean hits of one matcher on a unit table (optionally restricted to ``mask``)."""
    n = len(hosts)
    if m.type == "host_dict":
        wanted = np.asarray(sorted(set(m.expr)), dtype=object)
        if mask is None:
            return np.isin(np.asarray(hosts, dtype=object), wanted)
        out = np.zeros(n, dtype=bool)
        out[mask] = np.isin(np.asarray(hosts, dtype=object)[mask], wanted)
        return out
    if m.type == "host_regex":
        return _regex_hits(m.expr, hosts, mask)
    if m.type == "path_regex":
        return _regex_hits(m.expr, paths, mask)
    if m.type == "url_pattern":
        full = [h + p for h, p in zip(hosts, paths)]
        rx = re.compile(fnmatch.translate(m.expr))
        out = np.zeros(n, dtype=bool)
        for i in (range(n) if mask is None else np.flatnonzero(mask)):
            if rx.match(full[i]) is not None:
                out[i] = True
        return out
    raise MatcherError(f"matcher type {m.type!r} cannot be compiled (llm_judge is a placeholder)")


@dataclass(frozen=True)
class CompiledTag:
    """A tag's matchers bound to a (host, path) unit universe."""

    tag_id: str
    combine: str
    matchers: tuple[Matcher, ...]
    compilable: bool = True
    reason: str | None = None

    def match_arrays(self, hosts: Sequence[str], paths: Sequence[str]) -> np.ndarray:
        """Boolean hit vector over the units (Python ``re`` / exact host semantics)."""
        if not self.compilable:
            raise MatcherError(f"tag {self.tag_id} is not compilable: {self.reason}")
        if not self.matchers:
            raise MatcherError(f"tag {self.tag_id} has no matchers")
        n = len(hosts)
        if n == 0:
            return np.zeros(0, dtype=bool)
        if self.combine == "any":
            out = np.zeros(n, dtype=bool)
            for m in self.matchers:
                out |= _matcher_hits(m, hosts, paths)
            return out
        # AND: evaluate the cheap host-level matchers first, then restrict the
        # path-level ones to the surviving units (identical result, less work).
        host_level = [m for m in self.matchers if m.type in ("host_dict", "host_regex")]
        other = [m for m in self.matchers if m.type not in ("host_dict", "host_regex")]
        out = np.ones(n, dtype=bool)
        for m in host_level:
            out &= _matcher_hits(m, hosts, paths)
        for m in other:
            if not out.any():
                break
            out &= _matcher_hits(m, hosts, paths, mask=out)
        return out

    def match_units(self, units: pl.DataFrame) -> np.ndarray:
        return self.match_arrays(units["host"].to_list(), units["path"].to_list())

    def event_expr(self) -> pl.Expr:
        """Polars expression for event-level hits (Rust-regex semantics for regex
        matchers; use :meth:`match_arrays` when Python-regex semantics matter)."""
        if not self.compilable:
            raise MatcherError(f"tag {self.tag_id} is not compilable: {self.reason}")
        if not self.matchers:
            raise MatcherError(f"tag {self.tag_id} has no matchers")

        def one(m: Matcher) -> pl.Expr:
            if m.type == "host_dict":
                return pl.col("host").is_in(list(m.expr))
            if m.type == "host_regex":
                return pl.col("host").str.contains(m.expr)
            if m.type == "path_regex":
                return pl.col("path").str.contains(m.expr)
            if m.type == "url_pattern":
                return pl.concat_str(["host", "path"]).str.contains(fnmatch.translate(m.expr))
            raise MatcherError(f"matcher type {m.type!r} cannot be compiled")

        exprs = [one(m) for m in self.matchers]
        out = exprs[0]
        for e in exprs[1:]:
            out = (out | e) if self.combine == "any" else (out & e)
        return out


def unit_table(events: pl.LazyFrame | pl.DataFrame) -> pl.DataFrame:
    """Judgment-unit table ``(host, path, n_events, n_users)`` of an event frame."""
    lf = events.lazy() if isinstance(events, pl.DataFrame) else events
    return (
        lf.group_by(["host", "path"])
        .agg(pl.len().alias("n_events"), pl.col("sample_id").n_unique().alias("n_users"))
        .sort(["host", "path"])
        .collect()
    )


# --------------------------------------------------------------------------
# taxonomy
# --------------------------------------------------------------------------
@dataclass
class Taxonomy:
    """A versioned set of :class:`TagNode` + :class:`Edge` (method §5.2)."""

    nodes: dict[str, TagNode] = field(default_factory=dict)
    edges: list[Edge] = field(default_factory=list)
    round: int = 0
    meta: dict = field(default_factory=dict)

    # -- construction ----------------------------------------------------
    def add(self, node: TagNode) -> None:
        if node.id in self.nodes:
            raise TaxonomyError(f"duplicate tag id {node.id!r}")
        if node.parent is not None and node.parent not in self.nodes:
            raise TaxonomyError(f"tag {node.id}: parent {node.parent!r} does not exist")
        if node.parent == node.id:
            raise TaxonomyError(f"tag {node.id}: parent must differ from id")
        self.nodes[node.id] = node

    def copy(self) -> "Taxonomy":
        return Taxonomy(nodes={k: copy.deepcopy(v) for k, v in self.nodes.items()},
                        edges=copy.deepcopy(self.edges), round=self.round, meta=copy.deepcopy(self.meta))

    # -- queries ---------------------------------------------------------
    def __contains__(self, tag_id: object) -> bool:
        return tag_id in self.nodes

    def __len__(self) -> int:
        return len(self.nodes)

    def get(self, tag_id: str) -> TagNode:
        try:
            return self.nodes[tag_id]
        except KeyError:
            raise TaxonomyError(f"unknown tag id {tag_id!r}") from None

    def children(self, tag_id: str) -> list[str]:
        return sorted(k for k, n in self.nodes.items() if n.parent == tag_id)

    def roots(self) -> list[str]:
        return sorted(k for k, n in self.nodes.items() if n.parent is None)

    def ancestors(self, tag_id: str) -> list[str]:
        out: list[str] = []
        cur = self.get(tag_id).parent
        while cur is not None:
            if cur in out:
                raise TaxonomyError(f"cycle in taxonomy at {cur!r}")
            out.append(cur)
            cur = self.get(cur).parent
        return out

    def depth(self, tag_id: str) -> int:
        return len(self.ancestors(tag_id))

    def by_state(self, *states: str) -> list[str]:
        return sorted(k for k, n in self.nodes.items() if n.state in states)

    def validate(self) -> None:
        """Structural invariants: parents exist, no cycles, depth ≤ 4, edges refer
        to existing nodes, host dicts do not duplicate a host inside one node."""
        for k, n in self.nodes.items():
            if n.parent is not None and n.parent not in self.nodes:
                raise TaxonomyError(f"tag {k}: missing parent {n.parent!r}")
            if self.depth(k) > 4:
                raise TaxonomyError(f"tag {k}: depth {self.depth(k)} exceeds the max of 4")
            hosts = n.host_dict
            if len(hosts) != len(set(hosts)):
                raise TaxonomyError(f"tag {k}: duplicate host in host_dict")
        for e in self.edges:
            if e.dst not in self.nodes:
                raise TaxonomyError(f"edge → {e.dst!r} refers to an unknown tag")
            if e.src is not None and e.src not in self.nodes:
                raise TaxonomyError(f"edge {e.src!r} → {e.dst!r} refers to an unknown tag")

    def feature_tags(self) -> list[str]:
        """Tags whose features enter the production model: ``active`` leaves with
        compilable matchers (an internal node with active children is not a leaf,
        exactly like an internal node of a tree)."""
        out = []
        for k, n in self.nodes.items():
            if n.state not in FEATURED_STATES or not n.is_compilable():
                continue
            if any(self.nodes[c].state in FEATURED_STATES for c in self.children(k)):
                continue
            out.append(k)
        return sorted(out)

    def select_tags(self, tags: Iterable[str] | None = None, states: Iterable[str] | None = None) -> list[str]:
        if tags is not None:
            ids = list(tags)
            for t in ids:
                self.get(t)
            return ids
        if states is None:
            return sorted(self.nodes)
        return self.by_state(*states)

    # -- versioning ------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "schema": "agentxgb.taxonomy.v1",
            "round": self.round,
            "meta": copy.deepcopy(self.meta),
            "nodes": [self.nodes[k].to_dict() for k in sorted(self.nodes)],
            "edges": [e.to_dict() for e in self.edges],
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Taxonomy":
        tax = cls(round=int(d.get("round", 0)), meta=dict(d.get("meta") or {}))
        for nd in d.get("nodes", []):
            tax.add(TagNode.from_dict(nd))
        tax.edges = [Edge.from_dict(e) for e in d.get("edges", [])]
        tax.validate()
        return tax

    def tags_hash(self) -> str:
        """Hash of the tag set (ids, names, definitions, structure, states)."""
        return sha256_hex([
            {k: v for k, v in self.nodes[k].to_dict().items()
             if k not in ("stats", "anchors", "features", "matchers")}
            for k in sorted(self.nodes)
        ])

    def rules_hash(self) -> str:
        """Hash of the rule set (matchers + combine), kept apart from definitions."""
        return sha256_hex([
            {"id": k, "matchers": [m.to_dict() for m in self.nodes[k].matchers],
             "matcher_combine": self.nodes[k].matcher_combine}
            for k in sorted(self.nodes)
        ])

    @property
    def version(self) -> str:
        """Short hash of tags + rules + edges (the taxonomy's own version)."""
        return sha256_hex({"tags": self.tags_hash(), "rules": self.rules_hash(),
                           "edges": [e.to_dict() for e in self.edges]})

    def joint_version(self, templates: Any = None, as_of: Any = None) -> str:
        """Joint version = tags + rules + feature-template library + training
        as-of fingerprint (method §5.7 "体系版本联合哈希")."""
        return sha256_hex({"tags": self.tags_hash(), "rules": self.rules_hash(),
                           "edges": [e.to_dict() for e in self.edges],
                           "templates": templates, "as_of": as_of})

    # -- serialisation ---------------------------------------------------
    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent, default=_json_default)

    @classmethod
    def from_json(cls, text: str) -> "Taxonomy":
        return cls.from_dict(json.loads(text))

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), allow_unicode=True, sort_keys=False, default_flow_style=False)

    @classmethod
    def from_yaml(cls, text: str) -> "Taxonomy":
        return cls.from_dict(yaml.safe_load(text))

    def save(self, path: str | Path, fmt: str | None = None) -> Path:
        path = Path(path)
        fmt = fmt or ("yaml" if path.suffix.lower() in (".yml", ".yaml") else "json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_yaml() if fmt == "yaml" else self.to_json(), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Taxonomy":
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        return cls.from_yaml(text) if path.suffix.lower() in (".yml", ".yaml") else cls.from_json(text)

    # -- matching --------------------------------------------------------
    def compile(self, tag_id: str) -> CompiledTag:
        node = self.get(tag_id)
        if not node.matchers:
            return CompiledTag(tag_id, node.matcher_combine, (), compilable=False, reason="no matchers")
        if any(m.type == "llm_judge" for m in node.matchers):
            return CompiledTag(tag_id, node.matcher_combine, tuple(node.matchers), compilable=False,
                               reason="llm_judge matcher is a placeholder (needs an external judge)")
        if not any(m.type != "host_dict" or bool(m.expr) for m in node.matchers):
            return CompiledTag(tag_id, node.matcher_combine, tuple(node.matchers), compilable=False,
                               reason="all host_dict matchers are empty")
        return CompiledTag(tag_id, node.matcher_combine, tuple(node.matchers))

    def match_units(self, units: pl.DataFrame, tags: Iterable[str] | None = None,
                    states: Iterable[str] | None = None) -> pl.DataFrame:
        """Add one boolean ``hit::<id>`` column per tag to a unit table."""
        hosts = units["host"].to_list()
        paths = units["path"].to_list()
        out = units
        for tag_id in self.select_tags(tags, states):
            ct = self.compile(tag_id)
            hits = np.zeros(len(hosts), dtype=bool) if not ct.compilable else ct.match_arrays(hosts, paths)
            out = out.with_columns(pl.Series(hit_column(tag_id), hits))
        return out

    def match_events(self, events: pl.LazyFrame | pl.DataFrame, tags: Iterable[str] | None = None,
                     states: Iterable[str] | None = None, units: pl.DataFrame | None = None) -> pl.LazyFrame:
        """Event frame with one boolean ``hit::<id>`` column per tag.

        Matching runs on the unit table and is joined back, so unit / event /
        user level hits are consistent by construction.
        """
        units = unit_table(events) if units is None else units
        uh = self.match_units(units.select("host", "path"), tags, states)
        lf = events.lazy() if isinstance(events, pl.DataFrame) else events
        return lf.join(uh.lazy(), on=["host", "path"], how="left")

    def hit_users(self, events: pl.LazyFrame | pl.DataFrame, tags: Iterable[str] | None = None,
                  states: Iterable[str] | None = None, sample_ids: Sequence[str] | None = None,
                  units: pl.DataFrame | None = None) -> "Any":
        """User-level hit matrix (bool DataFrame, index = sample_id, columns = tag ids)."""
        import pandas as pd

        units = unit_table(events) if units is None else units
        lf = events.lazy() if isinstance(events, pl.DataFrame) else events
        tag_ids = self.select_tags(tags, states)
        if sample_ids is None:
            sample_ids = sorted(lf.select("sample_id").unique().collect()["sample_id"].to_list())
        uh = self.match_units(units.select("host", "path"), tag_ids)
        data: dict[str, np.ndarray] = {}
        for tag_id in tag_ids:
            hu = uh.filter(pl.col(hit_column(tag_id))).select("host", "path")
            if hu.height == 0:
                data[tag_id] = np.zeros(len(sample_ids), dtype=bool)
                continue
            sids = lf.join(hu.lazy(), on=["host", "path"], how="semi").select("sample_id").unique().collect()["sample_id"]
            data[tag_id] = np.isin(np.asarray(sample_ids, dtype=object), sids.to_numpy())
        return pd.DataFrame(data, index=pd.Index(list(sample_ids), name="sample_id"), dtype=bool)

    def overlap(self, events: pl.LazyFrame | pl.DataFrame, a: str, b: str,
                units: pl.DataFrame | None = None) -> dict:
        """Unit-level and user-level overlap of two tags.

        ``overlap_coeff = |A∩B| / min(|A|,|B|)`` is the quantity the
        ``partition: exclusive`` sibling constraint (τ ≤ 0.1) is defined on.
        """
        units = unit_table(events) if units is None else units
        uh = self.match_units(units, [a, b])
        ha = uh[hit_column(a)].to_numpy()
        hb = uh[hit_column(b)].to_numpy()
        wa = units["n_events"].to_numpy().astype(float)
        inter = int((ha & hb).sum())
        ua, ub = int(ha.sum()), int(hb.sum())
        ev_a, ev_b = float(wa[ha].sum()), float(wa[hb].sum())
        ev_i = float(wa[ha & hb].sum())
        return {
            "a": a, "b": b,
            "units_a": ua, "units_b": ub, "units_inter": inter,
            "overlap_coeff": inter / min(ua, ub) if min(ua, ub) else 0.0,
            "jaccard": inter / (ua + ub - inter) if (ua + ub - inter) else 0.0,
            "events_a": ev_a, "events_b": ev_b, "events_inter": ev_i,
            "event_overlap_coeff": ev_i / min(ev_a, ev_b) if min(ev_a, ev_b) else 0.0,
        }

    def coverage(self, events: pl.LazyFrame | pl.DataFrame, tags: Iterable[str] | None = None,
                 states: Iterable[str] | None = ("active",), units: pl.DataFrame | None = None) -> dict:
        """Event / user coverage of a tag set (uncovered = default direction)."""
        units = unit_table(events) if units is None else units
        tag_ids = self.select_tags(tags, states)
        uh = self.match_units(units, tag_ids)
        cols = [hit_column(t) for t in tag_ids]
        if not cols:
            return {"tags": [], "event_coverage": 0.0, "user_coverage": 0.0, "n_events": 0}
        any_hit = uh.select(pl.any_horizontal(cols).alias("h"))
        ev_hit = float(units["n_events"].to_numpy()[any_hit["h"].to_numpy()].sum())
        ev_total = float(units["n_events"].sum())
        hu = uh.filter(pl.any_horizontal(cols)).select("host", "path")
        lf = events.lazy() if isinstance(events, pl.DataFrame) else events
        n_users_hit = lf.join(hu.lazy(), on=["host", "path"], how="semi").select("sample_id").unique().select(pl.len()).collect().item()
        n_users = lf.select("sample_id").unique().select(pl.len()).collect().item()
        return {"tags": tag_ids, "event_coverage": ev_hit / ev_total if ev_total else 0.0,
                "user_coverage": n_users_hit / n_users if n_users else 0.0,
                "n_events": ev_total, "n_users": n_users}

    # -- stats -----------------------------------------------------------
    def update_stats(self, tag_id: str, **stats: Any) -> "Taxonomy":
        tax = self.copy()
        node = tax.get(tag_id)
        for k, v in stats.items():
            if k not in STATS_KEYS:
                raise TaxonomyError(f"unknown stats key {k!r}")
            node.stats[k] = v
        return tax

    def record_importance(self, tag_id: str, round: int, value: float, kind: str = "group_perm") -> "Taxonomy":
        """Append one point to ``stats.importance_history`` (guards attribution drift)."""
        tax = self.copy()
        node = tax.get(tag_id)
        node.stats["importance_history"].append(
            {"round": int(round), "version": self.version, "kind": kind, "value": float(value)})
        return tax

    # -- state / edit operators -----------------------------------------
    def set_state(self, tag_id: str, state: str, round: int | None = None,
                  evidence: dict | None = None) -> "Taxonomy":
        """Transition one node's state (e.g. shadow → active after human sign-off)."""
        if state not in STATES:
            raise TaxonomyError(f"unknown state {state!r}")
        tax = self.copy()
        node = tax.get(tag_id)
        node.state = state
        if round is not None:
            node.lineage["state_round"] = int(round)
            tax.round = max(tax.round, int(round))
        if evidence:
            node.lineage["state_evidence"] = copy.deepcopy(evidence)
        return tax

    def apply(self, op: Any) -> "Taxonomy":
        """Apply one edit operator and return the new version (this object is
        left untouched, so every version stays rollback-able)."""
        return apply_op(self, op)


# --------------------------------------------------------------------------
# edit operators (method §5.4: Split / Derive / Refine / Merge / Retire)
# --------------------------------------------------------------------------
@dataclass
class Derive:
    """Grow a new tag from hosts the residual says are uncovered."""

    node: TagNode
    round: int = 0
    evidence: dict = field(default_factory=dict)
    gain: float | None = None
    state: str = "shadow"


@dataclass
class Split:
    """Split a parent into ``partition: exclusive`` children (parent stays active
    until the children are promoted; its feature group is what the split gain
    must be computed without)."""

    parent: str
    children: list[TagNode]
    round: int = 0
    evidence: dict = field(default_factory=dict)
    gain: float | None = None
    state: str = "shadow"
    coverage: float | None = None


@dataclass
class Refine:
    """New matcher version for an existing tag (matcher changes are feature-space
    changes and are versioned separately from the definition)."""

    node: str
    matchers: list[Matcher]
    round: int = 0
    evidence: dict = field(default_factory=dict)
    matcher_combine: str | None = None
    definition: str | None = None


@dataclass
class Merge:
    """Merge overlapping tags into ``target`` (an existing id or a new node)."""

    sources: list[str]
    target: str | TagNode
    round: int = 0
    evidence: dict = field(default_factory=dict)
    gain: float | None = None


@dataclass
class Retire:
    """Fade a tag out, keeping a tombstone (optionally subsumed into ``into``)."""

    node: str
    reason: str
    round: int = 0
    evidence: dict = field(default_factory=dict)
    into: str | None = None


EDIT_OPS = (Derive, Split, Refine, Merge, Retire)


def apply_op(tax: Taxonomy, op: Any) -> Taxonomy:
    """Return a new :class:`Taxonomy` with ``op`` applied (pure function)."""
    new = tax.copy()
    if isinstance(op, Derive):
        node = copy.deepcopy(op.node)
        if node.id in new.nodes:
            raise TaxonomyError(f"Derive: tag {node.id!r} already exists")
        node.state = op.state
        node.lineage = {"op": "derive", "from_nodes": [node.parent] if node.parent else [],
                        "round": op.round, "prompt_hash": op.evidence.get("prompt_hash")}
        new.add(node)
        new.edges.append(Edge(src=node.parent, dst=node.id, type="derive", partition=node.partition,
                              round=op.round, gain=op.gain, evidence=copy.deepcopy(op.evidence)))
    elif isinstance(op, Split):
        parent = new.get(op.parent)
        if len(op.children) < 2:
            raise TaxonomyError("Split needs at least two children")
        for child in op.children:
            c = copy.deepcopy(child)
            if c.id in new.nodes:
                raise TaxonomyError(f"Split: tag {c.id!r} already exists")
            c.parent = parent.id
            c.axis = parent.axis
            c.partition = "exclusive"
            c.state = op.state
            c.lineage = {"op": "split", "from_nodes": [parent.id], "round": op.round,
                         "prompt_hash": op.evidence.get("prompt_hash")}
            new.add(c)
            ev = dict(op.evidence)
            if op.coverage is not None:
                ev["coverage"] = op.coverage
            new.edges.append(Edge(src=parent.id, dst=c.id, type="split", partition="exclusive",
                                  round=op.round, gain=op.gain, evidence=copy.deepcopy(ev)))
    elif isinstance(op, Refine):
        node = new.get(op.node)
        old_v = node.matcher_v
        ms = [m if isinstance(m, Matcher) else Matcher.from_dict(m) for m in op.matchers]
        for m in ms:
            m.matcher_v = max(m.matcher_v, old_v + 1)
        node.matchers = ms
        if op.matcher_combine is not None:
            if op.matcher_combine not in COMBINES:
                raise TaxonomyError(f"Refine: matcher_combine must be one of {COMBINES}")
            node.matcher_combine = op.matcher_combine
        if op.definition is not None and op.definition != node.definition:
            node.definition = op.definition
            node.definition_v += 1
        node.lineage = {"op": "refine", "from_nodes": [node.id], "round": op.round,
                        "prompt_hash": op.evidence.get("prompt_hash"), "matcher_v": node.matcher_v}
        new.edges.append(Edge(src=node.id, dst=node.id, type="replace", partition=node.partition,
                              round=op.round, gain=None,
                              evidence={**copy.deepcopy(op.evidence), "matcher_v_from": old_v,
                                        "matcher_v_to": node.matcher_v}))
    elif isinstance(op, Merge):
        if len(op.sources) < 2:
            raise TaxonomyError("Merge needs at least two sources")
        for s in op.sources:
            new.get(s)
        if isinstance(op.target, str):
            target_id = op.target
            if target_id not in new.nodes:
                raise TaxonomyError(f"Merge: target {target_id!r} does not exist")
            if target_id not in op.sources:
                raise TaxonomyError("Merge: an existing target must be one of the sources")
        else:
            t = copy.deepcopy(op.target)
            if t.id in new.nodes:
                raise TaxonomyError(f"Merge: tag {t.id!r} already exists")
            t.state = "shadow"
            t.lineage = {"op": "merge", "from_nodes": list(op.sources), "round": op.round,
                         "prompt_hash": op.evidence.get("prompt_hash")}
            new.add(t)
            target_id = t.id
        for s in op.sources:
            if s != target_id:
                new.nodes[s].state = "merged"
                new.nodes[s].lineage["merged_into"] = target_id
                new.edges.append(Edge(src=s, dst=target_id, type="merge",
                                      partition=new.nodes[target_id].partition, round=op.round,
                                      gain=op.gain, evidence=copy.deepcopy(op.evidence)))
    elif isinstance(op, Retire):
        node = new.get(op.node)
        node.state = "deprecated"
        node.lineage = {**node.lineage, "op": "retire", "round": op.round, "retire_reason": op.reason}
        if op.into is not None:
            new.get(op.into)
            new.edges.append(Edge(src=node.id, dst=op.into, type="subsume", partition=node.partition,
                                  round=op.round, gain=None,
                                  evidence={**copy.deepcopy(op.evidence), "reason": op.reason}))
    else:
        raise TaxonomyError(f"unknown edit operator {type(op).__name__}")
    new.round = max(new.round, int(getattr(op, "round", 0)))
    new.validate()
    return new


# --------------------------------------------------------------------------
# compliance screen
# --------------------------------------------------------------------------
def sensitive_screen(*texts: str | None) -> str | None:
    """Return the first sensitive keyword found in the given texts, else ``None``.

    Tags touching sensitive personal information (health, religion, finance,
    dating, gambling, adult) are never featurised (method §5.9).
    """
    blob = " ".join(t for t in texts if t).lower()
    for kw in SENSITIVE_KEYWORDS:
        if kw in blob:
            return kw
    for rx in SENSITIVE_WORD_PATTERNS:
        if rx.search(blob):
            return rx.pattern
    return None


# --------------------------------------------------------------------------
# seed taxonomy
# --------------------------------------------------------------------------
def _m(hosts: Sequence[str], regex: str | None = None, note: str | None = None) -> list[Matcher]:
    out = [Matcher("host_dict", sorted(set(normalize_host(h) for h in hosts)), 1)]
    if regex:
        out.append(Matcher("host_regex", regex, 1, note=note))
    return out


#: L1 topic seeds.  Hosts come from the TRAIN host inventory (467 hosts) and
#: the scenario text in DATA_SCHEMA.md — no flag of any split was consulted.
#: ``partition: soft``: a host may sit in at most two L1 topics.
SEED_TOPICS: dict[str, dict] = {
    # ---- scenario categories (the five CERT r5.2 scenarios) --------------
    "topic.job_career": {
        "name": "求职与职业",
        "definition": "访问求职网站、职业机会列表或求职建议站点（离职前求职行为）。",
        "hosts": ["careerbuilder.com", "indeed.com", "job-hunt.org", "jobhuntersbible.com",
                  "monster.com", "simplyhired.com", "taleo.net"],
        "scenario": "scenario 2: job-search sites before resignation",
    },
    "topic.cloud_storage": {
        "name": "云存储与文件分享",
        "definition": "访问个人云盘、文件分享或文档分享站点（可上传/外发文件的外部存储）。",
        "hosts": ["4shared.com", "dropbox.com", "fileserve.com", "filesonic.com", "filestube.com",
                  "mediafire.com", "megaupload.com", "scribd.com", "slideshare.net", "yousendit.com"],
        "scenario": "scenario 5: upload documents to cloud/file-sharing after layoff",
    },
    "topic.leak_site": {
        "name": "泄密/举报站点",
        "definition": "访问向公众披露内部文件的泄密或举报站点。",
        "hosts": ["wikileaks.org"],
        "regex": r"wikileaks",
        "regex_note": "host keyword: generalises to unseen leak mirrors",
        "scenario": "scenario 1: uploading data to wikileaks.org",
    },
    "topic.webmail": {
        "name": "个人网页邮箱",
        "definition": "访问个人网页邮箱（把文件发到私人信箱的通道；host 级代理，语义有歧义）。",
        "hosts": ["inbox.com", "live.com", "me.com"],
        "scenario": "scenario 4: sending files to a personal mailbox",
    },
    "topic.monitoring_software": {
        "name": "监控/键盘记录软件",
        "definition": "访问键盘记录、员工监控或间谍软件厂商站点（安装监控工具的前兆）。",
        "hosts": ["www.refog.com", "www.relytec.com", "www.softactivity.com", "www.spectorsoft.com"],
        "regex": r"keylogger|webwatcher|spyware",
        "regex_note": "host keyword: generalises to unseen keylogger vendors (cold-start probe)",
        "scenario": "scenario 3: keylogger / employee-monitoring software",
    },
    # ---- general topics --------------------------------------------------
    "topic.news": {
        "name": "新闻资讯",
        "definition": "访问新闻机构、报纸杂志或时政新闻聚合站点。",
        "hosts": ["abcnews.go.com", "ajc.com", "ap.org", "bbc.co.uk", "boston.com", "buzzfeed.com",
                  "cbslocal.com", "cbsnews.com", "chicagotribune.com", "cnn.com", "dailymail.co.uk",
                  "drudgereport.com", "examiner.com", "foxnews.com", "guardian.co.uk", "huffingtonpost.com",
                  "ibtimes.com", "indiatimes.com", "latimes.com", "newsmax.com", "npr.org", "nydailynews.com",
                  "nymag.com", "nypost.com", "nytimes.com", "paper.li", "patch.com", "politico.com",
                  "realclearpolitics.com", "reuters.com", "sfgate.com", "slate.com", "telegraph.co.uk",
                  "theblaze.com", "thedailybeast.com", "time.com", "topix.com", "usatoday.com",
                  "washingtonpost.com"],
    },
    "topic.sports": {
        "name": "体育",
        "definition": "访问体育赛事、球队或体育资讯站点。",
        "hosts": ["bleacherreport.com", "cbssports.com", "espn.go.com", "foxsports.com", "mlb.com",
                  "nbcsports.com", "nfl.com", "nhl.com", "rivals.com", "rotoworld.com", "scout.com",
                  "thepostgame.com"],
    },
    "topic.entertainment": {
        "name": "影音娱乐",
        "definition": "访问影视、音乐、视频、明星八卦或演出票务站点。",
        "hosts": ["abc.go.com", "aoltv.com", "break.com", "cbs.com", "comedycentral.com", "dailymotion.com",
                  "directv.com", "discovery.com", "disney.go.com", "egotastic.com",
                  "eonline.com", "eventbrite.com", "evite.com", "ew.com", "fandango.com", "gawker.com",
                  "go.com", "gotjumped.com", "hollywoodreporter.com", "hulu.com", "imdb.com", "justin.tv", "last.fm",
                  "mediatakeout.com", "metacafe.com", "mtv.com", "nbc.com", "netflix.com", "pandora.com",
                  "pbskids.org", "pch.com", "people.com", "perezhilton.com", "quickmeme.com", "redbox.com",
                  "rottentomatoes.com", "sidereel.com", "soundcloud.com", "stubhub.com",
                  "thechive.com", "ticketmaster.com", "tmz.com", "tudou.com", "tvguide.com", "usmagazine.com",
                  "vimeo.com", "wikia.com", "worldstarhiphop.com", "youtube.com", "zap2it.com", "zimbio.com"],
    },
    "topic.social": {
        "name": "社交网络与博客",
        "definition": "访问社交网络、微博客、博客平台或社交分享组件。",
        "hosts": ["bitly.com", "blogspot.com", "bp.blogspot.com", "cafemom.com", "digg.com", "facebook.com",
                  "fbcdn.net", "fubar.com", "hootsuite.com", "instagr.am", "klout.com", "linkedin.com", "livejournal.com",
                  "media.tumblr.com", "meetup.com", "myspace.com", "networkedblogs.com", "ning.com",
                  "pinterest.com", "posterous.com", "reddit.com", "stumbleupon.com", "t.co", "tagged.com",
                  "tumblr.com", "twimg.com", "twitter.com", "typepad.com"],
    },
    "topic.shopping": {
        "name": "综合与垂直电商",
        "definition": "访问综合电商、百货、品牌官网或办公/家居用品零售站点。",
        "hosts": ["alibaba.com", "amazon.com", "barnesandnoble.com", "bedbathandbeyond.com",
                  "bestbuy.com", "bhphotovideo.com", "buy.com", "buycostumes.com", "cafepress.com",
                  "costco.com", "dell.com", "ebay.com", "etsy.com", "gamestop.com", "gap.com", "gilt.com",
                  "homedepot.com", "ikea.com", "jcpenney.com", "kmart.com", "kohls.com", "lowes.com",
                  "macys.com", "newegg.com", "nordstrom.com", "officedepot.com", "overstock.com", "qvc.com",
                  "sears.com", "staples.com", "target.com", "tigerdirect.com", "toysrus.com",
                  "victoriassecret.com", "vistaprint.com", "walmart.com", "woot.com", "zappos.com", "zazzle.com"],
    },
    "topic.deals_coupons": {
        "name": "优惠与比价",
        "definition": "访问优惠券、返利、团购或比价站点。",
        "hosts": ["1saleaday.com", "bizrate.com", "coupons.com", "eversave.com", "fatwallet.com", "groupon.com",
                  "livingrichwithcoupons.com", "livingsocial.com", "nextag.com", "retailmenot.com",
                  "shopathome.com", "shoplocal.com", "slickdeals.net", "swagbucks.com"],
    },
    "topic.search_portal": {
        "name": "搜索与门户",
        "definition": "访问通用搜索引擎或综合门户站点。",
        "hosts": ["aol.com", "ask.com", "baidu.com", "bing.com", "google.com", "googleusercontent.com",
                  "msn.com", "mywebsearch.com", "qq.com", "results-page.net", "searchqu.com", "sina.com.cn",
                  "yahoo.com"],
    },
    "topic.tech": {
        "name": "科技与软件",
        "definition": "访问科技媒体、软件下载、开发者社区或软硬件厂商站点（含云基础设施）。",
        "hosts": ["adobe.com", "amazonaws.com", "apple.com", "avg.com", "cnet.com", "download.com",
                  "engadget.com", "gizmodo.com", "hp.com", "ilivid.com", "lifehacker.com", "macrumors.com",
                  "mashable.com", "microsoft.com", "mozilla.org", "pcmag.com", "pcworld.com", "php.net",
                  "sourceforge.net", "stackoverflow.com", "techcrunch.com", "wired.com"],
    },
    "topic.business": {
        "name": "商业与营销",
        "definition": "访问商业财经媒体、企业服务、在线营销/SEO、自由职业或远程协作站点。",
        "hosts": ["aweber.com", "basecamphq.com", "bizjournals.com", "blackhatworld.com", "bloomberg.com",
                  "businessinsider.com", "businessweek.com", "citrixonline.com", "cnbc.com", "constantcontact.com",
                  "custhelp.com", "digitalpoint.com", "elance.com", "ezinearticles.com", "fiverr.com",
                  "flippa.com", "forbes.com", "force.com", "freelancer.com", "getresponse.com", "gotomeeting.com",
                  "hubpages.com", "hubspot.com", "icontact.com", "infusionsoft.com", "intuit.com",
                  "list-manage.com", "logmein.com", "mailchimp.com", "marketwatch.com", "odesk.com",
                  "salesforce.com", "seobook.com", "seomoz.org", "seekingalpha.com", "sitesell.com", "squidoo.com",
                  "surveymonkey.com", "warriorforum.com", "warriorplus.com", "wsj.com", "zendesk.com"],
    },
    "topic.adtech": {
        "name": "广告联盟与追踪",
        "definition": "访问广告网络、联盟营销、内容推荐或流量统计站点。",
        "hosts": ["addthis.com", "barefruit.co.uk", "cj.com", "clickbank.com", "clickbank.net",
                  "compete.com", "conduit.com", "doubleclick.com", "feedburner.com", "icio.us",
                  "linksynergy.com", "linkwithin.com", "megaclick.com", "mgid.com", "outbrain.com",
                  "shareasale.com", "statcounter.com", "tribalfusion.com"],
    },
    "topic.hosting_webdev": {
        "name": "建站与主机域名",
        "definition": "访问域名注册、虚拟主机、建站平台或 Web 开发资源站点。",
        "hosts": ["1and1.com", "bluehost.com", "domaintools.com", "files.wordpress.com", "godaddy.com", "hostgator.com",
                  "joomla.org", "networksolutions.com", "secureserver.net", "themeforest.net", "weebly.com",
                  "webs.com", "wordpress.com", "wordpress.org"],
    },
    "topic.photo_media": {
        "name": "图片与设计素材",
        "definition": "访问图片分享、素材库、照片冲印或在线修图站点。",
        "hosts": ["deviantart.com", "flickr.com", "imageshack.us", "imgur.com", "istockphoto.com",
                  "lockerz.com", "photobucket.com", "picnik.com", "shutterfly.com", "shutterstock.com",
                  "twitpic.com", "yfrog.com"],
    },
    "topic.gaming": {
        "name": "游戏",
        "definition": "访问游戏资讯、在线游戏或游戏社区站点。",
        "hosts": ["battle.net", "cracked.com", "gamespot.com", "ign.com", "pogo.com"],
    },
    "topic.travel": {
        "name": "旅行出行",
        "definition": "访问机票酒店预订、旅行攻略或航空公司站点。",
        "hosts": ["aa.com", "delta.com", "expedia.com", "hilton.com", "hotels.com", "hotwire.com",
                  "jetblue.com", "kayak.com", "marriott.com", "orbitz.com", "priceline.com", "southwest.com",
                  "travelocity.com", "tripadvisor.com", "united.com"],
    },
    "topic.realestate": {
        "name": "房产",
        "definition": "访问房产买卖、租赁或房价信息站点。",
        "hosts": ["realtor.com", "redfin.com", "trulia.com", "zillow.com"],
    },
    "topic.auto": {
        "name": "汽车",
        "definition": "访问汽车交易、车型评测或汽车资讯站点。",
        "hosts": ["autotrader.com", "cars.com", "edmunds.com", "kbb.com"],
    },
    "topic.food_dining": {
        "name": "餐饮与食谱",
        "definition": "访问食谱、烹饪或餐厅点评站点。",
        "hosts": ["allrecipes.com", "foodnetwork.com", "urbanspoon.com"],
    },
    "topic.local_directory": {
        "name": "本地生活与分类信息",
        "definition": "访问黄页、本地商家目录、地图或分类信息站点。",
        "hosts": ["backpage.com", "bbb.org", "citysearch.com", "craigslist.org", "ksl.com", "local.com",
                  "manta.com", "mapquest.com", "merchantcircle.com", "superpages.com", "whitepages.com",
                  "yellowpages.com", "yelp.com"],
    },
    "topic.shipping": {
        "name": "快递物流",
        "definition": "访问快递、邮政或物流服务商站点。",
        "hosts": ["fedex.com", "ups.com", "usps.com"],
    },
    "topic.telecom": {
        "name": "通信与网络接入",
        "definition": "访问电信运营商、宽带接入或网络电话站点。",
        "hosts": ["att.com", "centurylink.com", "charter.net", "comcast.com", "comcast.net", "cox.com",
                  "cox.net", "earthlink.net", "opendns.com", "optimum.net", "rr.com", "skype.com",
                  "sprint.com", "t-mobile.com", "verizon.com", "verizonwireless.com"],
    },
    "topic.reference_education": {
        "name": "参考与教育",
        "definition": "访问百科、词典、问答、教程、天气或人口/家谱查询站点。",
        "hosts": ["about.com", "accuweather.com", "ancestry.com", "answers.com", "archive.org",
                  "blackboard.com", "city-data.com", "ehow.com", "goodreads.com", "howstuffworks.com",
                  "legacy.com", "m-w.com", "mylife.com", "reference.com", "thefreedictionary.com",
                  "timeanddate.com", "urbandictionary.com", "w3schools.com", "weather.com", "wikihow.com",
                  "wikimedia.org", "wikipedia.org", "wunderground.com"],
    },
    "topic.government": {
        "name": "政府与公共机构",
        "definition": "访问政府机关、公共气象或公共科研机构站点。",
        "hosts": ["ca.gov", "irs.gov", "nasa.gov", "noaa.gov", "weather.gov"],
    },
    "topic.employer_defense": {
        "name": "雇主与国防承包商站点",
        "definition": "访问雇主自身或同行业国防承包商的公司站点（企业内网/招聘/资讯）。",
        "hosts": ["boeing.com", "harris.com", "lockheedmartin.com", "northropgrumman.com", "raytheon.com"],
    },
    "topic.torrent": {
        "name": "BT 与资源下载站",
        "definition": "访问 BitTorrent 索引或资源下载站点（与「云存储上传」不同的另一类外发/下载通道）。",
        "hosts": ["btjunkie.org", "demonoid.me", "kat.ph", "thepiratebay.org", "torrentz.eu"],
    },
}

#: Sensitive categories (method §5.9 / PIPL §28-32): declared for completeness but
#: NOT part of the default seed; only ``seed_taxonomy(include_sensitive=True)``
#: (an explicitly authorised analysis) adds them.
SENSITIVE_TOPICS: dict[str, dict] = {
    "topic.finance": {
        "name": "银行与支付",
        "definition": "访问银行、信用卡、支付或投资账户站点（敏感：金融账户）。",
        "hosts": ["accountonline.com", "americanexpress.com", "authorize.net", "bankofamerica.com",
                  "bankrate.com", "capitalone.com", "chase.com", "citi.com", "citibank.com",
                  "discovercard.com", "fidelity.com", "ingdirect.com", "mcssl.com", "netteller.com",
                  "paypal.com", "pnc.com", "td.com", "usaa.com", "usbank.com", "wellsfargo.com"],
    },
    "topic.health": {
        "name": "医疗健康",
        "definition": "访问医疗、药品、健康或健身站点（敏感：医疗健康）。",
        "hosts": ["babycenter.com", "bodybuilding.com", "cvs.com", "livestrong.com", "mayoclinic.com",
                  "nih.gov", "optmd.com", "walgreens.com", "webmd.com", "weightwatchers.com"],
    },
    "topic.dating": {
        "name": "婚恋交友",
        "definition": "访问婚恋或交友站点（敏感：个人私密关系）。",
        "hosts": ["eharmony.com", "match.com", "okcupid.com", "pof.com"],
    },
    "topic.religion": {
        "name": "宗教",
        "definition": "访问宗教内容站点（敏感：宗教信仰）。",
        "hosts": ["biblegateway.com", "lds.org"],
    },
}

#: Path-level intent seeds.  CERT r5.2 paths are synthetic wiki-like titles
#: ("/<Title>/<word>/<token><digits>.<ext>"), so generic intent rules
#: (search / download / login / upload) are NOT learnable from them.  The one
#: intent pattern that is present is a job-board page whose path token is the
#: ROT13 of "JobHunter" ("WboUhagvat"), appearing both on job boards and on
#: employer / defence-contractor sites — a path-level signal a host-level tag
#: cannot express.  Discovered from the TRAIN path-template inventory only.
SEED_INTENTS: dict[str, dict] = {
    "intent.job_hunt": {
        "name": "求职意图（路径级）",
        "definition": "访问路径为 /WboUhagvat<digits>.<ext>（ROT13 'JobHunter'）或 /hotjobs|jobs/WboUhagvat… 的页面："
                      "雇主站点内网/外网招聘页与招聘站的职位页，体现求职意图（与 host 无关）。",
        "path_regex": [r"^/WboUhagvat\d+\.(?:html?|aspx?|jsp|php)$",
                       r"^/(?:hotjobs|jobs)/WboUhagvat\d+\.(?:html?|aspx?|jsp|php)$"],
    },
}

#: Example ``shadow`` children (not featurised) showing a 3-level structure and
#: the ``partition: exclusive`` sibling contract under an active parent.
SEED_SHADOW_SPLITS: dict[str, list[dict]] = {
    "topic.cloud_storage": [
        {"id": "topic.cloud_storage.cloud_drive", "name": "个人云盘",
         "definition": "访问同步式个人云盘站点。", "hosts": ["dropbox.com"]},
        {"id": "topic.cloud_storage.file_sharing", "name": "文件分享站",
         "definition": "访问匿名文件上传/分享站点。",
         "hosts": ["4shared.com", "fileserve.com", "filesonic.com", "filestube.com", "mediafire.com",
                   "megaupload.com", "yousendit.com"]},
        {"id": "topic.cloud_storage.doc_sharing", "name": "文档分享站",
         "definition": "访问在线文档/幻灯片分享站点。", "hosts": ["scribd.com", "slideshare.net"]},
    ],
}

#: Mapping from W1's B1 seed categories to the seed tags that cover them
#: (B1 = B0 + these five host rules; the seed taxonomy is its semantic superset).
B1_EQUIVALENT_TAGS = {
    "job_search": "topic.job_career",
    "cloud_upload": "topic.cloud_storage",
    "leak_site": "topic.leak_site",
    "webmail": "topic.webmail",
    "keylogger_monitor": "topic.monitoring_software",
}


def seed_taxonomy(restrict_to_hosts: Sequence[str] | None = None, include_sensitive: bool = False) -> Taxonomy:
    """Build the seed taxonomy (round 0, all seeds ``active``).

    Parameters
    ----------
    restrict_to_hosts:
        Optional host inventory (use the TRAIN host list).  ``host_dict``
        entries outside the inventory are dropped, so the rule dictionaries are
        fitted on train only; regex matchers are unaffected.
    include_sensitive:
        Add the sensitive categories (finance / health / dating / religion).
        Off by default: they are never featurised without separate authorisation.
    """
    allowed = None if restrict_to_hosts is None else {normalize_host(h) for h in restrict_to_hosts}
    tax = Taxonomy(round=0, meta={
        "source": "DATA_SCHEMA.md scenario text + train host/path inventory; no flag of any split was read",
        "seed": True,
        "include_sensitive": include_sensitive,
    })
    topics = dict(SEED_TOPICS)
    if include_sensitive:
        topics.update(SENSITIVE_TOPICS)
    for tag_id, spec in topics.items():
        hosts = [h for h in spec["hosts"] if allowed is None or normalize_host(h) in allowed]
        matchers = _m(hosts, spec.get("regex"), spec.get("regex_note"))
        node = TagNode(
            id=tag_id, name=spec["name"], parent=None, axis="topic", partition="soft",
            definition=spec["definition"], matchers=matchers, matcher_combine="any",
            anchors={"pos": hosts[:5], "neg": [], "boundary": []},
            state="active",
            lineage={"op": "seed", "from_nodes": [], "round": 0, "prompt_hash": None,
                     "scenario": spec.get("scenario")},
        )
        tax.add(node)
    for tag_id, spec in SEED_INTENTS.items():
        tax.add(TagNode(
            id=tag_id, name=spec["name"], parent=None, axis="intent", partition="exclusive",
            definition=spec["definition"],
            matchers=[Matcher("path_regex", rx, 1) for rx in spec["path_regex"]],
            matcher_combine="any",
            anchors={"pos": ["/WboUhagvat1234567890.html"], "neg": ["/Some_Title/word/abc123.html"], "boundary": []},
            state="active",
            lineage={"op": "seed", "from_nodes": [], "round": 0, "prompt_hash": None,
                     "source": "train path-template inventory"},
        ))
    for parent_id, children in SEED_SHADOW_SPLITS.items():
        parent = tax.get(parent_id)
        for spec in children:
            hosts = [h for h in spec["hosts"] if allowed is None or normalize_host(h) in allowed]
            child = TagNode(
                id=spec["id"], name=spec["name"], parent=parent.id, axis=parent.axis,
                partition="exclusive", definition=spec["definition"],
                matchers=_m(hosts), matcher_combine="any",
                anchors={"pos": hosts[:5], "neg": [], "boundary": []},
                state="shadow",
                lineage={"op": "seed_example_split", "from_nodes": [parent.id], "round": 0, "prompt_hash": None},
            )
            tax.add(child)
            tax.edges.append(Edge(src=parent.id, dst=child.id, type="split", partition="exclusive", round=0,
                                  gain=None, evidence={"note": "illustrative shadow split, not evaluated"}))
    tax.validate()
    return tax


def seed_host_assignment(tax: Taxonomy | None = None) -> dict[str, list[str]]:
    """``host -> [tag ids]`` for the seed layer (host_dict entries only)."""
    tax = seed_taxonomy() if tax is None else tax
    out: dict[str, list[str]] = {}
    for k, n in tax.nodes.items():
        for h in n.host_dict:
            out.setdefault(h, []).append(k)
    return out


def slugify(text: str, fallback: str = "tag") -> str:
    """ASCII slug for a tag id fragment (Chinese names fall back to ``fallback``)."""
    slug = re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")
    slug = re.sub(r"_+", "_", slug)
    return slug[:40] or fallback

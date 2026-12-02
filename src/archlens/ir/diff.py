"""Structural diff of two IRs (used by ``archlens ci-diff``).

Nodes are matched by id (module paths are stable across commits). Lint findings are matched on
(code, node, file, message with numbers masked) so that a finding which merely moved a few lines
is not reported as resolved-and-new.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from archlens.ir.schema import ArchIR, Diagnostic, Node

STRUCTURAL = ("module", "container", "param")
BYTES_PER_PARAM_TRAIN = 16  # fp32 weight + grad + Adam m, v
LINT_SEVERITIES = ("error", "warning")


@dataclass
class ParamChange:
    node_id: str
    param: str
    before: Any
    after: Any
    ref: str | None = None  # where the new value comes from (file:line)
    uses: int = 1  # layers sharing this one edit (e.g. a config value used by every block)


@dataclass
class IRDiff:
    added: list[Node] = field(default_factory=list)
    removed: list[Node] = field(default_factory=list)
    retyped: list[tuple[str, str, str]] = field(default_factory=list)  # id, class before, class after
    repeats: list[tuple[str, int, int]] = field(default_factory=list)
    params: list[ParamChange] = field(default_factory=list)
    lints_new: list[Diagnostic] = field(default_factory=list)
    lints_resolved: list[Diagnostic] = field(default_factory=list)
    totals: dict[str, tuple[Any, Any]] = field(default_factory=dict)

    @property
    def empty(self) -> bool:
        changed_totals = any(a != b for a, b in self.totals.values())
        return not (self.added or self.removed or self.retyped or self.repeats or self.params or self.lints_new
                    or self.lints_resolved or changed_totals)

    def changed_node_ids(self) -> set[str]:
        return {c.node_id for c in self.params} | {r[0] for r in self.repeats} | {r[0] for r in self.retyped}


def _value(v: Any) -> str:
    return json.dumps(v, sort_keys=True, default=str)


def _lint_key(d: Diagnostic) -> tuple[str, str | None, str | None, str]:
    return d.code, d.node_id, d.file, re.sub(r"\d+", "#", d.message)


def total_params(ir: ArchIR) -> int | None:
    if ir.model_meta and ir.model_meta.total_params is not None:
        return ir.model_meta.total_params
    return None


def training_vram(ir: ArchIR) -> int | None:
    """Rough training memory: params x 16 B (+ traced activations when Tier 2 ran)."""
    p = total_params(ir)
    if p is None:
        return None
    parents = {n.parent_group_id for n in ir.nodes if n.parent_group_id}
    acts = sum((n.tier2_metrics.activation_bytes_fp16 or 0) * n.repeat_count for n in ir.nodes
               if n.tier2_metrics and n.kind == "module" and n.id not in parents)
    return p * BYTES_PER_PARAM_TRAIN + acts


def lints(ir: ArchIR) -> list[Diagnostic]:
    return [d for d in ir.diagnostics if d.severity in LINT_SEVERITIES and d.category not in ("env",)]


def diff_ir(a: ArchIR, b: ArchIR) -> IRDiff:
    na = {n.id: n for n in a.nodes if n.kind in STRUCTURAL}
    nb = {n.id: n for n in b.nodes if n.kind in STRUCTURAL}
    d = IRDiff()
    d.added = [nb[i] for i in sorted(set(nb) - set(na))]
    d.removed = [na[i] for i in sorted(set(na) - set(nb))]
    for i in sorted(set(na) & set(nb)):
        x, y = na[i], nb[i]
        if (x.class_ref or x.op_type) != (y.class_ref or y.op_type):
            d.retyped.append((i, x.class_ref or x.op_type, y.class_ref or y.op_type))
            continue
        if x.repeat_count != y.repeat_count:
            d.repeats.append((i, x.repeat_count, y.repeat_count))
        for k in sorted(set(x.params_spec) | set(y.params_spec)):
            pa, pb = x.params_spec.get(k), y.params_spec.get(k)
            va, vb = (pa.value if pa else None), (pb.value if pb else None)
            if _value(va) != _value(vb):
                d.params.append(ParamChange(i, k, va, vb, pb.ref if pb else None))
    # a block repeated x4 -> x6 changes every layer inside it the same way: keep the outermost
    rep = {i: (a_, b_) for i, a_, b_ in d.repeats}
    d.repeats = [(i, a_, b_) for i, a_, b_ in d.repeats
                 if not any(i.startswith(p + ".") and rep[p][1] * a_ == rep[p][0] * b_ for p in rep if p != i)]
    # one edit to a shared value (config key, default arg) appears on every layer that uses it:
    # report it once, on the outermost layer, with a use count
    groups: dict[tuple[str, str, str, str | None], list[ParamChange]] = {}
    for c in d.params:
        groups.setdefault((c.param.rsplit(".", 1)[-1], _value(c.before), _value(c.after), c.ref), []).append(c)
    d.params = []
    for (_, _, _, ref), cs in groups.items():
        cs.sort(key=lambda c: (c.node_id.count("."), c.node_id))
        if ref is None:
            d.params += cs
        else:
            cs[0].uses = len(cs)
            d.params.append(cs[0])
    d.params.sort(key=lambda c: (c.node_id, c.param))
    la, lb = {_lint_key(x): x for x in lints(a)}, {_lint_key(x): x for x in lints(b)}
    d.lints_new = [lb[k] for k in sorted(set(lb) - set(la), key=str)]
    d.lints_resolved = [la[k] for k in sorted(set(la) - set(lb), key=str)]
    d.totals = {
        "params": (total_params(a), total_params(b)),
        "vram": (training_vram(a), training_vram(b)),
        "flops": (a.model_meta.total_flops if a.model_meta else None, b.model_meta.total_flops if b.model_meta else None),
        "modules": (sum(1 for n in na.values() if n.kind == "module"), sum(1 for n in nb.values() if n.kind == "module")),
        "lints": (len(lints(a)), len(lints(b))),
    }
    return d

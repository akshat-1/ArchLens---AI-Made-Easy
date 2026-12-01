"""IR -> figure graph at a chosen abstraction level.

Levels:
  * ``macro``  — every top-most custom module collapses to one box; repeated blocks become a
                 single ``×N`` box (optionally with a zoom callout expanding one instance).
  * ``module`` — top-level modules are opened, their sub-modules stay collapsed; repeated blocks
                 are drawn inside a framed ``×N`` container.
  * ``op``     — everything expanded down to layers and forward ops.
Containers (Sequential/ModuleList) are always transparent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from archlens.ir.schema import ArchIR, Node

Level = Literal["macro", "module", "op"]
DEFAULT_CLUTTER = frozenset({"Dropout", "Identity", "Contiguous", "Reshape"})
MERGE_SYMBOLS = {"Add": "+", "Mul": "×", "Concat": "C", "Sub": "−", "Div": "÷"}


@dataclass
class FNode:
    id: str
    label: str
    op_type: str
    kind: Literal["block", "merge", "io", "param", "op"]
    repeat: int = 1
    params: int | None = None
    ir_id: str | None = None


@dataclass
class FEdge:
    src: str
    tgt: str
    kind: Literal["data", "skip"] = "data"
    label: str | None = None


@dataclass
class Frame:
    id: str
    label: str
    members: list[str]
    repeat: int


@dataclass
class FigureGraph:
    nodes: dict[str, FNode] = field(default_factory=dict)
    edges: list[FEdge] = field(default_factory=list)
    frames: list[Frame] = field(default_factory=list)
    zoom: FigureGraph | None = None
    zoom_of: str | None = None


@dataclass
class FigureOptions:
    level: Level = "macro"
    hide_types: frozenset[str] = DEFAULT_CLUTTER
    hidden_ids: frozenset[str] = frozenset()
    labels: dict[str, str] = field(default_factory=dict)
    show_shapes: bool = False
    zoom: str | None = None  # node id to expand in a callout ("auto" = first repeated block)


class _Tree:
    def __init__(self, ir: ArchIR):
        self.by_id: dict[str, Node] = {n.id: n for n in ir.nodes}
        self.children: dict[str | None, list[str]] = {}
        for n in ir.nodes:
            self.children.setdefault(n.parent_group_id, []).append(n.id)

    def is_group(self, nid: str) -> bool:
        return bool(self.children.get(nid))

    def is_custom(self, nid: str) -> bool:
        n = self.by_id[nid]
        return n.kind == "module" and self.is_group(nid)

    def ancestors(self, nid: str) -> list[str]:
        """Root-first list of ancestors (excluding nid)."""
        out: list[str] = []
        cur = self.by_id[nid].parent_group_id
        seen: set[str] = set()
        while cur is not None and cur in self.by_id and cur not in seen:
            seen.add(cur)
            out.append(cur)
            cur = self.by_id[cur].parent_group_id
        return list(reversed(out))

    def descendants(self, nid: str) -> list[str]:
        out: list[str] = []
        stack = list(self.children.get(nid, []))
        while stack:
            c = stack.pop()
            out.append(c)
            stack.extend(self.children.get(c, []))
        return out

    def is_repeat_root(self, nid: str) -> bool:
        n = self.by_id[nid]
        if n.repeat_count <= 1:
            return False
        p = self.by_id.get(n.parent_group_id or "")
        return p is None or p.repeat_count < n.repeat_count

    def repeat_factor(self, nid: str) -> int:
        n = self.by_id[nid]
        p = self.by_id.get(n.parent_group_id or "")
        return max(1, n.repeat_count // max(1, p.repeat_count if p else 1))


def _kind(n: Node, collapsed: bool) -> str:
    if collapsed:
        return "block"
    if n.kind in ("input", "output"):
        return "io"
    if n.kind == "param":
        return "param"
    if n.kind == "op":
        return "merge" if n.op_type in MERGE_SYMBOLS else "op"
    return "block"


def _label(n: Node, opts: FigureOptions, kind: str) -> str:
    if n.id in opts.labels:
        return opts.labels[n.id]
    if kind == "merge":
        return MERGE_SYMBOLS.get(n.op_type, n.label)
    if n.kind == "input":
        return n.label
    if n.kind == "output":
        return "Output"
    return n.label


def _shape_label(shape: list | None) -> str | None:
    if not shape:
        return None
    return "×".join(str(s) for s in shape)


def build_figure(ir: ArchIR, opts: FigureOptions | None = None) -> FigureGraph:
    opts = opts or FigureOptions()
    tree = _Tree(ir)
    fig = _build(ir, tree, opts, scope=None, level=opts.level)
    if opts.level == "macro" and opts.zoom:
        target = opts.zoom
        if target == "auto":
            target = _auto_zoom(fig, tree)
        if target and target in fig.nodes and tree.is_group(target):
            fig.zoom = _build(ir, tree, opts, scope=target, level="macro")
            fig.zoom_of = target
    return fig


def _build(ir: ArchIR, tree: _Tree, opts: FigureOptions, scope: str | None, level: Level) -> FigureGraph:
    in_scope: set[str] | None = set(tree.descendants(scope)) if scope else None

    def collapses(gid: str) -> bool:
        if level == "op" or not tree.is_custom(gid):
            return False
        # custom-module depth relative to the scope (whole model, or the zoomed block)
        depth = len([a for a in tree.ancestors(gid) if tree.is_custom(a) and (in_scope is None or a in in_scope)])
        return depth >= (0 if level == "macro" else 1)

    rep_cache: dict[str, str | None] = {}

    def rep(nid: str) -> str | None:
        if nid in rep_cache:
            return rep_cache[nid]
        out: str | None = None
        if in_scope is None or nid in in_scope:
            chain = [a for a in tree.ancestors(nid) if in_scope is None or a in in_scope] + [nid]
            for a in chain:
                if collapses(a):
                    out = a
                    break
            else:
                out = None if tree.is_group(nid) else nid
        rep_cache[nid] = out
        return out

    fig = FigureGraph()
    for n in ir.nodes:
        r = rep(n.id)
        if r is None or r != n.id or r in fig.nodes:
            continue
        collapsed = tree.is_group(r)
        kind = _kind(n, collapsed)
        repeat = tree.repeat_factor(r) if tree.is_repeat_root(r) else 1
        fig.nodes[r] = FNode(
            id=r, label=_label(n, opts, kind), op_type=n.op_type, kind=kind,  # type: ignore[arg-type]
            repeat=repeat, params=n.static_param_count, ir_id=n.id,
        )

    edge_map: dict[tuple[str, str], FEdge] = {}
    stubs = 0
    stub_ids: dict[str, str] = {}
    for e in ir.edges:
        s, t = rep(e.source), rep(e.target)
        if scope is not None:
            if s is None and t is not None and e.source not in (in_scope or ()):
                ext = _outer_rep(tree, e.source, scope)
                s = stub_ids.get(ext)
                if s is None:
                    stubs += 1
                    s = stub_ids[ext] = f"@in{stubs}"
                    fig.nodes[s] = FNode(s, f"in {stubs}", "Input", "io")
            if t is None and s is not None and s != "@in" and e.target not in (in_scope or ()):
                t = "@out"
                if t not in fig.nodes:
                    fig.nodes[t] = FNode(t, "out", "Output", "io")
        if s is None or t is None or s == t:
            continue
        label = _shape_label(e.tensor_shape) if opts.show_shapes else None
        kind = e.kind
        if kind == "skip" and t != e.target:
            kind = "data"  # the residual add lives inside a collapsed block
        key = (s, t)
        prev = edge_map.get(key)
        if prev is None:
            edge_map[key] = FEdge(s, t, "skip" if kind == "skip" else "data", label)
        elif kind == "skip" and prev.kind != "skip":
            prev.kind = "skip"
    if stubs == 1:
        fig.nodes["@in1"].label = "in"
    fig.edges = list(edge_map.values())
    _apply_clutter(fig, opts, drop_functional=level != "op")

    # Frames for expanded repeated regions.
    for n in ir.nodes:
        if not tree.is_group(n.id) or rep(n.id) is not None or not tree.is_repeat_root(n.id):
            continue
        if in_scope is not None and n.id not in in_scope:
            continue
        members = sorted({r for d in tree.descendants(n.id) if (r := rep(d)) and r in fig.nodes})
        if members:
            label = opts.labels.get(n.id, n.label)
            fig.frames.append(Frame(n.id, f"{label} ×{tree.repeat_factor(n.id)}", members, tree.repeat_factor(n.id)))
    return fig


def _auto_zoom(fig: FigureGraph, tree: _Tree) -> str | None:
    """First repeated (×N) block; else the block holding repeated sub-blocks; else the largest."""
    groups = [fid for fid, fn in fig.nodes.items() if fn.kind == "block" and tree.is_group(fid)]
    for fid in groups:
        if fig.nodes[fid].repeat > 1:
            return fid
    for fid in groups:
        if any(tree.is_repeat_root(d) and tree.is_group(d) for d in tree.descendants(fid)):
            return fid
    return max(groups, key=lambda g: len(tree.descendants(g)), default=None)


def _outer_rep(tree: _Tree, nid: str, scope: str) -> str:
    """Identity of an external producer feeding a zoomed block (one stub per producer)."""
    return nid


def _apply_clutter(fig: FigureGraph, opts: FigureOptions, drop_functional: bool = False) -> None:
    """Remove clutter nodes while keeping wiring: every predecessor is reconnected to every
    successor (skip-ness is preserved)."""
    drop = [
        nid for nid, fn in fig.nodes.items()
        if fn.kind != "io"
        and (fn.op_type in opts.hide_types or nid in opts.hidden_ids or (drop_functional and fn.kind == "op"))
    ]
    for nid in drop:
        ins = [e for e in fig.edges if e.tgt == nid]
        outs = [e for e in fig.edges if e.src == nid]
        keep = [e for e in fig.edges if e.src != nid and e.tgt != nid]
        existing = {(e.src, e.tgt): e for e in keep}
        for a in ins:
            for b in outs:
                if a.src == b.tgt:
                    continue
                kind = "skip" if "skip" in (a.kind, b.kind) else "data"
                key = (a.src, b.tgt)
                if key in existing:
                    if kind == "skip":
                        existing[key].kind = "skip"
                    continue
                ne = FEdge(a.src, b.tgt, kind, b.label or a.label)  # type: ignore[arg-type]
                keep.append(ne)
                existing[key] = ne
        fig.edges = keep
        del fig.nodes[nid]

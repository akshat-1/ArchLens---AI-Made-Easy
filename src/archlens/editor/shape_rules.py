"""Static checks used before Tier 2 is available (and for instant red wires in the UI).

* **Domain rules:** ``embed_dim % num_heads == 0``, ``channels % groups == 0``, positive sizes and
  ``0 <= p < 1`` for dropout.
* **Feature-dimension propagation:** every layer with a known output width (``out_features``,
  ``out_channels``, ...) is compared with the input width the next layer expects
  (``in_features``, ``normalized_shape``, ...). Width-preserving nodes (activations, norms,
  dropout, element-wise ops) pass the width through. Anything that reshapes ends the chain, so
  this check can miss errors but never reports a false mismatch on a supported pattern.
"""

from __future__ import annotations

from dataclasses import dataclass

from archlens.ir.schema import ArchIR, Node

PASS_THROUGH = {"Activation", "Dropout", "Identity", "Norm", "BatchNorm", "Add", "Sub", "Mul", "Div"}
POSITIVE = ("in_features", "out_features", "in_channels", "out_channels", "embed_dim", "num_heads",
            "hidden_size", "dim", "d_model", "nhead", "num_embeddings", "embedding_dim", "num_features",
            "num_channels", "num_groups", "kernel_size", "heads", "n_heads", "normalized_shape", "n_head",
            "n_embd", "ndim", "hidden_features", "intermediate_size", "n_layer", "n_layers", "depth")
DIM_NAMES = ("embed_dim", "d_model", "hidden_size", "dim", "n_embd")
HEAD_NAMES = ("num_heads", "nhead", "heads", "n_heads", "n_head")


@dataclass
class ShapeIssue:
    edge_id: str | None
    node_id: str
    message: str
    param: str | None = None  # the input-width parameter of node_id that disagrees
    expected: int | None = None  # its current value
    received: int | None = None  # the width actually arriving (Auto-Propagate sets param to this)


def _v(n: Node, *names: str):
    """First non-null value among ``names``; also matches flattened config fields (``config.n_head``)."""
    for k in names:
        pv = n.params_spec.get(k)
        if pv is None:
            pv = next((p for key, p in n.params_spec.items() if key.rsplit(".", 1)[-1] == k), None)
        if pv is not None and pv.value is not None:
            return pv.value
    return None


def _int(x) -> int | None:
    if isinstance(x, bool):
        return None
    if isinstance(x, int):
        return x
    if isinstance(x, list) and x and all(isinstance(i, int) for i in x):
        return x[-1]
    return None


def domain_issues(ir: ArchIR, only: set[str] | None = None) -> list[ShapeIssue]:
    out: list[ShapeIssue] = []
    for n in ir.nodes:
        if only is not None and n.id not in only:
            continue
        for k in POSITIVE:
            v = _v(n, k)
            if isinstance(v, list | tuple) and len(v) == 1:  # normalized_shape=[0]
                v = v[0]
            if isinstance(v, int) and not isinstance(v, bool) and v <= 0:
                out.append(ShapeIssue(None, n.id, f"{n.id}: {k} must be positive (got {v})"))
        dim = _int(_v(n, *DIM_NAMES))
        heads = _int(_v(n, *HEAD_NAMES))
        if dim and heads and dim % heads:
            out.append(ShapeIssue(None, n.id, f"{n.id}: embed_dim % num_heads != 0 ({dim} % {heads} = {dim % heads})"))
        ch, groups = _int(_v(n, "num_channels")), _int(_v(n, "num_groups"))
        if ch and groups and ch % groups:
            out.append(ShapeIssue(None, n.id, f"{n.id}: num_channels % num_groups != 0 ({ch} % {groups})"))
        if n.op_type in ("Conv", "ConvTranspose"):
            g = _int(_v(n, "groups")) or 1
            for k in ("in_channels", "out_channels"):
                c = _int(_v(n, k))
                if c and c % g:
                    out.append(ShapeIssue(None, n.id, f"{n.id}: {k} ({c}) is not divisible by groups ({g})"))
        if n.op_type == "Dropout":
            p = _v(n, "p")
            if isinstance(p, int | float) and not isinstance(p, bool) and not 0 <= p < 1:
                out.append(ShapeIssue(None, n.id, f"{n.id}: dropout p must be in [0, 1) (got {p})"))
    return out


def _out_dim(n: Node) -> tuple[int | None, str | None]:
    """(feature width, layout) produced by ``n``; layout "last" = (B, ..., C), "chan" = (B, C, ...)."""
    if n.op_type == "Linear":
        return _int(_v(n, "out_features")), "last"
    if n.op_type == "Conv" and _v(n, "out_channels") is not None:
        return _int(_v(n, "out_channels")), "chan"
    if n.op_type == "ConvTranspose":
        return _int(_v(n, "out_channels")), "chan"
    if n.op_type == "Embedding":
        return _int(_v(n, "embedding_dim")), "last"
    if n.op_type == "Attention":
        return _int(_v(n, "embed_dim")), "last"
    return None, None


def _in_dim(n: Node) -> tuple[int | None, str | None, str | None]:
    """(expected input width, layout, parameter name)."""
    if n.op_type == "Linear":
        return _int(_v(n, "in_features")), "last", "in_features"
    if n.op_type in ("Conv", "ConvTranspose"):
        return _int(_v(n, "in_channels")), "chan", "in_channels"
    if n.op_type == "BatchNorm":
        return _int(_v(n, "num_features")), "chan", "num_features"
    if n.op_type == "Norm":
        if "num_channels" in n.params_spec:
            return _int(_v(n, "num_channels")), "chan", "num_channels"
        if "normalized_shape" in n.params_spec:
            return _int(_v(n, "normalized_shape")), "last", "normalized_shape"
    if n.op_type == "Attention":
        return _int(_v(n, "embed_dim")), "last", "embed_dim"
    return None, None, None


def propagate(ir: ArchIR) -> tuple[dict[str, tuple[int, str]], list[ShapeIssue]]:
    """Feature widths per node + mismatches on data edges (topological order)."""
    by_id = {n.id: n for n in ir.nodes}
    ins: dict[str, list[tuple[str, str]]] = {}
    for e in ir.edges:
        if e.kind != "opaque":
            ins.setdefault(e.target, []).append((e.id, e.source))
    width: dict[str, tuple[int, str]] = {}
    issues: list[ShapeIssue] = []
    order = _topo(ir)
    for nid in order:
        n = by_id.get(nid)
        if n is None:
            continue
        incoming = [(eid, width.get(s)) for eid, s in ins.get(nid, [])]
        want, layout, pname = _in_dim(n)
        if want:
            for eid, w in incoming:
                if w and w[1] == layout and w[0] != want:
                    issues.append(ShapeIssue(eid, nid, f"{nid} expects {pname}={want} but receives width {w[0]}",
                                             pname, want, w[0]))
        out, olayout = _out_dim(n)
        if out:
            width[nid] = (out, olayout or "last")
        elif n.op_type in PASS_THROUGH:
            known = [w for _, w in incoming if w]
            # x * gate / x + f(x): only trust the width when every operand's width is known
            if known and len(known) == len(incoming) and all(k == known[0] for k in known):
                width[nid] = known[0]
            elif want and layout:
                width[nid] = (want, layout)
    return width, issues


def _topo(ir: ArchIR) -> list[str]:
    indeg: dict[str, int] = {n.id: 0 for n in ir.nodes}
    adj: dict[str, list[str]] = {}
    for e in ir.edges:
        if e.source in indeg and e.target in indeg:
            adj.setdefault(e.source, []).append(e.target)
            indeg[e.target] += 1
    q = [n for n, d in indeg.items() if d == 0]
    out = []
    while q:
        cur = q.pop(0)
        out.append(cur)
        for t in adj.get(cur, []):
            indeg[t] -= 1
            if indeg[t] == 0:
                q.append(t)
    return out


def has_cycle(ir: ArchIR) -> bool:
    return len(_topo(ir)) < len({n.id for n in ir.nodes})

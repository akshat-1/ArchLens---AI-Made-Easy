"""Symbolic execution of ``forward()`` to recover the dataflow graph and forward-time lints.

Values are tracked abstractly: tensors (``TV``) carry the set of graph nodes that produced them
plus a tensor identity used to detect in-place mutation of aliased tensors (residual bugs).
Custom submodules and local helper functions are inlined; shared module re-use gets distinct
call-site nodes (``relu#2``) so the graph stays a DAG.
"""

from __future__ import annotations

import ast
import itertools
from dataclasses import dataclass, field
from typing import Any

from archlens.analyzers.tier1_ast.catalog import (
    FRAMEWORK_HOST_SYNC,
    FRAMEWORK_OP_ALIASES,
    FUNCTIONAL_OPS,
    HOST_SYNC_METHODS,
    INPLACE_FUNCTIONAL,
    PASS_THROUGH_METHODS,
    SHAPE_ATTRS,
    SHAPE_METHODS,
    TENSOR_METHOD_OPS,
    layer_info,
)
from archlens.analyzers.tier1_ast.diagnostics import DiagSink
from archlens.analyzers.tier1_ast.frameworks import framework_of, profile
from archlens.analyzers.tier1_ast.indexer import PyModule, RepoIndex
from archlens.analyzers.tier1_ast.module_graph import INPUT_REFS, Inst
from archlens.analyzers.tier1_ast.values import UNKNOWN, ConfigLoader, Evaluator, V
from archlens.ir.schema import SourceLoc

MAX_INLINE_DEPTH = 40
MAX_LOOP = 64


# ------------------------------------------------------------------ abstract values
@dataclass(eq=False)
class TV:
    producers: frozenset[str]
    tid: int
    ver: int = 0
    width: int | None = None  # last-dim size when statically known (Keras/Flax layers infer input sizes)


@dataclass(eq=False)
class SeqT:
    items: list[Any]
    is_list: bool = False


@dataclass(eq=False)
class ModRef:
    inst: Inst | None = None
    seq: list[Inst] | None = None  # slice of a container / .values()


@dataclass(eq=False)
class SeqModel:
    """``keras.Sequential([...])`` built in a builder function: its layers live flat on the root."""

    layers: list[Inst]
    width: int | None = None


@dataclass(eq=False)
class FuncRef:
    mod: PyModule
    fdef: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda
    bound_self: Inst | None = None


@dataclass
class DraftNode:
    id: str
    label: str
    op_type: str
    kind: str
    parent: str | None
    repeat_count: int
    class_ref: str | None = None
    source_init: SourceLoc | None = None
    source_forward: SourceLoc | None = None
    editability: str = "params_only"
    base_inst: Inst | None = None
    owner_inst: Inst | None = None  # custom module whose forward created this op


@dataclass
class GraphBuilder:
    sink: DiagSink
    nodes: dict[str, DraftNode] = field(default_factory=dict)
    edges: dict[tuple[str, str], str] = field(default_factory=dict)
    called: dict[str, int] = field(default_factory=dict)
    opaque_owner: set[str] = field(default_factory=set)
    _tid: itertools.count = field(default_factory=lambda: itertools.count(1))
    ver: dict[int, int] = field(default_factory=dict)
    mutations: dict[int, tuple[str, int, str]] = field(default_factory=dict)
    op_counters: dict[tuple[str, str], int] = field(default_factory=dict)
    auto_names: dict[str, dict[str, int]] = field(default_factory=dict)  # flax: per-parent ClassName_<n>
    keras_names: dict[str, int] = field(default_factory=dict)  # keras: global snake_case[_<n>]
    inputs: int = 0
    input_widths: dict[str, int] = field(default_factory=dict)  # [model] input_shapes -> last dim

    def new_tv(self, producers: set[str] | frozenset[str], width: int | None = None) -> TV:
        return TV(frozenset(producers), next(self._tid), width=width)

    def connect(self, src: TV | None, target: str, kind: str = "data") -> None:
        if src is None:
            return
        for p in sorted(src.producers):
            if p == target:
                continue
            key = (p, target)
            if key not in self.edges or kind == "skip":
                self.edges[key] = kind

    def add_node(self, n: DraftNode) -> DraftNode:
        self.nodes.setdefault(n.id, n)
        return self.nodes[n.id]

    def op_id(self, prefix: str, label: str) -> str:
        key = (prefix, label)
        k = self.op_counters.get(key, 0) + 1
        self.op_counters[key] = k
        base = label.lower().replace(".", "_")
        return f"{prefix}@{base}_{k}"


def _tensors_in(v: Any) -> list[TV]:
    if isinstance(v, TV):
        return [v]
    if isinstance(v, SeqT):
        return [t for i in v.items for t in _tensors_in(i)]
    return []


def _merge_tv(gb: GraphBuilder, vals: list[Any]) -> Any:
    tvs = [t for v in vals for t in _tensors_in(v)]
    if not tvs:
        return vals[0] if vals else V()
    if len(tvs) == 1:
        return tvs[0]
    return gb.new_tv(set().union(*[t.producers for t in tvs]))


# -------------------------------------------------------------------- executor
class ForwardExec:
    def __init__(
        self,
        index: RepoIndex,
        configs: ConfigLoader,
        gb: GraphBuilder,
        depth: int = 0,
    ):
        self.index = index
        self.configs = configs
        self.gb = gb
        self.depth = depth

    # ------------------------------------------------------------ entry points
    def call_method(self, inst: Inst) -> str:
        return profile(inst.cls.framework if inst.cls is not None else inst.framework).call

    def run_root(self, root: Inst) -> None:
        found = self.index.mro_method(root.cls, self.call_method(root)) if root.cls else None
        if found is None:
            return
        owner, fdef = found
        args: list[Any] = []
        params = [p.arg for p in fdef.args.posonlyargs + fdef.args.args][1:]
        n_def = len(fdef.args.defaults)
        for i, p in enumerate(params):
            has_default = i >= len(params) - n_def
            if has_default:
                break  # optional inputs are left unbound (defaults used)
            nid = f"input:{p}"
            self.gb.add_node(
                DraftNode(nid, p, "Input", "input", None, 1,
                          source_forward=SourceLoc(file=owner.module.rel, line=fdef.lineno, col=fdef.col_offset))
            )
            w = self.gb.input_widths.get(p)
            if w is None and len(self.gb.input_widths) == 1 and i == 0:
                w = next(iter(self.gb.input_widths.values()))
            args.append(self.gb.new_tv({nid}, w))
        self.gb.auto_names[root.id] = {}
        out = self.invoke(FuncRef(owner.module, fdef, root), args, {}, root)
        self.connect_output(out)

    def connect_output(self, out: Any) -> None:
        tvs = _tensors_in(out)
        if tvs:
            self.gb.add_node(DraftNode("output", "output", "Output", "output", None, 1))
            for t in tvs:
                self.gb.connect(t, "output")

    def run_builder(self, root: Inst, mod: PyModule, body: list[ast.stmt],
                    fdef: ast.FunctionDef | None = None) -> None:
        """Keras Functional / Sequential model built by a function (or module-level code)."""
        fr = Frame(self, mod, root, False)
        fr.builder = True
        if fdef is not None:  # build_model(num_classes=10): defaults are the configuration we show
            a = fdef.args
            names = [p.arg for p in a.posonlyargs + a.args]
            for n, d in zip(names[len(names) - len(a.defaults):], a.defaults, strict=False):
                fr.set(n, fr.static.eval(d))
            for kwa, d in zip(a.kwonlyargs, a.kw_defaults, strict=False):
                if d is not None:
                    fr.set(kwa.arg, fr.static.eval(d))
        fr.block([s for s in body if not isinstance(s, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)])
        if "output" in self.gb.nodes:
            return
        seq = next((r for r in reversed(fr.returns) if isinstance(r, SeqModel)), None) or next(
            (v for v in reversed(list(fr.env.values())) if isinstance(v, SeqModel)), None)
        if seq is not None:
            x = fr.new_input("x", seq.width, mod, body[0] if body else None)
            self.connect_output(fr.apply(seq, [x], {}, body[0] if body else ast.Pass()))
    def invoke(self, fn: FuncRef, args: list[Any], kwargs: dict[str, Any], inst: Inst | None) -> Any:
        if self.depth > MAX_INLINE_DEPTH:
            return _merge_tv(self.gb, args)
        fr = Frame(self, fn.mod, inst, fn.bound_self is not None)
        fdef = fn.fdef
        a = fdef.args
        names = [p.arg for p in a.posonlyargs + a.args]
        if fn.bound_self is not None and names and not _is_staticmethod(fdef):
            names = names[1:]  # drop self / cls
        offset = len(names) - len(a.defaults)
        for i, n in enumerate(names):
            if i < len(args):
                fr.set(n, args[i])
            elif n in kwargs:
                fr.set(n, kwargs[n])
            elif i >= offset:
                fr.set(n, fr.static.eval(a.defaults[i - offset]))
            else:
                fr.set(n, V(expr=n))
        if a.vararg is not None:
            fr.set(a.vararg.arg, SeqT(list(args[len(names):])))
        for kwa, d in zip(a.kwonlyargs, a.kw_defaults, strict=False):
            if kwa.arg in kwargs:
                fr.set(kwa.arg, kwargs[kwa.arg])
            else:
                fr.set(kwa.arg, fr.static.eval(d) if d is not None else V())
        if a.kwarg is not None:
            fr.set(a.kwarg.arg, V())
        if isinstance(fdef, ast.Lambda):
            return fr.ev(fdef.body)
        fr.block(fdef.body)
        if not fr.returns:
            return V(None, "literal")
        if len(fr.returns) == 1:
            return fr.returns[0]
        if all(isinstance(r, SeqT) for r in fr.returns):
            return fr.returns[-1]
        return _merge_tv(self.gb, fr.returns)

    # ------------------------------------------------------------- modules
    def call_module(self, inst: Inst, args: list[Any], kwargs: dict[str, Any], at: ast.AST, mod: PyModule) -> Any:
        gb = self.gb
        if inst.kind == "container":
            if inst.container in ("Sequential",) or inst.unregistered and inst.container == "list":
                v = args[0] if args else V()
                for child in inst.children.values():
                    v = self.call_module(child, [v], {}, at, mod)
                return v
            return _merge_tv(gb, args)
        if inst.cls is not None and not inst.opaque:
            found = self.index.mro_method(inst.cls, self.call_method(inst))
            if found is not None:
                owner, fdef = found
                first_in = next((t for a in args for t in _tensors_in(a)), None)
                if inst.in_width is None and first_in is not None:
                    inst.in_width = first_in.width
                gb.auto_names[inst.id] = {}
                sub = ForwardExec(self.index, self.configs, gb, self.depth + 1)
                return sub.invoke(FuncRef(owner.module, fdef, inst), args, kwargs, inst)
        if inst.layer is not None and "layers" in inst.children:
            v = args[0] if args else V()
            for child in [*inst.children["layers"].children.values(), *([inst.children["norm"]] if "norm" in inst.children else [])]:
                v = self.call_module(child, [v], {}, at, mod)
            return v
        # Leaf (torch layer / opaque / external)
        self._mode_flag_lints(inst, args, kwargs, at, mod)
        nid = self._call_site(inst, at, mod)
        tensors = [t for a in [*args, *kwargs.values()] for t in _tensors_in(a)]
        for t in tensors:
            gb.connect(t, nid)
        inplace = bool(
            inst.layer is not None
            and inst.layer.inplace_capable
            and inst.params.get("inplace") is not None
            and inst.params["inplace"].value is True
        )
        first = tensors[0] if tensors else None
        if first is not None and inst.in_width is None:
            inst.in_width = first.width
        w = out_width(inst, first.width if first is not None else None)
        if inplace and first is not None:
            out = self._mutate(first, at, mod, inst.label)
            out = TV(frozenset({nid}), out.tid, out.ver, w)
        else:
            out = gb.new_tv({nid}, w)
        if inst.framework == "torch" and inst.label in ("MultiheadAttention", "LSTM", "GRU", "RNN"):
            return SeqT([out, gb.new_tv({nid})])
        return out

    def _mode_flag_lints(self, inst: Inst, args: list[Any], kwargs: dict[str, Any], at: ast.AST, mod: PyModule) -> None:
        """Dropout / BatchNorm train-vs-inference switches in Keras and Flax."""
        op = inst.layer.op_type if inst.layer is not None else None
        if op not in ("Dropout", "BatchNorm"):
            return
        line = getattr(at, "lineno", None)
        if inst.framework == "keras":
            tr = kwargs.get("training")
            if isinstance(tr, V) and tr.known and tr.value is True:
                self.gb.sink.add(
                    "KERAS_TRAINING_HARDCODED", "warning", "drift",
                    f"`{inst.label}` is always called with training=True, so it stays in training mode at "
                    "inference (random dropout / batch statistics in predict() and evaluate()).",
                    mod.rel, line, inst.id or None, "Pass the training argument through: training=training.")
        elif inst.framework in ("flax", "nnx"):
            flag = "deterministic" if op == "Dropout" else "use_running_average"
            if inst.framework == "nnx":
                return  # nnx switches with model.train() / model.eval()
            if flag in inst.params or flag in kwargs or len(args) > 1:
                return
            self.gb.sink.add(
                "FLAX_MODE_FLAG_MISSING", "error", "structure",
                f"`nn.{inst.label}` gets `{flag}` neither as an attribute nor in the call; Flax raises an "
                "error when the model is applied.",
                mod.rel, line, inst.id or None,
                f"Pass {flag}=not train (and thread a `train` flag through __call__).")

    def _call_site(self, inst: Inst, at: ast.AST, mod: PyModule) -> str:
        gb = self.gb
        n = gb.called.get(inst.id, 0) + 1
        gb.called[inst.id] = n
        loc = SourceLoc(file=mod.rel, line=getattr(at, "lineno", 0), col=getattr(at, "col_offset", 0))
        if n == 1:
            node = gb.nodes.get(inst.id)
            if node is not None and node.source_forward is None:
                node.source_forward = loc
            return inst.id
        nid = f"{inst.id}#{n}"
        gb.add_node(
            DraftNode(
                nid, inst.label, _op_type(inst), "module", (inst.parent.id or None) if inst.parent else None,
                inst.repeat_count, inst.class_ref, inst.source_init, loc, inst.editability, base_inst=inst,
            )
        )
        return nid

    def _mutate(self, t: TV, at: ast.AST, mod: PyModule, what: str) -> TV:
        gb = self.gb
        v = gb.ver.get(t.tid, 0) + 1
        gb.ver[t.tid] = v
        gb.mutations[t.tid] = (mod.rel, getattr(at, "lineno", 0), what)
        return TV(t.producers, t.tid, v)


def _op_type(inst: Inst) -> str:
    return inst.op_type


class Frame:
    """One function activation: local env + statement/expression evaluation."""

    def __init__(self, fx: ForwardExec, mod: PyModule, inst: Inst | None, has_self: bool):
        self.fx = fx
        self.gb = fx.gb
        self.mod = mod
        self.inst = inst
        self.has_self = has_self
        self.env: dict[str, Any] = {}
        self.static_env: dict[str, V] = {}
        self.static = Evaluator(fx.index, mod, self.static_env, fx.configs, inst.self_env if inst else None)
        self.returns: list[Any] = []
        self.locals_fn: dict[str, FuncRef] = {}
        self.builder = False  # running a Keras Functional/Sequential builder function

    @property
    def fw(self) -> str:
        return self.inst.framework if self.inst is not None else "torch"

    def new_input(self, name: str, width: int | None, mod: PyModule, at: ast.AST | None) -> TV:
        nid = f"input:{name}"
        if nid in self.gb.nodes:
            self.gb.inputs += 1
            nid = f"input:{name}_{self.gb.inputs}"
        self.gb.add_node(DraftNode(nid, name, "Input", "input", None, 1, source_forward=SourceLoc(
            file=mod.rel, line=getattr(at, "lineno", 1), col=getattr(at, "col_offset", 0))))
        return self.gb.new_tv({nid}, width)

    # ------------------------------------------------------------ inline layers
    def construct(self, q: str | None, e: ast.Call) -> Any:
        """A layer built inside forward / __call__ / a builder (``nn.Dense(64)``): add it to the tree."""
        from archlens.analyzers.tier1_ast.module_graph import TreeBuilder

        parent = self.inst
        if parent is None or q is None:
            return None
        info = layer_info(q)
        ci = self.fx.index.class_for(q) if info is None else None
        if info is None and (ci is None or not ci.is_module):
            return None
        fw = framework_of(q) if info is not None else ci.framework  # type: ignore[union-attr]
        if q == "keras.Sequential" and self.builder:
            return self.sequential(e)
        name = self.layer_name(parent, q, e, fw or "torch")
        if name in parent.children:  # same auto-name on a re-run of this method: Flax reuses the module
            return ModRef(parent.children[name])
        child = TreeBuilder(self.fx.index, self.fx.configs).make_child(parent, name, e, dict(self.static_env), self.mod)
        if child is None:
            return None
        parent.children[name] = child
        for d in child.walk():
            self.gb.add_node(DraftNode(
                d.id, d.label, d.op_type, d.kind, (d.parent.id or None) if d.parent else None, d.repeat_count,
                d.class_ref, d.source_init, None, d.editability, base_inst=d))
        return ModRef(child)

    def layer_name(self, parent: Inst, q: str, e: ast.Call, fw: str) -> str:
        explicit = next((kw.value for kw in e.keywords if kw.arg == "name"), None)
        if explicit is not None:
            v = self.static.eval(explicit)
            if v.known and isinstance(v.value, str):
                return v.value
        cls = q.rsplit(".", 1)[-1]
        if fw == "keras":
            base = _snake(cls)
            n = self.gb.keras_names.get(base, 0)
            self.gb.keras_names[base] = n + 1
            return base if n == 0 else f"{base}_{n}"
        counters = self.gb.auto_names.setdefault(parent.id, {})
        n = counters.get(cls, 0)
        counters[cls] = n + 1
        return f"{cls}_{n}"

    def sequential(self, e: ast.Call) -> SeqModel:
        seq = SeqModel([])
        items: list[ast.expr] = []
        for a in e.args[:1]:
            items = list(a.elts) if isinstance(a, ast.List | ast.Tuple) else []
        for kw in e.keywords:
            if kw.arg == "layers" and isinstance(kw.value, ast.List | ast.Tuple):
                items = list(kw.value.elts)
        for it in items:
            if not isinstance(it, ast.Call):
                continue
            q = self.fx.index.qualname(self.mod, it.func)
            if q in INPUT_REFS:
                seq.width = _shape_last(self, it)
                continue
            ref = self.construct(q, it)
            if isinstance(ref, ModRef) and ref.inst is not None:
                seq.layers.append(ref.inst)
                shape_kw = next((kw for kw in it.keywords if kw.arg in ("input_shape", "input_dim")), None)
                if shape_kw is not None and seq.width is None and len(seq.layers) == 1:
                    v = self.static.eval(shape_kw.value)
                    if v.known:
                        last = v.value[-1] if isinstance(v.value, list | tuple) and v.value else v.value
                        seq.width = last if isinstance(last, int) else None
        return seq

    # ------------------------------------------------------------ env
    def set(self, name: str, val: Any) -> None:
        self.env[name] = val
        if isinstance(val, V):
            self.static_env[name] = val
        else:
            self.static_env.pop(name, None)

    def snapshot(self) -> tuple[dict[str, Any], dict[str, V]]:
        return dict(self.env), dict(self.static_env)

    def restore(self, snap: tuple[dict[str, Any], dict[str, V]]) -> None:
        self.env, self.static_env = dict(snap[0]), dict(snap[1])
        self.static.env = self.static_env

    @property
    def prefix(self) -> str:
        return self.inst.id if self.inst is not None else ""

    def node_id(self) -> str | None:
        return self.inst.id if self.inst is not None and self.inst.id else None

    def lint(self, code: str, sev: str, cat: str, at: ast.AST, msg: str, sugg: str | None = None) -> None:
        self.gb.sink.add(code, sev, cat, msg, self.mod.rel, getattr(at, "lineno", None), self.node_id(), sugg)

    # ------------------------------------------------------------ statements
    def block(self, body: list[ast.stmt]) -> None:
        for s in body:
            self.stmt(s)

    def stmt(self, s: ast.stmt) -> None:
        if isinstance(s, ast.Assign):
            val = self.ev(s.value)
            for t in s.targets:
                self.bind(t, val)
        elif isinstance(s, ast.AnnAssign):
            if s.value is not None:
                self.bind(s.target, self.ev(s.value))
        elif isinstance(s, ast.AugAssign):
            cur = self.ev(s.target)
            rhs = self.ev(s.value)
            if isinstance(cur, TV) and isinstance(rhs, TV | SeqT):
                out = self.binop(s.op, cur, rhs, s, s.target, s.value)
                # += on a tensor is in-place: mutate the original storage.
                if isinstance(out, TV):
                    mut = self.fx._mutate(cur, s, self.mod, "+=")
                    out = TV(out.producers, mut.tid, mut.ver)
                self.bind(s.target, out)
            elif isinstance(cur, TV):
                self.bind(s.target, self.gb.new_tv(cur.producers))
            elif isinstance(s.target, ast.Name):
                self.set(s.target.id, self.static.eval(ast.BinOp(s.target, s.op, s.value)))
        elif isinstance(s, ast.Return):
            self.returns.append(self.ev(s.value) if s.value is not None else V(None, "literal"))
        elif isinstance(s, ast.Expr):
            self.ev(s.value)
        elif isinstance(s, ast.If):
            self.if_stmt(s.test, s.body, s.orelse, s)
        elif isinstance(s, ast.For | ast.AsyncFor):
            self.for_stmt(s)
        elif isinstance(s, ast.While):
            self.check_branch(s.test, s)
            self.block(s.body)
        elif isinstance(s, ast.With | ast.AsyncWith):
            for item in s.items:
                self.ev(item.context_expr)
            self.block(s.body)
        elif isinstance(s, ast.Try):
            self.block(s.body)
            for h in s.handlers:
                self.block(h.body)
            self.block(s.orelse)
            self.block(s.finalbody)
        elif isinstance(s, ast.FunctionDef | ast.AsyncFunctionDef):
            self.locals_fn[s.name] = FuncRef(self.mod, s, None)
            self.set(s.name, self.locals_fn[s.name])
        elif hasattr(ast, "Match") and isinstance(s, ast.Match):
            for case in s.cases:
                self.block(case.body)

    def bind(self, target: ast.expr, val: Any) -> None:
        if isinstance(target, ast.Name):
            self.set(target.id, val)
        elif isinstance(target, ast.Tuple | ast.List):
            elts = target.elts
            if isinstance(val, SeqT) and len(val.items) == len(elts) and not any(isinstance(e, ast.Starred) for e in elts):
                for t, v in zip(elts, val.items, strict=False):
                    self.bind(t, v)
            elif isinstance(val, TV):
                for t in elts:
                    tt = t.value if isinstance(t, ast.Starred) else t
                    self.bind(tt, self.gb.new_tv(val.producers))
            elif isinstance(val, V) and val.known and isinstance(val.value, list | tuple) and len(val.value) == len(elts):
                for t, v in zip(elts, val.value, strict=False):
                    self.bind(t, V(v, val.prov, val.ref))
            else:
                for t in elts:
                    tt = t.value if isinstance(t, ast.Starred) else t
                    self.bind(tt, V())
        elif isinstance(target, ast.Subscript):
            base = self.ev(target.value)
            if isinstance(base, SeqT) and isinstance(val, TV | SeqT):
                base.items.append(val)
        # attribute assignment (self.cache = x) is ignored

    def if_stmt(self, test: ast.expr, body: list[ast.stmt], orelse: list[ast.stmt], at: ast.AST) -> None:
        self.check_branch(test, at)
        t = self.ev(test)
        if isinstance(t, V) and t.known:
            self.block(body if t.value else orelse)
            return
        snap = self.snapshot()
        self.block(body)
        env_a = self.snapshot()
        self.restore(snap)
        self.block(orelse)
        env_b = self.snapshot()
        merged: dict[str, Any] = {}
        for k in set(env_a[0]) | set(env_b[0]):
            va, vb = env_a[0].get(k), env_b[0].get(k)
            if va is vb or vb is None:
                merged[k] = va
            elif va is None:
                merged[k] = vb
            elif isinstance(va, TV) and isinstance(vb, TV):
                merged[k] = va if va.tid == vb.tid and va.producers == vb.producers else self.gb.new_tv(va.producers | vb.producers)
            else:
                merged[k] = va
        self.env = {}
        self.static_env = {}
        self.static.env = self.static_env
        for k, v in merged.items():
            self.set(k, v)

    def for_stmt(self, s: ast.For | ast.AsyncFor) -> None:
        items = self.iter_items(s.iter, s)
        for it in items[:MAX_LOOP]:
            self.bind(s.target, it)
            self.block(s.body)
        self.block(s.orelse)

    def iter_items(self, it: ast.expr, loop: ast.For | ast.AsyncFor) -> list[Any]:
        if isinstance(it, ast.Call) and isinstance(it.func, ast.Name):
            fname = it.func.id
            if fname == "enumerate" and it.args:
                inner = self.iter_items(it.args[0], loop)
                return [SeqT([V(i, "expression"), x]) for i, x in enumerate(inner)]
            if fname == "zip" and it.args:
                parts = [self.iter_items(a, loop) for a in it.args]
                n = min(len(p) for p in parts)
                return [SeqT([p[i] for p in parts]) for i in range(n)]
            if fname in ("reversed",) and it.args:
                return list(reversed(self.iter_items(it.args[0], loop)))
            if fname == "range":
                v = self.static.eval(it)
                count = None
                try:
                    count = len(range(*[self.static.eval(a).value for a in it.args]))
                except Exception:
                    pass
                names = _names(loop.target)
                if count is not None and 0 < count <= MAX_LOOP and (
                        self._subscripts_uncollapsed(loop, names, count) or self._builds_layers(loop)):
                    vals = range(*[self.static.eval(a).value for a in it.args])
                    return [V(i, "expression") for i in vals]
                del v
                first = 0
                try:
                    first = range(*[self.static.eval(a).value for a in it.args])[0]
                except Exception:
                    pass
                return [V(first, "expression")]
        if isinstance(it, ast.Call) and isinstance(it.func, ast.Attribute) and it.func.attr in ("values", "items", "keys", "children", "modules"):
            base = self.ev(it.func.value)
            if isinstance(base, ModRef) and base.inst is not None:
                ch = list(base.inst.children.items())
                if it.func.attr == "items":
                    return [SeqT([V(k, "literal"), ModRef(c)]) for k, c in ch]
                if it.func.attr == "keys":
                    return [V(k, "literal") for k, _ in ch]
                return [ModRef(c) for _, c in ch]
        v = self.ev(it)
        if isinstance(v, ModRef):
            if v.seq is not None:
                return [ModRef(c) for c in v.seq]
            if v.inst is not None and v.inst.kind == "container":
                if v.inst.container == "ModuleDict" or v.inst.container == "dict":
                    return [V(k, "literal") for k in v.inst.children]
                return [ModRef(c) for c in v.inst.children.values()]
            return [v]
        if isinstance(v, SeqT):
            return list(v.items) or [V()]
        if isinstance(v, TV):
            return [self.gb.new_tv(v.producers)]
        if isinstance(v, V) and v.known and isinstance(v.value, list | tuple):
            return [V(x, v.prov, v.ref) for x in v.value][:MAX_LOOP] or [V()]
        return [V()]

    def _builds_layers(self, loop: ast.For | ast.AsyncFor) -> bool:
        """Loop body constructs layers inline (Flax @nn.compact / Keras Functional): unroll it."""
        if self.fw == "torch" and not self.builder:
            return False
        for n in ast.walk(loop):
            if isinstance(n, ast.Call):
                q = self.fx.index.qualname(self.mod, n.func)
                if layer_info(q) is not None:
                    return True
                ci = self.fx.index.class_for(q)
                if ci is not None and ci.is_module:
                    return True
        return False

    def _subscripts_uncollapsed(self, loop: ast.For | ast.AsyncFor, names: list[str], count: int) -> bool:
        if self.inst is None:
            return False
        for n in ast.walk(loop):
            if (
                isinstance(n, ast.Subscript)
                and isinstance(n.slice, ast.Name)
                and n.slice.id in names
                and isinstance(n.value, ast.Attribute)
                and isinstance(n.value.value, ast.Name)
                and n.value.value.id == "self"
            ):
                cont = self.inst.children.get(n.value.attr)
                if cont is not None and cont.kind == "container" and len(cont.children) >= count and not any(
                    c.collapsed for c in cont.children.values()
                ):
                    return True
        return False

    # ------------------------------------------------------------ lints
    def check_branch(self, test: ast.expr, at: ast.AST) -> None:
        if self._tainted(test):
            self.lint(
                "DATA_DEPENDENT_BRANCH", "warning", "export", at,
                "Data-dependent control flow on tensor values inside forward(); breaks torch.export / "
                "torch.compile graphs and ONNX tracing.",
                "Use torch.where / masking, or move the decision outside forward().",
            )

    def _tainted(self, e: ast.expr) -> bool:
        if isinstance(e, ast.Compare) and all(isinstance(op, ast.Is | ast.IsNot) for op in e.ops):
            return False
        if isinstance(e, ast.Call):
            f = e.func
            # A plain-name call reads tensor *values* only via bool()/float()/int(); anything else
            # (`exists(x)`, `is_tensor(x)`, `len(x)`, a repo helper) is taken to inspect the object.
            if isinstance(f, ast.Name) and f.id not in ("bool", "float", "int", "any", "all"):
                return False
            if isinstance(f, ast.Attribute) and (f.attr in SHAPE_METHODS or f.attr.startswith("is_")):
                return False
        if isinstance(e, ast.Attribute):
            if e.attr in SHAPE_ATTRS or e.attr == "training" or e.attr.startswith("is_"):
                return False
            if isinstance(e.value, ast.Name) and e.value.id == "self":
                return False
        if isinstance(e, ast.Subscript) and isinstance(e.value, ast.Attribute) and e.value.attr in SHAPE_ATTRS:
            return False
        if isinstance(e, ast.Name):
            return isinstance(self.env.get(e.id), TV)
        return any(self._tainted(c) for c in ast.iter_child_nodes(e) if isinstance(c, ast.expr))

    def read_check(self, name: str, tv: TV, at: ast.AST) -> None:
        cur = self.gb.ver.get(tv.tid, 0)
        if tv.ver < cur:
            file, line, what = self.gb.mutations.get(tv.tid, (self.mod.rel, 0, "?"))
            self.gb.sink.add(
                "INPLACE_ON_RESIDUAL", "warning", "ml_lint",
                f"In-place `{what}` overwrites a tensor that `{name}` still references "
                f"(read again at {self.mod.rel}:{getattr(at, 'lineno', '?')}); the residual/skip path "
                "sees modified values and autograd may fail.",
                file, line, self.node_id(),
                "Use inplace=False for activations on tensors shared with skip connections.",
            )
            self.gb.ver[tv.tid] = cur  # report once per mutation
            self.gb.mutations.pop(tv.tid, None)

    # ------------------------------------------------------------ expressions
    def ev(self, e: ast.expr | None) -> Any:
        if e is None:
            return V(None, "literal")
        try:
            return self._ev(e)
        except RecursionError:  # pragma: no cover
            return V()

    def _ev(self, e: ast.expr) -> Any:
        if isinstance(e, ast.Name):
            if e.id in self.env:
                v = self.env[e.id]
                if isinstance(v, TV):
                    self.read_check(e.id, v, e)
                return v
            return self.static.eval(e)
        if isinstance(e, ast.Constant):
            return V(e.value, "literal")
        if isinstance(e, ast.Attribute):
            return self.attribute(e)
        if isinstance(e, ast.Subscript):
            return self.subscript(e)
        if isinstance(e, ast.Call):
            return self.call(e)
        if isinstance(e, ast.BinOp):
            left, right = self.ev(e.left), self.ev(e.right)
            if isinstance(left, TV) or isinstance(right, TV):
                return self.binop(e.op, left, right, e, e.left, e.right)
            if isinstance(left, V) and isinstance(right, V):
                return self.static.eval(e)
            return V()
        if isinstance(e, ast.UnaryOp):
            v = self.ev(e.operand)
            if isinstance(v, TV):
                return self.gb.new_tv(v.producers)
            return self.static.eval(e) if isinstance(v, V) else V()
        if isinstance(e, ast.Compare):
            left = self.ev(e.left)
            comps = [self.ev(c) for c in e.comparators]
            if len(e.ops) == 1 and isinstance(e.ops[0], ast.Is | ast.IsNot) and isinstance(e.comparators[0], ast.Constant) and e.comparators[0].value is None:
                if isinstance(left, TV | ModRef | SeqT):
                    return V(isinstance(e.ops[0], ast.IsNot), "expression")
            if any(isinstance(x, TV) for x in [left, *comps]):
                return V()
            return self.static.eval(e)
        if isinstance(e, ast.BoolOp):
            vals = [self.ev(v) for v in e.values]
            if all(isinstance(v, V) and v.known for v in vals):
                return self.static.eval(e)
            if isinstance(e.op, ast.Or):
                for v in vals:
                    if isinstance(v, TV):
                        return v
            return V()
        if isinstance(e, ast.IfExp):
            self.check_branch(e.test, e)
            t = self.ev(e.test)
            if isinstance(t, V) and t.known:
                return self.ev(e.body if t.value else e.orelse)
            return _merge_tv(self.gb, [self.ev(e.body), self.ev(e.orelse)])
        if isinstance(e, ast.Tuple | ast.List):
            items = [self.ev(x) for x in e.elts]
            if all(isinstance(i, V) for i in items):
                sv = self.static.eval(e)
                if sv.known:
                    return sv
                if all(i.known for i in items) and not any(isinstance(x, ast.Starred) for x in e.elts):
                    vals = [i.value for i in items]
                    return V(tuple(vals) if isinstance(e, ast.Tuple) else vals, "expression")
            flat: list[Any] = []
            for x, it in zip(e.elts, items, strict=False):
                if isinstance(x, ast.Starred) and isinstance(it, SeqT):
                    flat.extend(it.items)
                else:
                    flat.append(it)
            return SeqT(flat, isinstance(e, ast.List))
        if isinstance(e, ast.Dict):
            vals = [self.ev(v) for v in e.values]
            if any(_tensors_in(v) for v in vals):
                return SeqT(vals)
            return self.static.eval(e)
        if isinstance(e, ast.Starred):
            return self.ev(e.value)
        if isinstance(e, ast.ListComp | ast.GeneratorExp):
            return self.comprehension(e)
        if isinstance(e, ast.Lambda):
            return FuncRef(self.mod, e, None)
        if isinstance(e, ast.JoinedStr):
            for v in e.values:
                if isinstance(v, ast.FormattedValue):
                    self.ev(v.value)
            return V()
        return V()

    def comprehension(self, e: ast.ListComp | ast.GeneratorExp) -> Any:
        if len(e.generators) != 1:
            return SeqT([])
        gen = e.generators[0]
        items = self.iter_items(gen.iter, ast.For(target=gen.target, iter=gen.iter, body=[], orelse=[]))
        snap = self.snapshot()
        out = []
        for it in items[:MAX_LOOP]:
            self.bind(gen.target, it)
            out.append(self.ev(e.elt))
        self.restore(snap)
        return SeqT(out, True)

    def self_attr(self, attr: str, at: ast.AST) -> Any:
        inst = self.inst
        if inst is None:
            return V()
        if attr in inst.children:
            return ModRef(inst.children[attr])
        if attr in inst.param_attrs:
            loc, kind = inst.param_attrs[attr]
            nid = inst.child_id(attr)
            self.gb.add_node(
                DraftNode(nid, attr, kind, "param", inst.id or None, inst.repeat_count, None, loc, None, "params_only")
            )
            return self.gb.new_tv({nid})
        if inst.cls is not None:
            m = self.fx.index.mro_method(inst.cls, attr)
            if m is not None:
                return FuncRef(m[0].module, m[1], inst)
        if attr in inst.self_env:
            return inst.self_env[attr]
        if attr == "training":
            return V()
        return V()

    def attribute(self, e: ast.Attribute) -> Any:
        if isinstance(e.value, ast.Name) and e.value.id == "self" and self.has_self:
            return self.self_attr(e.attr, e)
        base = self.ev(e.value)
        if isinstance(base, TV):
            if e.attr in SHAPE_ATTRS:
                return V()
            return self.gb.new_tv(base.producers, base.width if e.attr == "real" else None)  # .T, .mT, .real ...
        if isinstance(base, ModRef) and base.inst is not None:
            if e.attr in base.inst.children:
                return ModRef(base.inst.children[e.attr])
            if e.attr in ("weight", "bias") or e.attr in base.inst.param_attrs:
                return self.gb.new_tv({base.inst.id})
            return V()
        if isinstance(base, V):
            return self.static.eval(e)
        return V()

    def subscript(self, e: ast.Subscript) -> Any:
        if isinstance(e.value, ast.Attribute) and e.value.attr == "shape":
            t = self.ev(e.value.value)  # x.shape[-1] -> the tracked feature size
            k = self.static.eval(e.slice)
            if isinstance(t, TV) and t.width is not None and k.known and k.value == -1:
                return V(t.width, "expression")
            return V()
        base = self.ev(e.value)
        if isinstance(base, ModRef) and base.inst is not None:
            cont = base.inst
            children = list(cont.children.values())
            if isinstance(e.slice, ast.Slice):
                lo = self.static.eval(e.slice.lower).value if e.slice.lower else 0
                hi = self.static.eval(e.slice.upper).value if e.slice.upper else len(children)
                try:
                    return ModRef(seq=children[lo:hi])
                except TypeError:
                    return ModRef(seq=children)
            k = self.ev(e.slice)
            if isinstance(k, V) and k.known:
                key = str(k.value)
                if key in cont.children:
                    return ModRef(cont.children[key])
                if isinstance(k.value, int) and children:
                    idx = k.value
                    if not any(c.collapsed for c in children) and -len(children) <= idx < len(children):
                        return ModRef(children[idx])
                    return ModRef(children[0])  # collapsed repeats -> the repeated instance
            return ModRef(children[0]) if children else V()
        if isinstance(base, TV):
            self.ev(e.slice)
            return self.gb.new_tv(base.producers, None if _indexes_last_axis(e.slice) else base.width)
        if isinstance(base, SeqT):
            k = self.ev(e.slice)
            if isinstance(k, V) and k.known and isinstance(k.value, int):
                try:
                    return base.items[k.value]
                except IndexError:
                    return V()
            if isinstance(e.slice, ast.Slice):
                return SeqT(list(base.items))
            return _merge_tv(self.gb, base.items)
        if isinstance(base, V):
            return self.static.eval(e)
        return V()

    def binop(self, op: ast.operator, left: Any, right: Any, at: ast.AST, le: ast.expr, re_: ast.expr) -> Any:
        lt, rt = isinstance(left, TV), isinstance(right, TV)
        if lt and rt:
            label = {ast.Add: "Add", ast.Sub: "Sub", ast.Mult: "Mul", ast.Div: "Div", ast.MatMult: "MatMul"}.get(type(op), "BinOp")
            nid = self.gb.op_id(self.prefix, label)
            self.gb.add_node(
                DraftNode(nid, label, label, "op", self.prefix or None, self.inst.repeat_count if self.inst else 1,
                          source_forward=SourceLoc(file=self.mod.rel, line=at.lineno, col=at.col_offset),
                          owner_inst=self.inst)
            )
            kinds = ("data", "data")
            if label == "Add":
                l_is_name, r_is_name = _is_plain_ref(le), _is_plain_ref(re_)
                if l_is_name and not r_is_name:
                    kinds = ("skip", "data")
                elif r_is_name and not l_is_name:
                    kinds = ("data", "skip")
                elif l_is_name and r_is_name:
                    kinds = ("skip", "data") if left.tid < right.tid else ("data", "skip")
            self.gb.connect(left, nid, kinds[0])
            self.gb.connect(right, nid, kinds[1])
            return self.gb.new_tv({nid}, left.width or right.width if label != "MatMul" else None)
        t = left if lt else right
        if isinstance(t, TV):
            other = right if lt else left
            prods = set(t.producers)
            for o in _tensors_in(other):
                prods |= o.producers
            return self.gb.new_tv(prods, t.width)
        return V()

    # ------------------------------------------------------------ calls
    def _args(self, call: ast.Call) -> tuple[list[Any], dict[str, Any]]:
        args: list[Any] = []
        for a in call.args:
            v = self.ev(a)
            if isinstance(a, ast.Starred) and isinstance(v, SeqT):
                args.extend(v.items)
            else:
                args.append(v)
        kwargs = {kw.arg: self.ev(kw.value) for kw in call.keywords if kw.arg}
        return args, kwargs

    def op_node(self, label: str, op_type: str, inputs: list[TV], at: ast.AST, width: int | None = None) -> TV:
        nid = self.gb.op_id(self.prefix, label)
        self.gb.add_node(
            DraftNode(nid, label, op_type, "op", self.prefix or None, self.inst.repeat_count if self.inst else 1,
                      source_forward=SourceLoc(file=self.mod.rel, line=at.lineno, col=at.col_offset),
                      owner_inst=self.inst)
        )
        for t in inputs:
            self.gb.connect(t, nid)
        if width is None and inputs and op_type in _WIDTH_KEEP_OPS:
            width = inputs[0].width
        return self.gb.new_tv({nid}, width)

    def call(self, e: ast.Call) -> Any:
        f = e.func
        # ---- nn.Dense(64)(x) / layers.Conv2D(32, 3)(x): build the layer, then call it
        if isinstance(f, ast.Call):
            target = self.ev(f)
            args, kwargs = self._args(e)
            return self.apply(target, args, kwargs, e)
        # ---- self.param("w", init, shape) inside @nn.compact
        if (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "self"
                and self.has_self and f.attr in ("param", "variable") and self.fw == "flax" and self.inst is not None):
            nm = self.static.eval(e.args[0]) if e.args else V()
            if nm.known and isinstance(nm.value, str) and f.attr == "param":
                attr = nm.value
                loc = SourceLoc(file=self.mod.rel, line=e.lineno, col=e.col_offset)
                self.inst.param_attrs.setdefault(attr, (loc, "Parameter"))
                shape = self.ev(e.args[2]) if len(e.args) > 2 else V()
                shape = shape if isinstance(shape, V) else V()
                dims = shape.value if shape.known and isinstance(shape.value, list | tuple) else None
                n = 1
                for d in dims or [None]:
                    n = n * d if isinstance(n, int) and isinstance(d, int) and not isinstance(d, bool) else None  # type: ignore[assignment]
                self.inst.param_counts.setdefault(attr, n)
                nid = self.inst.child_id(attr)
                self.gb.add_node(DraftNode(nid, attr, "Parameter", "param", self.inst.id or None,
                                           self.inst.repeat_count, None, loc, None, "params_only"))
                return self.gb.new_tv({nid}, dims[-1] if dims and isinstance(dims[-1], int) else None)
            return V()
        # ---- self.<x>(...)
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "self" and self.has_self:
            target = self.self_attr(f.attr, f)
            args, kwargs = self._args(e)
            return self.apply(target, args, kwargs, e)
        # ---- <expr>.method(...)
        if isinstance(f, ast.Attribute):
            base = self.ev(f.value)
            if isinstance(base, TV):
                return self.tensor_method(base, f.attr, e, f.value)
            if isinstance(base, SeqModel):
                args, kwargs = self._args(e)
                if f.attr == "add" and args and isinstance(args[0], ModRef) and args[0].inst is not None:
                    base.layers.append(args[0].inst)
                return V()
            if isinstance(base, ModRef):
                args, kwargs = self._args(e)
                if f.attr in ("forward", "__call__", "call") and base.inst is not None:
                    return self.fx.call_module(base.inst, args, kwargs, e, self.mod)
                if base.inst is not None and f.attr in base.inst.children:  # self.transformer.wte(idx)
                    return self.apply(ModRef(base.inst.children[f.attr]), args, kwargs, e)
                return V()
            if isinstance(base, SeqT):
                args, kwargs = self._args(e)
                if f.attr == "append" and args:
                    base.items.append(args[0])
                    return V(None, "literal")
                if f.attr == "pop":
                    return base.items.pop() if base.items else V()
                if f.attr in ("extend",) and args and isinstance(args[0], SeqT):
                    base.items.extend(args[0].items)
                return V()
        # ---- local name bound to a module / function
        if isinstance(f, ast.Name) and f.id in self.env:
            target = self.env[f.id]
            if isinstance(target, ModRef | FuncRef):
                args, kwargs = self._args(e)
                return self.apply(target, args, kwargs, e)
        q = self.fx.index.qualname(self.mod, f)
        if q in INPUT_REFS:
            nm = next((kw.value for kw in e.keywords if kw.arg == "name"), None)
            v = self.static.eval(nm) if nm is not None else V()
            return self.new_input(v.value if v.known and isinstance(v.value, str) else "input",
                                  _shape_last(self, e), self.mod, e)
        if q in ("keras.Model", "keras.Functional") and self.builder:
            args, kwargs = self._args(e)
            outs = kwargs.get("outputs", args[1] if len(args) > 1 else None)
            self.fx.connect_output(outs)
            return V()
        made = self.construct(q, e) if q and not q.startswith("torch.") or (
            q and q.startswith("torch.nn.") and layer_info(q) is not None) else None
        if made is None and q and self.fx.index.class_for(q) is not None and self.fw != "torch":
            made = self.construct(q, e)
        if made is not None:
            return made
        args, kwargs = self._args(e)
        tensors = [t for a in [*args, *kwargs.values()] for t in _tensors_in(a)]
        if q in ("torch.utils.checkpoint.checkpoint", "torch.utils.checkpoint.checkpoint_sequential") and args:
            return self.apply(args[0], args[1:], {k: v for k, v in kwargs.items() if k != "use_reentrant"}, e)
        if isinstance(f, ast.Name) and f.id == "print":
            if tensors and self.fw in ("flax", "nnx"):
                self.lint("FORWARD_PRINT", "warning", "export", e,
                          "print() of an array inside __call__() runs once at trace time under jax.jit and shows "
                          "a tracer, not values.", "Use jax.debug.print(...) instead.")
            elif tensors and self.fw == "keras":
                self.lint("FORWARD_PRINT", "warning", "export", e,
                          "print() of a tensor inside call() runs only while the graph is traced "
                          "(tf.function / jit) and prints symbolic tensors.", "Use keras.ops / tf.print instead.")
            elif tensors:
                self.lint("FORWARD_PRINT", "warning", "export", e,
                          "print() of a tensor inside forward() forces a host sync and breaks graph capture.",
                          "Remove it or guard with a debug flag outside compiled regions.")
            return V(None, "literal")
        if q:
            tail = q.rsplit(".", 1)[-1]
            if q.startswith("torch."):
                if tail in INPLACE_FUNCTIONAL and tensors:
                    return self.fx._mutate(tensors[0], e, self.mod, q.replace("torch.nn.functional.", "F."))
                if tail in FUNCTIONAL_OPS and tensors:
                    label = ("F." if ".functional." in q else "torch.") + tail
                    out = self.op_node(label, FUNCTIONAL_OPS[tail], tensors, e)
                    ip = kwargs.get("inplace")
                    if isinstance(ip, V) and ip.value is True:
                        mut = self.fx._mutate(tensors[0], e, self.mod, label + "(inplace=True)")
                        return TV(out.producers, mut.tid, mut.ver)
                    if tail in ("chunk", "split", "unbind"):
                        return out
                    return out
                if tail in ("chunk", "split", "unbind", "unsqueeze", "squeeze", "where", "zeros_like",
                            "ones_like", "randn_like", "clamp", "sigmoid", "exp", "sin", "cos", "rsqrt",
                            "mean", "sum", "einsum") or tensors:
                    return self.gb.new_tv(set().union(*[t.producers for t in tensors])) if tensors else self.gb.new_tv(set())
                return self.gb.new_tv(set()) if tail[:1].islower() else V()
            if q.startswith(("tensorflow.", "keras.", "jax.", "flax.")):
                return self.framework_op(q, tail, tensors, e)
            if q.startswith("einops.") and tensors:
                return self.op_node(tail, "Reshape", tensors[:1], e)
            fn = self.fx.index.function_for(q)
            if fn is not None:
                return self.apply(FuncRef(fn[0], fn[1], None), args, kwargs, e)
        if isinstance(f, ast.Name) and f.id in ("len", "isinstance", "range", "int", "float", "min", "max", "getattr", "hasattr", "tuple", "list"):
            if f.id in ("tuple", "list") and args and isinstance(args[0], SeqT):
                return args[0]
            return self.static.eval(e) if not tensors else V()
        if tensors:
            label = self.mod.segment(f) if not isinstance(f, ast.Lambda) else "lambda"
            if self.inst is not None:
                self.gb.opaque_owner.add(self.inst.id)
            return self.op_node(label[:40], "Function", tensors, e)
        return V()

    def framework_op(self, q: str, tail: str, tensors: list[TV], e: ast.Call) -> Any:
        """tf.* / keras.ops.* / jnp.* / jax.nn.* / flax.linen.<fn> calls, mapped to the torch op types."""
        if q in FRAMEWORK_HOST_SYNC and tensors:
            self.lint("FORWARD_HOST_SYNC", "warning", "export", e,
                      f"`{q}` inside {profile(self.fw).call}() copies device data to the host and breaks "
                      "tf.function / jax.jit tracing.", "Keep values as arrays; compute scalars outside the model.")
            return V()
        if tail in ("shape", "rank", "ndim", "size", "int_shape", "get_shape", "static_shape", "dtype"):
            return V()
        key = FRAMEWORK_OP_ALIASES.get(tail)
        if key in FUNCTIONAL_OPS and tensors:
            op = FUNCTIONAL_OPS[key]
            w = tensors[0].width if op in _WIDTH_KEEP_OPS else None
            return self.op_node(_short(q), op, tensors, e, w)
        if tensors:
            w = tensors[0].width if len(tensors) == 1 and tail not in _RESHAPING else None
            return self.gb.new_tv(set().union(*[t.producers for t in tensors]), w)
        return self.gb.new_tv(set()) if tail[:1].islower() else V()

    def apply(self, target: Any, args: list[Any], kwargs: dict[str, Any], at: ast.Call) -> Any:
        if isinstance(target, SeqModel):
            v = args[0] if args else V()
            for c in target.layers:
                v = self.fx.call_module(c, [v], {}, at, self.mod)
            return v
        if isinstance(target, ModRef):
            if target.inst is not None:
                return self.fx.call_module(target.inst, args, kwargs, at, self.mod)
            if target.seq is not None:  # nn.Sequential slice
                v = args[0] if args else V()
                for c in target.seq:
                    v = self.fx.call_module(c, [v], {}, at, self.mod)
                return v
        if isinstance(target, FuncRef):
            if isinstance(target.fdef, ast.Lambda):
                sub = ForwardExec(self.fx.index, self.fx.configs, self.gb, self.fx.depth + 1)
                fr = Frame(sub, self.mod, self.inst, self.has_self)
                fr.env.update(self.env)
                for p, a in zip([x.arg for x in target.fdef.args.args], args, strict=False):
                    fr.set(p, a)
                return fr.ev(target.fdef.body)
            sub = ForwardExec(self.fx.index, self.fx.configs, self.gb, self.fx.depth + 1)
            inst = target.bound_self if target.bound_self is not None else self.inst
            fr_target = FuncRef(target.mod, target.fdef, target.bound_self)
            if target.bound_self is None and target.fdef in self.locals_fn.values():
                # nested closure: share env
                pass
            return sub.invoke(fr_target, args, kwargs, inst)
        tensors = [t for a in [*args, *kwargs.values()] for t in _tensors_in(a)]
        if tensors:
            if self.inst is not None:
                self.gb.opaque_owner.add(self.inst.id)
            return self.op_node("call", "Function", tensors, at)
        return V()

    def tensor_method(self, base: TV, m: str, e: ast.Call, recv: ast.expr) -> Any:
        args, kwargs = self._args(e)
        if m in HOST_SYNC_METHODS:
            where = profile(self.fw).call
            breaks = "torch.compile/export graphs" if self.fw == "torch" else "tf.function / jax.jit tracing"
            self.lint(
                "FORWARD_HOST_SYNC", "warning", "export", e,
                f"`.{m}()` inside {where}() forces a device->host sync and breaks {breaks}.",
                f"Keep values as tensors; compute scalars outside {where}().",
            )
            return V()
        if m in SHAPE_METHODS:
            return V()
        if m.endswith("_") and not m.startswith("__"):
            out = self.fx._mutate(base, e, self.mod, f".{m}()")
            if isinstance(recv, ast.Name):
                self.set(recv.id, out)
            return out
        others = [t for a in [*args, *kwargs.values()] for t in _tensors_in(a)]
        if m in ("add", "mul", "sub", "div", "matmul", "bmm") and others:
            label = {"add": "Add", "mul": "Mul", "sub": "Sub", "div": "Div"}.get(m, "MatMul")
            return self.op_node(label, label, [base, *others], e)
        if m in TENSOR_METHOD_OPS:
            w = None
            if m in ("reshape", "view") and args:  # x.reshape(B, -1, x.shape[-1]) keeps a known feature size
                last = args[-1]
                if isinstance(last, SeqT) and last.items:
                    last = last.items[-1]
                if isinstance(last, V) and last.known and isinstance(last.value, int) and last.value > 0:
                    w = last.value
                elif isinstance(last, V) and last.known and isinstance(last.value, tuple | list) and last.value:
                    w = last.value[-1] if isinstance(last.value[-1], int) and last.value[-1] > 0 else None
            return self.op_node(m, TENSOR_METHOD_OPS[m], [base, *others], e, w)
        if m in PASS_THROUGH_METHODS or True:
            prods = set(base.producers)
            for o in others:
                prods |= o.producers
            return self.gb.new_tv(prods, base.width if m in _ELEMENTWISE_METHODS else None)


_WIDTH_KEEP_OPS = {"Activation", "Softmax", "Dropout", "Norm", "BatchNorm", "Pool", "Upsample", "Identity"}
_RESHAPING = {"reshape", "transpose", "flatten", "concatenate", "concat", "stack", "einsum", "matmul", "dot",
              "expand_dims", "moveaxis", "swapaxes", "split", "tile", "repeat", "broadcast_to", "one_hot", "take"}
_ELEMENTWISE_METHODS = {"astype", "float", "half", "bfloat16", "to", "type_as", "clone", "detach", "neg", "exp",
                        "pow", "clamp", "abs", "masked_fill", "add", "sub", "mul", "div", "sqrt", "rsqrt"}
_SHORT = (("tensorflow.nn.", "tf.nn."), ("tensorflow.math.", "tf.math."), ("tensorflow.", "tf."), ("keras.ops.", "ops."),
          ("keras.activations.", "activations."), ("jax.numpy.", "jnp."), ("jax.nn.", "jax.nn."), ("jax.lax.", "lax."),
          ("flax.linen.", "nn."), ("flax.nnx.", "nnx."), ("jax.", "jax."))


def _short(q: str) -> str:
    for pre, short in _SHORT:
        if q.startswith(pre):
            return short + q[len(pre):]
    return q


def _snake(name: str) -> str:
    """Keras' default layer naming: ``MultiHeadAttention`` -> ``multi_head_attention``."""
    import re

    s = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z])([A-Z])", r"\1_\2", s).lower()


def _shape_last(fr: Frame, call: ast.Call) -> int | None:
    """Last dim of ``keras.Input(shape=(..., d))``."""
    shape = next((kw.value for kw in call.keywords if kw.arg in ("shape", "batch_shape")), None)
    if shape is None and call.args:
        shape = call.args[0]
    v = fr.static.eval(shape) if shape is not None else V()
    if v.known and isinstance(v.value, list | tuple) and v.value and isinstance(v.value[-1], int):
        return v.value[-1]
    return None


def _indexes_last_axis(sl: ast.expr) -> bool:
    """``x[..., :d]`` changes the feature size; ``x[:, -1]`` / ``x[:n]`` keep it."""
    if isinstance(sl, ast.Tuple) and any(isinstance(el, ast.Constant) and el.value is Ellipsis for el in sl.elts):
        last = sl.elts[-1]
        return not (isinstance(last, ast.Slice) and last.lower is None and last.upper is None)
    return False


def _int(inst: Inst, *keys: str) -> int | None:
    for k in keys:
        v = inst.params.get(k)
        if v is not None and v.known:
            x = v.value
            if isinstance(x, list | tuple) and x and isinstance(x[-1], int):
                x = x[-1]
            if isinstance(x, int) and not isinstance(x, bool):
                return x
    return None


def out_width(inst: Inst, w: int | None) -> int | None:
    """Feature size a layer produces (last dim; channels-last for Keras / Flax)."""
    if inst.layer is None:
        return None
    op = inst.layer.op_type
    if op == "Linear":
        return _int(inst, "units", "features", "out_features", "output_shape")
    if op in ("Conv", "ConvTranspose"):
        if inst.label.startswith("Depthwise"):
            dm = _int(inst, "depth_multiplier") or 1
            return w * dm if w else None
        return _int(inst, "filters", "features", "out_features", "out_channels")
    if op == "Embedding":
        return _int(inst, "output_dim", "features", "embedding_dim")
    if op == "Attention":
        return _int(inst, "output_shape", "out_features") or w
    if op == "RNN":
        if inst.label == "Bidirectional":
            return None
        return _int(inst, "units", "features", "hidden_features", "hidden_size")
    if op in _WIDTH_KEEP_OPS or op in ("Add", "Sub", "Mul", "Pad"):
        return w
    return None


def _is_staticmethod(fdef: ast.AST) -> bool:
    for d in getattr(fdef, "decorator_list", []):
        name = d.attr if isinstance(d, ast.Attribute) else getattr(d, "id", "")
        if name == "staticmethod":
            return True
    return False


def _is_plain_ref(e: ast.expr) -> bool:
    return isinstance(e, ast.Name) or (
        isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name) and e.value.id != "self"
    )


def _names(t: ast.expr) -> list[str]:
    if isinstance(t, ast.Name):
        return [t.id]
    if isinstance(t, ast.Tuple | ast.List):
        return [n for x in t.elts for n in _names(x)]
    return []


__all__ = ["UNKNOWN", "ForwardExec", "GraphBuilder", "DraftNode", "Frame", "TV", "out_width"]

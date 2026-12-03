"""Builds the static module-instance tree from ``__init__`` declarations.

Handles direct layer assignments, nested custom modules (with constructor-argument binding),
``nn.Sequential`` / ``nn.ModuleList`` / ``nn.ModuleDict`` (literal, comprehension and
append-loop forms), ``nn.Parameter`` attributes and plain-list module containers.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field, replace
from typing import Any

from archlens.analyzers.tier1_ast.catalog import TORCH_LAYERS, LayerInfo, layer_info
from archlens.analyzers.tier1_ast.frameworks import profile
from archlens.analyzers.tier1_ast.indexer import ClassInfo, PyModule, RepoIndex
from archlens.analyzers.tier1_ast.values import (
    UNKNOWN,
    ClassRef,
    ConfigLoader,
    DataclassInst,
    Evaluator,
    V,
    _Opaque,
    mapping_items,
)
from archlens.ir.schema import SourceLoc

MAX_DEPTH = 24
MAX_UNROLL = 64


_UNRESOLVED = "\x00unresolved"  # ChildSpec name marking a sequence element static analysis can't follow


@dataclass(frozen=True, eq=False)
class ModuleExpr(_Opaque):
    """A module constructed into a local variable (``downsample = nn.Sequential(...)``), kept unbuilt so it
    can be instantiated where it is finally assigned, possibly inside another module's ``__init__``."""

    expr: ast.expr
    env: dict[str, V]
    self_env: dict[str, V]
    mod: PyModule


@dataclass
class ChildSpec:
    """A module-producing expression plus the env it must be evaluated in."""

    expr: ast.expr
    env: dict[str, V]
    repeat: int = 1
    name: str | None = None  # explicit name (ModuleDict / OrderedDict)
    self_env: dict[str, V] | None = None  # the owner's attributes when the spec was queued (self.inplanes)
    list_vars: dict[str, list[ChildSpec]] | None = None  # lists it refers to, as they were then (*stage)


@dataclass
class Inst:
    id: str
    attr: str
    label: str
    op_type: str
    kind: str  # module | container | op | param ...
    class_ref: str | None
    parent: Inst | None
    repeat_count: int = 1
    editability: str = "params_only"
    source_init: SourceLoc | None = None
    params: dict[str, V] = field(default_factory=dict)
    children: dict[str, Inst] = field(default_factory=dict)
    cls: ClassInfo | None = None
    layer: LayerInfo | None = None
    container: str | None = None  # Sequential | ModuleList | ModuleDict | list | dict
    collapsed: bool = False  # repeated child collapsed to instance "0"
    unregistered: bool = False  # plain python list/dict container
    self_env: dict[str, V] = field(default_factory=dict)
    param_attrs: dict[str, tuple[SourceLoc, str]] = field(default_factory=dict)
    param_counts: dict[str, int | None] = field(default_factory=dict)
    opaque: bool = False  # unknown / external module
    has_super_init: bool = True
    in_width: int | None = None  # last-dim size of the first input seen (Keras/Flax layers infer it)
    lazy_unused: bool = False  # Keras / Flax layer never called: its weights are never created
    framework: str = "torch"
    unresolved: bool = False  # built from a sequence static analysis could not follow: its count is unknown

    def child_id(self, name: str) -> str:
        return f"{self.id}.{name}" if self.id else name

    def walk(self):
        yield self
        for c in self.children.values():
            yield from c.walk()


class TreeBuilder:
    def __init__(self, index: RepoIndex, configs: ConfigLoader):
        self.index = index
        self.configs = configs
        self._stack: list[str] = []

    # --------------------------------------------------------------- public
    def build_root(self, ci: ClassInfo, call_args: list[V], call_kwargs: dict[str, V]) -> Inst:
        root = Inst(
            id="",
            attr="",
            label=ci.name,
            op_type=ci.name,
            kind="module",
            class_ref=ci.key,
            parent=None,
            cls=ci,
            source_init=SourceLoc(file=ci.module.rel, line=ci.node.lineno, col=ci.node.col_offset),
        )
        self._build_custom(root, ci, call_args, call_kwargs)
        return root

    # ---------------------------------------------------------- custom modules
    def bind_init(
        self, ci: ClassInfo, call_args: list[V], call_kwargs: dict[str, V]
    ) -> tuple[dict[str, V], ClassInfo | None, ast.FunctionDef | None]:
        if ci.framework == "flax":
            return self._bind_fields(ci, call_args, call_kwargs), None, None
        found = self.index.mro_method(ci, "__init__")
        if found is None:
            return {}, None, None
        owner, fn = found
        env: dict[str, V] = {}
        ev = Evaluator(self.index, owner.module, {}, self.configs)
        a = fn.args
        positional = [p.arg for p in a.posonlyargs + a.args][1:]  # drop self
        defaults = a.defaults
        offset = len(positional) - len(defaults)
        for i, name in enumerate(positional):
            if i >= offset:
                d = defaults[i - offset]
                dv = ev.eval(d)
                env[name] = V(dv.value, "default_arg" if dv.prov == "literal" else dv.prov, dv.ref, dv.expr, dv.config_key)
            else:
                env[name] = V(expr=name)
            ann = (a.posonlyargs + a.args)[i + 1].annotation
            if ann is not None and not env[name].known:
                dc = self.index.class_for(self.index.qualname(owner.module, ann))
                if dc is not None and dc.is_dataclass:
                    env[name] = V(ev.make_dataclass(dc, None), "dataclass", f"{dc.module.rel}:{dc.node.lineno}")
                elif dc is not None and not dc.is_module:
                    obj = ev.make_object(dc, None)
                    if obj is not None:
                        env[name] = V(obj, "default_arg", f"{dc.module.rel}:{dc.node.lineno}")
        for kwarg, d in zip(a.kwonlyargs, a.kw_defaults, strict=False):
            if d is not None:
                dv = ev.eval(d)
                env[kwarg.arg] = V(dv.value, "default_arg" if dv.prov == "literal" else dv.prov, dv.ref, dv.expr, dv.config_key)
            else:
                env[kwarg.arg] = V(expr=kwarg.arg)
        extra_kwargs: dict[str, V] = {}
        for i, v in enumerate(call_args):
            if i < len(positional):
                env[positional[i]] = v
        for k, v in call_kwargs.items():
            if k in env or k in positional:
                env[k] = v
            else:
                extra_kwargs[k] = v
        if a.kwarg is not None:
            from archlens.analyzers.tier1_ast.values import DictV

            env[a.kwarg.arg] = V(DictV(extra_kwargs), "expression")
        return env, owner, fn

    def _bind_fields(self, ci: ClassInfo, call_args: list[V], call_kwargs: dict[str, V]) -> dict[str, V]:
        """flax.linen modules are dataclasses: annotated class fields are the constructor args."""
        env: dict[str, V] = {}
        order: list[str] = []
        for c in reversed(self.index.mro_classes(ci)):
            ev = Evaluator(self.index, c.module, {}, self.configs)
            for st in c.node.body:
                if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
                    name = st.target.id
                    if name in ("parent", "name") or _is_classvar(st.annotation):
                        continue
                    if name not in order:
                        order.append(name)
                    if st.value is not None and not _is_field_call(st.value):
                        dv = ev.eval(st.value)
                        env[name] = V(dv.value, "default_arg" if dv.prov == "literal" else dv.prov, dv.ref, dv.expr, dv.config_key)
                    elif name not in env:
                        env[name] = V(expr=name)
        for i, v in enumerate(call_args):
            if i < len(order):
                env[order[i]] = v
        for k, v in call_kwargs.items():
            if k in order:
                env[k] = v
        return env

    def _build_custom(
        self, inst: Inst, ci: ClassInfo, call_args: list[V], call_kwargs: dict[str, V]
    ) -> None:
        if ci.key in self._stack or len(self._stack) > MAX_DEPTH:
            inst.opaque = True
            return
        self._stack.append(ci.key)
        try:
            inst.framework = ci.framework
            env, owner, fn = self.bind_init(ci, call_args, call_kwargs)
            inst.params = {k: v for k, v in env.items() if not isinstance(v.value, DataclassInst)}
            for k, v in env.items():
                if isinstance(v.value, DataclassInst):
                    for fk, fv in v.value.fields.items():
                        inst.params[f"{k}.{fk}"] = fv
            if ci.framework == "flax":
                inst.self_env.update(env)  # fields are read as self.<name> in setup() / __call__()
                setup = self.index.mro_method(ci, "setup")
                if setup is not None:
                    saved_locals = getattr(self, "_local_modules", {})
                    self._local_modules = {}
                    _InitExec(self, inst, setup[0].module, {}).run(setup[1].body)
                    self._local_modules = saved_locals
                return
            if fn is None or owner is None:
                return
            inst.has_super_init = _has_super_init(fn)
            for c in self.index.mro_classes(ci):  # class attributes read as self.expansion
                for st in c.node.body:
                    t = st.targets[0] if isinstance(st, ast.Assign) and len(st.targets) == 1 else \
                        st.target if isinstance(st, ast.AnnAssign) and st.value is not None else None
                    if isinstance(t, ast.Name) and t.id not in inst.self_env:
                        found = self.index.class_attr(ci, t.id)
                        v = Evaluator(self.index, found[0].module, {}, self.configs).eval(found[1]) if found else V()
                        if v.known:
                            inst.self_env[t.id] = v
            saved_locals = getattr(self, "_local_modules", {})
            self._local_modules = {}  # scope `layer = nn.X(...)` bindings to this __init__
            ex = _InitExec(self, inst, owner.module, env)
            ex.run(fn.body)
            if ci.framework == "keras":  # weights / sublayers created lazily in build(input_shape)
                build = self.index.mro_method(ci, "build")
                if build is not None:
                    _InitExec(self, inst, build[0].module, {}).run(build[1].body)
            self._local_modules = saved_locals
            self._super_inits(inst, owner, ex)
        finally:
            self._stack.pop()

    def _super_inits(self, inst: Inst, owner: ClassInfo, ex: _InitExec, depth: int = 0) -> None:
        """``super().__init__(...)``: run a local base class's ``__init__`` (and its own super calls); for an
        ``nn.Sequential`` / ``nn.ModuleList`` base, the arguments are the module's children."""
        for parent_call in ex.super_calls:
            base = next((self.index.classes[b] for b in owner.base_refs if b in self.index.classes), None)
            if base is not None and base.is_module and depth < MAX_DEPTH:
                pargs = [_arg_value(ex.ev, self, x, ex.mod) for x in parent_call.args]
                pkw = {kw.arg: _arg_value(ex.ev, self, kw.value, ex.mod) for kw in parent_call.keywords if kw.arg}
                penv, powner, pfn = self.bind_init(base, pargs, pkw)
                if pfn is not None and powner is not None:
                    sub = _InitExec(self, inst, powner.module, penv)
                    sub.run(pfn.body)
                    self._super_inits(inst, powner, sub, depth + 1)
                continue
            info = next((layer_info(b) for b in owner.base_refs if layer_info(b) is not None), None)
            if info is not None and info.container and parent_call.args:
                specs: list[ChildSpec] = []
                for a in parent_call.args:  # class MLP(nn.Sequential): ... super().__init__(*layers)
                    specs.extend(ex._seq(a))
                self.add_specs(inst, [sp for sp in specs if _spec_is_module(self, sp, ex.mod)], ex.mod)

    # ------------------------------------------------------------- children
    def make_child(
        self, parent: Inst, name: str, expr: ast.expr, env: dict[str, V], mod: PyModule, repeat: int = 1,
        self_env: dict[str, V] | None = None, list_vars: dict[str, list[ChildSpec]] | None = None,
    ) -> Inst | None:
        ev = Evaluator(self.index, mod, env, self.configs, parent.self_env if self_env is None else self_env)
        while isinstance(expr, ast.IfExp):
            # self.ffn = MLP(...) if layer_id < n_dense else MoE(...)   /   Expert(...) if ok else None
            t = ev.eval(expr.test)
            if t.known:
                expr = expr.body if t.value else expr.orelse
            else:  # undecidable: show the branch that builds a module
                expr = expr.body if isinstance(expr.body, ast.Call | ast.IfExp) else expr.orelse
        if isinstance(expr, ast.Constant) and expr.value is None:
            return None
        loc = SourceLoc(file=mod.rel, line=expr.lineno, col=expr.col_offset)
        rep = parent.repeat_count * max(1, repeat)
        if isinstance(expr, ast.Call):
            q = self.index.qualname(mod, expr.func)
            if q in INPUT_REFS:
                return None  # keras.Input inside a Sequential list: an input spec, not a layer
            preset: dict[str, V] = {}
            if layer_info(q) is None and self.index.class_for(q) is None:
                fv = ev.eval(expr.func)  # norm_layer(64), block(...): a class held in a variable
                if isinstance(fv.value, ClassRef):
                    q, preset = fv.value.q, dict(fv.value.kwargs)
            info = layer_info(q)
            if info is not None and info.container:
                cont = Inst(
                    id=parent.child_id(name), attr=name, label=q.rsplit(".", 1)[-1], op_type="Container",
                    kind="container", class_ref=q, parent=parent, repeat_count=rep,
                    editability="editable", source_init=loc, container=q.rsplit(".", 1)[-1],
                )
                cont.self_env = dict(ev.self_env or {})  # nn.Sequential(conv1x1(self.inplanes, ...))
                self._fill_container(cont, expr, env, mod, list_vars)
                return cont
            if info is not None:
                leaf = Inst(
                    id=parent.child_id(name), attr=name, label=q.rsplit(".", 1)[-1], op_type=info.op_type,
                    kind="module", class_ref=q, parent=parent, repeat_count=rep,
                    editability="managed" if mod.in_managed_region(expr.lineno) else "editable",
                    source_init=loc, layer=info,
                )
                leaf.params = {**preset, **bind_layer_params(info, expr, ev)}
                leaf.framework = _fw(q)
                if info.op_type == "TransformerStack":
                    self._expand_transformer_stack(leaf, expr, env, mod)
                return leaf
            ci = self.index.class_for(q)
            if ci is not None and ci.is_module:
                child = Inst(
                    id=parent.child_id(name), attr=name, label=ci.name, op_type=ci.name, kind="module",
                    class_ref=ci.key, parent=parent, repeat_count=rep, source_init=loc, cls=ci,
                    editability="managed" if mod.in_managed_region(expr.lineno) else "editable",
                )
                cargs = []
                ckw: dict[str, V] = dict(preset)
                for a in expr.args:
                    if isinstance(a, ast.Starred):
                        continue
                    cargs.append(_arg_value(ev, self, a, mod))
                for kw in expr.keywords:
                    if kw.arg:
                        ckw[kw.arg] = _arg_value(ev, self, kw.value, mod)
                    else:
                        ckw.update(dict(mapping_items(ev.eval(kw.value))))
                self._build_custom(child, ci, cargs, ckw)
                return child
            if ci is not None:
                return None  # a local non-module class (e.g. a config object)
            if q and q.rsplit(".", 1)[-1][:1].isupper():
                # External / unknown module class (e.g. timm Mlp): opaque node.
                label = q.rsplit(".", 1)[-1]
                if label[:1].isupper():
                    return Inst(
                        id=parent.child_id(name), attr=name, label=label, op_type="External",
                        kind="module", class_ref=q, parent=parent, repeat_count=rep,
                        source_init=loc, opaque=True,
                        params={kw.arg: ev.eval(kw.value) for kw in expr.keywords if kw.arg},
                    )
            # A factory function returning a module: inline its return expression.
            fn = self.index.function_for(q)
            if fn is not None:
                fmod, fdef = fn
                rets = [i for i, st in enumerate(fdef.body) if isinstance(st, ast.Return)]
                if (len(rets) == 1 and rets[0] > 0 and isinstance(fdef.body[rets[0]].value, ast.Call)
                        and len(self._stack) <= MAX_DEPTH):
                    # def make_layers(cfg): layers = []; for v in cfg: layers += [...]; return nn.Sequential(*layers)
                    fenv = _bind_function(ev, fdef, expr, Evaluator(self.index, fmod, {}, self.configs))
                    scratch = Inst(id=parent.id, attr="", label="", op_type="", kind="module", class_ref=None,
                                   parent=None)
                    sub = _InitExec(self, scratch, fmod, fenv)
                    sub.run(fdef.body[:rets[0]])
                    return self.make_child(parent, name, fdef.body[rets[0]].value, sub.env, fmod, repeat,
                                           None, sub.list_vars)  # type: ignore[arg-type]
                ret = next((s.value for s in ast.walk(fdef) if isinstance(s, ast.Return) and s.value), None)
                if ret is not None and isinstance(ret, ast.Call):
                    fenv = _bind_function(ev, fdef, expr, Evaluator(self.index, fmod, {}, self.configs))
                    return self.make_child(parent, name, ret, fenv, fmod, repeat)  # self_env: not in a function
        return None

    def _expand_transformer_stack(self, leaf: Inst, call: ast.Call, env: dict[str, V], mod: PyModule) -> None:
        """nn.TransformerEncoder(layer, num_layers=N[, norm]) -> layers.0 (xN) [+ norm]."""
        layer_expr = call.args[0] if call.args else next(
            (k.value for k in call.keywords if k.arg in ("encoder_layer", "decoder_layer")), None
        )
        local_modules: dict[str, tuple[ast.expr, dict[str, V]]] = getattr(self, "_local_modules", {})
        if isinstance(layer_expr, ast.Name) and layer_expr.id in local_modules:
            layer_expr, layer_env = local_modules[layer_expr.id]
        else:
            layer_env = env
        n = leaf.params.get("num_layers")
        count = n.value if n is not None and n.known and isinstance(n.value, int) else 1
        if isinstance(layer_expr, ast.Call):
            cont = Inst(
                id=leaf.child_id("layers"), attr="layers", label="ModuleList", op_type="Container",
                kind="container", class_ref="torch.nn.ModuleList", parent=leaf,
                repeat_count=leaf.repeat_count, editability="params_only", source_init=leaf.source_init,
                container="ModuleList",
            )
            child = self.make_child(cont, "0", layer_expr, layer_env, mod, max(1, count))
            if child is not None:
                child.collapsed = count > 1
                cont.children["0"] = child
                leaf.children["layers"] = cont
        norm = next((k.value for k in call.keywords if k.arg == "norm"), call.args[2] if len(call.args) > 2 else None)
        if isinstance(norm, ast.Call):
            nchild = self.make_child(leaf, "norm", norm, env, mod)
            if nchild is not None:
                leaf.children["norm"] = nchild
        leaf.editability = "params_only"

    def _fill_container(self, cont: Inst, call: ast.Call, env: dict[str, V], mod: PyModule,
                        list_vars: dict[str, list[ChildSpec]] | None = None) -> None:
        specs: list[ChildSpec] = []
        for a in call.args:
            specs.extend(self.expand_module_seq(a, env, mod, cont, list_vars))
        for kw in call.keywords:
            if kw.arg == "modules":
                specs.extend(self.expand_module_seq(kw.value, env, mod, cont, list_vars))
        if any(sp.name == _UNRESOLVED for sp in specs):
            cont.unresolved = True
            specs = [sp for sp in specs if sp.name != _UNRESOLVED]
        self.add_specs(cont, specs, mod)

    def add_specs(self, cont: Inst, specs: list[ChildSpec], mod: PyModule) -> None:
        idx = len(cont.children)
        for spec in specs:
            name = spec.name if spec.name is not None else str(idx)
            if spec.name == _UNRESOLVED:
                cont.unresolved = True
                continue
            child = self.make_child(cont, name, spec.expr, spec.env, mod, spec.repeat, spec.self_env, spec.list_vars)
            if child is None and isinstance(spec.expr, ast.Call) and self.index.qualname(mod, spec.expr.func) \
                    not in INPUT_REFS:
                cont.unresolved = True  # an element we could not build (*build_blocks()): count unknown, not 0
            if child is not None:
                if spec.repeat > 1:
                    child.collapsed = True
                cont.children[name] = child
            idx += spec.repeat if spec.name is None else 1

    def expand_module_seq(
        self, expr: ast.expr, env: dict[str, V], mod: PyModule, owner: Inst, list_vars: dict[str, list[ChildSpec]] | None = None
    ) -> list[ChildSpec]:
        """Expand an expression denoting a sequence of modules into ChildSpecs."""
        ev = Evaluator(self.index, mod, env, self.configs, owner.self_env)
        if isinstance(expr, ast.Starred):
            return self.expand_module_seq(expr.value, env, mod, owner, list_vars)
        if isinstance(expr, ast.IfExp):  # [conv, bn] if batch_norm else [conv]
            t = ev.eval(expr.test)
            branch = (expr.body if t.value else expr.orelse) if t.known else expr.body
            return self.expand_module_seq(branch, env, mod, owner, list_vars)
        if isinstance(expr, ast.List | ast.Tuple):
            out: list[ChildSpec] = []
            for e in expr.elts:
                out.extend(self.expand_module_seq(e, env, mod, owner, list_vars))
            return out
        if isinstance(expr, ast.Dict):
            out = []
            for k, v in zip(expr.keys, expr.values, strict=False):
                kv = ev.eval(k) if k is not None else V()
                if kv.known:
                    out.append(ChildSpec(v, dict(env), 1, str(kv.value)))
            return out
        if isinstance(expr, ast.ListComp | ast.GeneratorExp) and len(expr.generators) == 1:
            gen = expr.generators[0]
            count, values = _range_values(gen.iter, ev)
            if count is None:
                return [ChildSpec(expr.elt, dict(env), 1)]
            loop_names = _target_names(gen.target)
            uses_loop_var = any(
                isinstance(n, ast.Name) and n.id in loop_names for n in ast.walk(expr.elt)
            )
            if uses_loop_var and count <= MAX_UNROLL:
                out = []
                for v in values:
                    e2 = dict(env)
                    for ln in loop_names:
                        e2[ln] = V(v, "expression")
                    out.append(ChildSpec(expr.elt, e2, 1))
                return out
            e2 = dict(env)
            for ln in loop_names:
                e2[ln] = V(values[0] if values else 0, "expression")
            return [ChildSpec(expr.elt, e2, max(1, count))]
        if isinstance(expr, ast.Call):
            q = self.index.qualname(mod, expr.func)
            if q in ("collections.OrderedDict", "OrderedDict") and expr.args:
                arg = expr.args[0]
                if isinstance(arg, ast.List | ast.Tuple):
                    out = []
                    for e in arg.elts:
                        if isinstance(e, ast.Tuple) and len(e.elts) == 2:
                            kv = ev.eval(e.elts[0])
                            if kv.known:
                                out.append(ChildSpec(e.elts[1], dict(env), 1, str(kv.value)))
                    return out
                return self.expand_module_seq(arg, env, mod, owner, list_vars)
            if isinstance(expr.func, ast.Name) and expr.func.id in ("list", "tuple") and expr.args:
                return self.expand_module_seq(expr.args[0], env, mod, owner, list_vars)
            if isinstance(expr.func, ast.Name) and expr.func.id == "dict":
                # nn.ModuleDict(dict(wte=nn.Embedding(...), h=nn.ModuleList([...])))  (GPT-style)
                out = []
                for a in expr.args:
                    out.extend(self.expand_module_seq(a, env, mod, owner, list_vars))
                out.extend(ChildSpec(kw.value, dict(env), 1, kw.arg) for kw in expr.keywords if kw.arg)
                return out
            return [ChildSpec(expr, dict(env), 1)]
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
            return self.expand_module_seq(expr.left, env, mod, owner, list_vars) + self.expand_module_seq(
                expr.right, env, mod, owner, list_vars
            )
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult):
            # [Block()] * n  -> NOTE: shares one instance in torch; still show repeated.
            n = ev.eval(expr.right)
            inner = self.expand_module_seq(expr.left, env, mod, owner, list_vars)
            if n.known and isinstance(n.value, int) and len(inner) == 1:
                inner[0].repeat = max(1, n.value)
            return inner
        if isinstance(expr, ast.Name):
            lv = list_vars if list_vars is not None else getattr(self, "_list_vars", {})
            if expr.id in lv:
                return list(lv[expr.id])
            v = ev.eval(expr)
            if isinstance(v.value, ModuleExpr):  # a single module held in a variable
                m = v.value
                return [ChildSpec(m.expr, m.env, 1, self_env=m.self_env)]
            if v.known and isinstance(v.value, list | tuple) and not v.value:
                return []  # a genuinely empty list
        if isinstance(expr, ast.Constant) and expr.value is None:
            return []
        return [ChildSpec(expr, dict(env), 1, _UNRESOLVED)]  # can't follow: the count must not read as 0


class _InitExec:
    """Executes an ``__init__`` body statically, declaring children on ``inst``."""

    def __init__(self, tb: TreeBuilder, inst: Inst, mod: PyModule, env: dict[str, V]):
        self.tb = tb
        self.inst = inst
        self.mod = mod
        self.env = env
        self.ev = Evaluator(tb.index, mod, env, tb.configs, inst.self_env)
        self.list_vars: dict[str, list[ChildSpec]] = {}
        self.super_calls: list[ast.Call] = []
        self.loop_stack: list[tuple[list[str], int, list[Any]]] = []

    def run(self, body: list[ast.stmt]) -> None:
        for stmt in body:
            self.stmt(stmt)

    def _loop_repeat(self) -> int:
        r = 1
        for _, count, _ in self.loop_stack:
            r *= max(1, count)
        return r

    def stmt(self, s: ast.stmt) -> None:
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call):
            self.call_stmt(s.value)
        elif isinstance(s, ast.Assign):
            for t in s.targets:
                self.assign(t, s.value)
        elif isinstance(s, ast.AnnAssign) and s.value is not None:
            self.assign(s.target, s.value)
        elif isinstance(s, ast.AugAssign) and isinstance(s.target, ast.Name):
            if s.target.id in self.list_vars and isinstance(s.op, ast.Add):
                self.list_vars[s.target.id].extend(self._seq(s.value))
            else:
                cur = self.env.get(s.target.id, V())
                rhs = self.ev.eval(s.value)
                if cur.known and rhs.known:
                    try:
                        import operator as _op

                        fn = {ast.Add: _op.add, ast.Mult: _op.mul, ast.Sub: _op.sub}.get(type(s.op))
                        if fn:
                            self.env[s.target.id] = V(fn(cur.value, rhs.value), "expression")
                    except Exception:
                        pass
        elif isinstance(s, ast.If):
            t = self._test(s.test)
            if t.known:
                self.run(s.body if t.value else s.orelse)
            else:
                self.run(s.body)
                self.run(s.orelse)
        elif isinstance(s, ast.For):
            count, values = _range_values(s.iter, self.ev)
            names = _target_names(s.target)
            if count is None:
                count, values = 1, [UNKNOWN]
            uses_loop_var = any(  # also inside if/else: for v in cfg: if v == "M": ... else: ...
                isinstance(n, ast.Name) and n.id in names for st in s.body for n in ast.walk(st)
                if isinstance(st, ast.Expr | ast.Assign | ast.AugAssign | ast.If)
                and _mentions_module_call(st)
            )
            if uses_loop_var and count <= MAX_UNROLL:
                for v in values:
                    for n in names:
                        self.env[n] = V(v, "expression")
                    self.loop_stack.append((names, 1, [v]))
                    self.run(s.body)
                    self.loop_stack.pop()
            else:
                for n in names:
                    self.env[n] = V(values[0] if values else UNKNOWN, "expression")
                self.loop_stack.append((names, count, values))
                self.run(s.body)
                self.loop_stack.pop()
        elif isinstance(s, ast.With | ast.Try):
            self.run(s.body)

    def call_stmt(self, call: ast.Call) -> None:
        f = call.func
        if isinstance(f, ast.Attribute) and f.attr == "__init__":
            if isinstance(f.value, ast.Call) and isinstance(f.value.func, ast.Name) and f.value.func.id == "super":
                self.super_calls.append(call)
            return
        if (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "self"
                and self.inst.cls is not None and getattr(self.tb, "_inline_depth", 0) < 4):
            found = self.tb.index.mro_method(self.inst.cls, f.attr)  # self.define_relative_position_bias_table()
            if found is not None and f.attr not in ("forward", "call", "__call__", "reset_parameters", "_init_weights"):
                owner, fdef = found
                env = _bind_function(self.ev, fdef, ast.Call(func=f, args=[ast.Name(id="self"), *call.args],
                                                            keywords=call.keywords),
                                     Evaluator(self.tb.index, owner.module, {}, self.tb.configs))
                env.pop("self", None)
                self.tb._inline_depth = getattr(self.tb, "_inline_depth", 0) + 1  # type: ignore[attr-defined]
                try:
                    _InitExec(self.tb, self.inst, owner.module, env).run(fdef.body)
                finally:
                    self.tb._inline_depth -= 1  # type: ignore[attr-defined]
                return
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
            lv = f.value.id
            if lv in self.list_vars and f.attr == "append" and call.args:
                self.list_vars[lv].extend(
                    replace(sp, repeat=sp.repeat * self._loop_repeat()) for sp in self._seq_item(call.args[0])
                )
                return
            if lv in self.list_vars and f.attr == "extend" and call.args:
                self.list_vars[lv].extend(self._seq(call.args[0]))
                return
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Attribute):
            # self.blocks.append(Block(...))
            owner = f.value
            if isinstance(owner.value, ast.Name) and owner.value.id == "self" and owner.attr in self.inst.children:
                cont = self.inst.children[owner.attr]
                if f.attr in ("append", "extend") and call.args and cont.kind == "container":
                    specs = self._seq_item(call.args[0]) if f.attr == "append" else self._seq(call.args[0])
                    specs = [replace(sp, repeat=sp.repeat * self._loop_repeat()) for sp in specs]
                    self.tb.add_specs(cont, specs, self.mod)
        if isinstance(f, ast.Attribute) and f.attr in ("add_module", "register_module") and len(call.args) >= 2:
            if isinstance(f.value, ast.Name) and f.value.id == "self":
                nm = self.ev.eval(call.args[0])
                if nm.known:
                    self.declare(str(nm.value), call.args[1], call)
        if isinstance(f, ast.Attribute) and f.attr == "register_buffer" and call.args:
            nm = self.ev.eval(call.args[0])
            if nm.known:
                self.inst.param_attrs[str(nm.value)] = (
                    SourceLoc(file=self.mod.rel, line=call.lineno, col=call.col_offset), "Buffer"
                )

    def _seq_item(self, e: ast.expr) -> list[ChildSpec]:
        return [ChildSpec(e, dict(self.env), 1, self_env=dict(self.inst.self_env),
                          list_vars={k: list(v) for k, v in self.list_vars.items()})]

    def _seq(self, e: ast.expr) -> list[ChildSpec]:
        specs = self.tb.expand_module_seq(e, dict(self.env), self.mod, self.inst, self.list_vars)
        return [sp if sp.self_env is not None else replace(sp, self_env=dict(self.inst.self_env)) for sp in specs]

    def assign(self, target: ast.expr, value: ast.expr) -> None:
        if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == "self":
            self.declare(target.attr, value, target)
            return
        if isinstance(target, ast.Name):
            if isinstance(value, ast.List | ast.ListComp) and _seq_mentions_call(value):
                self.list_vars[target.id] = self._seq(value)
                return
            if _is_dict_of_modules(value):  # layers = dict(wte=..., h=...)  -> nn.ModuleDict(layers)
                self.list_vars[target.id] = self._seq(value)
                return
            if isinstance(value, ast.List) and not value.elts:
                self.list_vars[target.id] = []
                self.env[target.id] = V([], "literal")
                return
            if (isinstance(value, ast.Dict) and not value.keys) or (
                    isinstance(value, ast.Call) and not value.args and not value.keywords
                    and (self.tb.index.qualname(self.mod, value.func) or "").rsplit(".", 1)[-1] in ("OrderedDict", "dict")):
                self.list_vars[target.id] = []  # layers = OrderedDict(); layers[f"block_{i}"] = Block(...)
                return
            if isinstance(value, ast.Call) and _spec_is_module(self.tb, ChildSpec(value, {}), self.mod):
                lm = getattr(self.tb, "_local_modules", {})
                lm[target.id] = (value, dict(self.env))
                self.tb._local_modules = lm  # type: ignore[attr-defined]
                # passed on as an argument (block(..., downsample)) it is built where it gets assigned
                self.env[target.id] = V(ModuleExpr(value, dict(self.env), dict(self.inst.self_env), self.mod),
                                        "expression", None, ast.unparse(value))
                return
            self.env[target.id] = self.ev.eval(value)
            return
        if (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                and target.value.id in self.list_vars):
            key = self.ev.eval(target.slice)  # layers["wpe"] = nn.Embedding(...)
            if key.known and isinstance(key.value, str):
                specs = self.list_vars[target.value.id]
                specs[:] = [sp for sp in specs if sp.name != key.value]
                specs.append(ChildSpec(value, dict(self.env), 1, key.value))
            return
        if isinstance(target, ast.Tuple) and isinstance(value, ast.Tuple) and len(target.elts) == len(value.elts):
            for t, v in zip(target.elts, value.elts, strict=False):
                self.assign(t, v)

    @property
    def param_dtypes(self) -> dict[str, str]:
        if not hasattr(self, "_param_dtypes"):
            self._param_dtypes: dict[str, str] = {}
        return self._param_dtypes

    def _test(self, test: ast.expr) -> V:
        """``if self.weight.element_size() == 1:`` is decided by the dtype the parameter was declared with."""
        from archlens.analyzers.tier1_ast.values import DTYPE_BYTES

        if (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq | ast.NotEq)
                and isinstance(test.left, ast.Call) and isinstance(test.left.func, ast.Attribute)
                and test.left.func.attr == "element_size" and isinstance(test.left.func.value, ast.Attribute)
                and isinstance(test.left.func.value.value, ast.Name) and test.left.func.value.value.id == "self"):
            dt = self.param_dtypes.get(test.left.func.value.attr)
            rhs = self.ev.eval(test.comparators[0])
            if dt in DTYPE_BYTES and rhs.known:
                same = DTYPE_BYTES[dt] == rhs.value
                return V(same if isinstance(test.ops[0], ast.Eq) else not same, "expression")
        return self.ev.eval(test)

    def _inline_method(self, attr: str, call: ast.Call, at: ast.AST) -> bool:
        """``self.layer1 = self._make_layer(block, 64, 2)``: run the helper's body (loops, list appends,
        ``self.inplanes = ...`` updates) on this module, then declare what it returns."""
        f = call.func
        if not (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "self"
                and self.inst.cls is not None and getattr(self.tb, "_inline_depth", 0) < 4):
            return False
        found = self.tb.index.mro_method(self.inst.cls, f.attr)
        if found is None:
            return False
        owner, fdef = found
        rets = [i for i, st in enumerate(fdef.body) if isinstance(st, ast.Return)]
        if len(rets) != 1 or fdef.body[rets[0]].value is None:
            return False
        env = _bind_function(self.ev, fdef, ast.Call(func=f, args=[ast.Name(id="self"), *call.args],
                                                    keywords=call.keywords), Evaluator(self.tb.index, owner.module, {}, self.tb.configs))
        env.pop("self", None)
        sub = _InitExec(self.tb, self.inst, owner.module, env)
        self.tb._inline_depth = getattr(self.tb, "_inline_depth", 0) + 1  # type: ignore[attr-defined]
        try:
            sub.run(fdef.body[:rets[0]])
            sub.declare(attr, fdef.body[rets[0]].value, at)  # type: ignore[arg-type]
        finally:
            self.tb._inline_depth -= 1  # type: ignore[attr-defined]
        return True

    def declare(self, attr: str, value: ast.expr, at: ast.AST) -> None:
        if isinstance(value, ast.Call) and self._inline_method(attr, value, at):
            return
        if isinstance(value, ast.Name):  # self.downsample = downsample (a module built by the caller)
            mv = self.ev.eval(value).value
            if isinstance(mv, ModuleExpr):
                child = self.tb.make_child(self.inst, attr, mv.expr, mv.env, mv.mod, 1, mv.self_env)
                if child is not None:
                    self.inst.children[attr] = child
                    return
        loc = SourceLoc(file=self.mod.rel, line=at.lineno, col=at.col_offset)
        if isinstance(value, ast.IfExp):  # `nn.Parameter(...) if self.dim == 7168 else None`, test known
            test = self.ev.eval(value.test)
            if test.known and isinstance(test.value, bool | int | str | type(None)):
                branch = value.body if test.value else value.orelse
                if isinstance(branch, ast.Constant) and branch.value is None:
                    return
                return self.declare(attr, branch, at)
        # nn.Parameter / buffers
        if isinstance(value, ast.Call):
            q = self.tb.index.qualname(self.mod, value.func)
            if q in ("torch.nn.Parameter", "torch.nn.parameter.Parameter", "flax.nnx.Param", "flax.nnx.Variable",
                     "tensorflow.Variable"):
                self.inst.param_attrs[attr] = (loc, "Parameter")
                inner = value.args[0] if value.args else None
                dt = next((k.value for k in inner.keywords if k.arg == "dtype"), None) \
                    if isinstance(inner, ast.Call) else None
                if dt is not None:
                    v = self.ev.eval(dt)
                    if v.known and isinstance(v.value, str):
                        self.param_dtypes[attr] = v.value
                self.inst.param_counts[attr] = _tensor_numel(self, value.args[0] if value.args else None)
                return
            f = value.func
            if (isinstance(f, ast.Attribute) and f.attr in ("add_weight", "add_variable", "param")
                    and isinstance(f.value, ast.Name) and f.value.id == "self"):
                self.inst.param_attrs[attr] = (loc, "Parameter")
                self.inst.param_counts[attr] = _weight_numel(self, value)
                return
        if isinstance(value, ast.IfExp):
            child = self.tb.make_child(self.inst, attr, value, dict(self.env), self.mod)
            if child is not None:
                self.inst.children[attr] = child
                return
        # Containers referencing previously built list vars
        if isinstance(value, ast.Call):
            q = self.tb.index.qualname(self.mod, value.func)
            info = layer_info(q)
            if info is not None and info.container:
                cont = Inst(
                    id=self.inst.child_id(attr), attr=attr, label=q.rsplit(".", 1)[-1],
                    op_type="Container", kind="container", class_ref=q, parent=self.inst,
                    repeat_count=self.inst.repeat_count, editability="editable", source_init=loc,
                    container=q.rsplit(".", 1)[-1],
                )
                specs: list[ChildSpec] = []
                for a in value.args:
                    specs.extend(self._seq(a))
                for kw in value.keywords:
                    if kw.arg == "modules":
                        specs.extend(self._seq(kw.value))
                self.tb.add_specs(cont, specs, self.mod)
                self.inst.children[attr] = cont
                return
            child = self.tb.make_child(self.inst, attr, value, dict(self.env), self.mod)
            if child is not None:
                self.inst.children[attr] = child
                return
        # Plain python list/dict of modules (unregistered!)
        if isinstance(value, ast.List | ast.ListComp | ast.Dict | ast.DictComp | ast.Name):
            specs = self._seq(value) if not isinstance(value, ast.DictComp) else []
            specs = [sp for sp in specs if _spec_is_module(self.tb, sp, self.mod)]
            if specs:
                kind = "dict" if isinstance(value, ast.Dict | ast.DictComp) else "list"
                tracked = profile(self.inst.framework).auto_tracks_lists  # Keras / Flax register these
                cont = Inst(
                    id=self.inst.child_id(attr), attr=attr, label=kind if tracked else f"{kind} (unregistered)",
                    op_type="Container", kind="container", class_ref=None, parent=self.inst,
                    repeat_count=self.inst.repeat_count, editability="editable" if tracked else "params_only",
                    source_init=loc, container=kind, unregistered=not tracked, framework=self.inst.framework,
                )
                self.tb.add_specs(cont, specs, self.mod)
                self.inst.children[attr] = cont
                return
        # Non-module attribute: remember its value for forward().
        self.inst.self_env[attr] = self.ev.eval(value)


def _spec_is_module(tb: TreeBuilder, sp: ChildSpec, mod: PyModule) -> bool:
    if not isinstance(sp.expr, ast.Call):
        return False
    q = tb.index.qualname(mod, sp.expr.func)
    if layer_info(q) is not None:
        return True
    ci = tb.index.class_for(q)
    if ci is not None:
        return ci.is_module
    fn = tb.index.function_for(q)  # make_layers(cfg) -> nn.Sequential(*layers)
    if fn is not None:
        return any(isinstance(r.value, ast.Call) and _spec_is_module(tb, ChildSpec(r.value, {}), fn[0])
                   for r in ast.walk(fn[1]) if isinstance(r, ast.Return) and r.value is not None
                   and r.value is not sp.expr)
    if sp.env:  # block(...), norm_layer(...): a class held in a variable
        fv = Evaluator(tb.index, mod, sp.env, tb.configs).eval(sp.expr.func)
        return isinstance(fv.value, ClassRef) and (layer_info(fv.value.q) is not None or (
            (c := tb.index.class_for(fv.value.q)) is not None and c.is_module))
    return False


def _arg_value(ex_ev: Evaluator, tb: TreeBuilder, a: ast.expr, mod: PyModule) -> V:
    """A constructor argument: modules (``VGG(make_layers(cfg))``) stay buildable where they get assigned."""
    if isinstance(a, ast.Call) and _spec_is_module(tb, ChildSpec(a, ex_ev.env), mod):
        return V(ModuleExpr(a, dict(ex_ev.env), dict(ex_ev.self_env or {}), mod), "expression", None, ast.unparse(a))
    return ex_ev.eval(a)


def _is_dict_of_modules(v: ast.expr) -> bool:
    if isinstance(v, ast.Dict):
        return all(k is not None for k in v.keys) and any(isinstance(x, ast.Call) for x in v.values)
    return (isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "dict" and not v.args
            and any(isinstance(kw.value, ast.Call) for kw in v.keywords))


def _seq_mentions_call(node: ast.expr) -> bool:
    return any(isinstance(n, ast.Call) for n in ast.walk(node))


def _mentions_module_call(st: ast.stmt) -> bool:
    return any(isinstance(n, ast.Call) for n in ast.walk(st))


def _target_names(t: ast.expr) -> list[str]:
    if isinstance(t, ast.Name):
        return [t.id]
    if isinstance(t, ast.Tuple | ast.List):
        return [n for e in t.elts for n in _target_names(e)]
    return []


def _range_values(it: ast.expr, ev: Evaluator) -> tuple[int | None, list[Any]]:
    """Return (count, values) for range(...)/enumerate/zip/literal-list iterables."""
    if isinstance(it, ast.Call) and isinstance(it.func, ast.Name):
        if it.func.id == "range":
            vals = [ev.eval(a) for a in it.args]
            if vals and all(v.known and isinstance(v.value, int) for v in vals):
                r = range(*[v.value for v in vals])
                return len(r), list(r)
            return None, []
        if it.func.id == "enumerate" and it.args:
            c, vals = _range_values(it.args[0], ev)
            return c, [(i, v) for i, v in enumerate(vals)]
        if it.func.id == "zip" and it.args:
            parts = [_range_values(a, ev) for a in it.args]
            if all(c is not None for c, _ in parts):
                n = min(c for c, _ in parts)  # type: ignore[type-var]
                return n, list(zip(*[v for _, v in parts], strict=False))[:n]
            return None, []
    v = ev.eval(it)
    if v.known and isinstance(v.value, list | tuple):
        return len(v.value), list(v.value)
    return None, []


def _bind_function(caller: Evaluator, fdef: ast.FunctionDef, call: ast.Call, fev: Evaluator) -> dict[str, V]:
    env: dict[str, V] = {}
    a = fdef.args
    names = [p.arg for p in a.posonlyargs + a.args]
    offset = len(names) - len(a.defaults)
    for i, n in enumerate(names):
        env[n] = fev.eval(a.defaults[i - offset]) if i >= offset else V(expr=n)
    for i, arg in enumerate(call.args):
        if i < len(names) and not isinstance(arg, ast.Starred):
            env[names[i]] = caller.eval(arg)
    for kw in call.keywords:
        if kw.arg:
            env[kw.arg] = caller.eval(kw.value)
    return env


def bind_layer_params(info: LayerInfo, call: ast.Call, ev: Evaluator) -> dict[str, V]:
    params: dict[str, V] = {}
    for i, a in enumerate(call.args):
        if isinstance(a, ast.Starred):
            break
        name = info.params[i] if i < len(info.params) else f"arg{i}"
        params[name] = ev.eval(a)
    for kw in call.keywords:
        if kw.arg:
            params[kw.arg] = ev.eval(kw.value)
    return params


def _has_super_init(fn: ast.FunctionDef) -> bool:
    for n in ast.walk(fn):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "__init__":
            return True
    return False


def layer_info_for(name: str) -> LayerInfo | None:
    return TORCH_LAYERS.get(name)


INPUT_REFS = {"keras.Input", "keras.layers.Input", "keras.layers.InputLayer"}


def _fw(ref: str | None) -> str:
    from archlens.analyzers.tier1_ast.frameworks import framework_of

    return framework_of(ref) or "torch"


def _is_classvar(ann: ast.expr) -> bool:
    t = ann.value if isinstance(ann, ast.Subscript) else ann
    return (isinstance(t, ast.Name) and t.id == "ClassVar") or (isinstance(t, ast.Attribute) and t.attr == "ClassVar")


def _is_field_call(v: ast.expr) -> bool:
    return isinstance(v, ast.Call) and getattr(v.func, "id", getattr(v.func, "attr", "")) == "field"


def _weight_numel(ex: _InitExec, call: ast.Call) -> int | None:
    """numel of ``self.add_weight(shape=(a, b))`` (Keras) / ``self.param("w", init, (a, b))`` (Flax)."""
    shape = next((kw.value for kw in call.keywords if kw.arg == "shape"), None)
    if shape is None:
        f = call.func
        idx = 2 if isinstance(f, ast.Attribute) and f.attr == "param" else 1
        shape = call.args[idx] if len(call.args) > idx else (call.args[0] if f.attr != "param" and call.args and
                                                            not isinstance(call.args[0], ast.Constant) else None)
    if shape is None:
        return None
    v = ex.ev.eval(shape)
    if not v.known:
        return None
    dims = v.value if isinstance(v.value, list | tuple) else [v.value]
    n = 1
    for d in dims:
        if not isinstance(d, int) or isinstance(d, bool):
            return None
        n *= d
    return n


_INPLACE_INIT = {"normal_", "uniform_", "zero_", "fill_", "trunc_normal_", "copy_", "float", "half", "bfloat16",
                 "to", "contiguous", "clone", "detach"}


def _tensor_numel(ex: _InitExec, e: ast.expr | None) -> int | None:
    """numel of torch.zeros/ones/randn/empty/rand(*shape) style constructors."""
    while (isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute)  # torch.empty(...).normal_(std=.02)
           and e.func.attr in _INPLACE_INIT and isinstance(e.func.value, ast.Call)):
        e = e.func.value
    if not isinstance(e, ast.Call):
        return None
    q = ex.tb.index.qualname(ex.mod, e.func) or ""
    if q.rsplit(".", 1)[-1] not in ("zeros", "ones", "randn", "rand", "empty", "full", "tensor"):
        return None
    if q.endswith("tensor"):
        v = ex.ev.eval(e.args[0]) if e.args else V()
        if v.known and isinstance(v.value, list):
            return len(v.value)
        return 1 if v.known and isinstance(v.value, int | float) else None
    shape_args = e.args[:1] if q.endswith("full") else e.args
    dims: list[int] = []
    for a in shape_args:
        v = ex.ev.eval(a)
        if not v.known:
            return None
        if isinstance(v.value, list | tuple):
            dims.extend(v.value)
        else:
            dims.append(v.value)
    n = 1
    for d in dims:
        if not isinstance(d, int):
            return None
        n *= d
    return n


# ----------------------------------------------------------------------------- folding
MIN_FOLD = 2


def _signature(inst: Inst, top: bool = True) -> tuple:
    """Structure of a subtree; the run member's own ctor args (e.g. ``layer_id``) are ignored."""
    from archlens.analyzers.tier1_ast.values import to_json

    own = not top or not inst.children  # a leaf's args are its structure; a block's (layer_id) are not
    params = tuple(sorted((k, repr(to_json(v.value))) for k, v in inst.params.items())) if own else ()
    return (
        inst.class_ref, inst.kind, inst.op_type, inst.container, inst.opaque, params,
        tuple(sorted(inst.param_attrs)), tuple(sorted((k, v or 0) for k, v in inst.param_counts.items())),
        tuple((n, _signature(c, False)) for n, c in inst.children.items()),
    )


def fold_identical_runs(root: Inst) -> int:
    """Collapse runs of structurally identical unrolled siblings: ``layers.1 .. layers.26`` -> ``layers.1 x26``.

    Loops like ``for i in range(n): self.layers.append(Block(i, args))`` must be unrolled because
    ``i`` may change the structure (DeepSeek: layer 0 dense, the rest MoE); this re-collapses the
    instances that turned out identical so the graph stays readable. Returns the number folded.
    """
    folded = 0
    for c in list(root.children.values()):
        folded += fold_identical_runs(c)
    names = list(root.children)
    if len(names) < MIN_FOLD or not all(n.isdigit() for n in names):
        return folded
    kids = [root.children[n] for n in names]
    keep: dict[str, Inst] = {}
    i = 0
    while i < len(kids):
        j = i + 1
        if not kids[i].collapsed:
            sig = _signature(kids[i])
            while (j < len(kids) and not kids[j].collapsed and int(names[j]) == int(names[j - 1]) + 1
                   and kids[j].source_init == kids[i].source_init  # same loop / comprehension
                   and _signature(kids[j]) == sig):
                j += 1
        rep, run = kids[i], j - i
        if run >= MIN_FOLD:
            for d in rep.walk():
                d.repeat_count *= run
            rep.collapsed = True
            folded += run - 1
        keep[names[i]] = rep
        i = j
    root.children = keep
    return folded


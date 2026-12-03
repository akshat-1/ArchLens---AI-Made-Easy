"""Tier 1 entry point: repo -> ArchIR (pure static, no torch)."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from archlens.analyzers.tier1_ast.catalog import layer_info
from archlens.analyzers.tier1_ast.diagnostics import DiagSink
from archlens.analyzers.tier1_ast.forward_flow import DraftNode, ForwardExec, GraphBuilder
from archlens.analyzers.tier1_ast.frameworks import FAMILY, profile
from archlens.analyzers.tier1_ast.indexer import ClassInfo, RepoIndex
from archlens.analyzers.tier1_ast.lints.drift_audit import audit
from archlens.analyzers.tier1_ast.lints.module_lints import lint_classes
from archlens.analyzers.tier1_ast.lints.optim_lints import (
    lint_optimizers,
    lint_optimizers_framework,
)
from archlens.analyzers.tier1_ast.module_graph import Inst, TreeBuilder, fold_identical_runs
from archlens.analyzers.tier1_ast.recipe import build_recipe
from archlens.analyzers.tier1_ast.script_exec import ScriptFacts, collect_facts
from archlens.analyzers.tier1_ast.static_params import annotate
from archlens.analyzers.tier1_ast.values import ConfigLoader, V
from archlens.ir.schema import ArchIR, Edge, ModelMeta, Node, RepoModule, SourceLoc
from archlens.repo import repo_hash


class EntryNotFound(ValueError):
    pass


@dataclass
class Tier1Result:
    ir: ArchIR
    index: RepoIndex
    facts: dict[str, ScriptFacts]
    root: Inst | None
    builder: Builder | None = None  # Keras Functional / Sequential built by a function or at module level
    framework: str = "torch"  # profile name of the entry: torch | keras | flax | nnx


def _instantiated_children(index: RepoIndex) -> set[str]:
    """Module classes that are constructed inside other module classes."""
    import ast

    used: set[str] = set()
    for ci in index.module_classes():
        for n in ast.walk(ci.node):
            if isinstance(n, ast.Call):
                q = index.qualname(ci.module, n.func)
                sub = index.class_for(q)
                if sub is not None and sub.key != ci.key:
                    used.add(sub.key)
    return used


def select_entry(index: RepoIndex, facts: dict[str, ScriptFacts], entry: str | None) -> ClassInfo | None:
    if entry:
        file_part, _, cls = entry.rpartition(":")
        if not cls:
            raise EntryNotFound(f"--entry must look like path/to/model.py:ClassName (got {entry!r})")
        if file_part:
            mod = index.by_rel.get(file_part.replace("\\", "/").lstrip("./"))
            if mod is None or cls not in mod.classes:
                raise EntryNotFound(f"class {cls!r} not found in {file_part!r}")
            return mod.classes[cls]
        matches = [c for c in index.module_classes() if c.name == cls]
        if not matches:
            raise EntryNotFound(f"nn.Module class {cls!r} not found in repo")
        return matches[0]
    modules = index.module_classes()
    if not modules:
        return None
    children = _instantiated_children(index)
    script_inits: dict[str, int] = {}
    for f in facts.values():
        for mi in f.module_inits:
            if index.classes[mi.class_key].module.rel != f.rel or f.role in ("train", "eval"):
                script_inits[mi.class_key] = script_inits.get(mi.class_key, 0) + (10 if f.role == "train" else 3)

    def size(ci: ClassInfo, seen: frozenset[str] = frozenset()) -> int:
        import ast

        if ci.key in seen:
            return 0
        total = 1
        for n in ast.walk(ci.node):
            if isinstance(n, ast.Call):
                q = index.qualname(ci.module, n.func)
                sub = index.class_for(q)
                if sub is not None and sub.is_module and sub.key != ci.key:
                    total += size(sub, seen | {ci.key})
                elif layer_info(q) is not None:
                    total += 1
        return total

    def score(ci: ClassInfo) -> tuple:
        # Instantiated by a script > not a sub-block of another model > bigger subtree.
        return (script_inits.get(ci.key, 0) > 0, ci.key not in children, size(ci), script_inits.get(ci.key, 0), -len(ci.key))

    return max(modules, key=score)


@dataclass
class Builder:
    """A function (or module body) that builds a Keras Functional / Sequential model."""

    mod: object  # PyModule
    fdef: ast.FunctionDef | None
    name: str

    @property
    def body(self) -> list[ast.stmt]:
        if self.fdef is not None:
            return self.fdef.body
        return [s for s in self.mod.tree.body if not _is_main_guard(s)]  # type: ignore[attr-defined]

    @property
    def line_span(self) -> tuple[int, int]:
        if self.fdef is None:
            return (1, 1)
        return (self.fdef.lineno, self.fdef.end_lineno or self.fdef.lineno)


_BUILDS = {"keras.Model", "keras.Sequential", "keras.Functional"}


def _is_main_guard(s: ast.stmt) -> bool:
    return isinstance(s, ast.If) and "__main__" in ast.dump(s.test)


def find_builders(index: RepoIndex) -> list[Builder]:
    out: list[Builder] = []
    for mod in sorted(index.modules.values(), key=lambda m: m.rel):
        if mod.tree is None:
            continue

        def builds(nodes: list[ast.stmt], m=mod) -> bool:
            return any(isinstance(n, ast.Call) and index.qualname(m, n.func) in _BUILDS
                       for st in nodes for n in ast.walk(st))

        for fname, fdef in mod.functions.items():
            if builds(fdef.body):
                out.append(Builder(mod, fdef, fname))  # type: ignore[arg-type]
        top = [s for s in mod.tree.body if isinstance(s, ast.Assign | ast.Expr | ast.AnnAssign)]
        if builds(top):
            out.append(Builder(mod, None, mod.rel.rsplit("/", 1)[-1][:-3]))
    return out


def _model_level(index: RepoIndex, ci: ClassInfo) -> bool:
    """Keras: only keras.Model subclasses are whole models (Layer subclasses are blocks)."""
    if ci.framework != "keras":
        return True
    return any(b in ("keras.Model", "keras.Sequential") or (index.classes.get(b) is not None
               and _model_level(index, index.classes[b])) for b in ci.base_refs if b != ci.key)


def _bindings(ci: ClassInfo, facts: dict[str, ScriptFacts]) -> tuple[list[V], dict[str, V]]:
    for role in ("train", "other", "eval", "model"):
        for f in sorted(facts.values(), key=lambda f: f.rel):
            if f.role != role:
                continue
            for mi in f.module_inits:
                if mi.class_key == ci.key:
                    return mi.args, mi.kwargs
    return [], {}


def _inferred_configs(index: RepoIndex, configs: ConfigLoader, ci: ClassInfo, args: list[V],
                      kwargs: dict[str, V], sink: DiagSink) -> tuple[list[V], dict[str, V]]:
    """Fill constructor params that no script binds to a usable value (see config_infer)."""
    from archlens.analyzers.tier1_ast.config_infer import (
        infer_configs,
        required_params,
        to_static_value,
    )
    from archlens.analyzers.tier1_ast.values import UNKNOWN

    init = index.mro_method(ci, "__init__")
    if init is None or ci.framework == "flax":
        return args, kwargs
    req = [p.arg for p in required_params(init[1])]
    bound = {req[i] for i, a in enumerate(args) if i < len(req) and a.value is not UNKNOWN}
    bound |= {k for k, v in kwargs.items() if v.value is not UNKNOWN}
    args, kwargs = list(args), dict(kwargs)
    for ic in infer_configs(index, init[0], init[1], bound, configs):
        v = to_static_value(index, configs, ic)
        if v.value is UNKNOWN:
            continue
        pos = req.index(ic.param) if ic.param in req else -1
        if 0 <= pos < len(args):
            args[pos] = v
        else:
            kwargs[ic.param] = v
        src = f"{len(ic.kwargs)} value(s) from {ic.source}" if ic.source else "its defaults"
        sink.add("CONFIG_INFERRED", "info", "structure",
                 f"No script builds `{ic.param}` in a way static analysis can follow; using "
                 f"{ic.cls.name}() with {src}. Set [model] init_kwargs to describe another configuration.",
                 ci.module.rel, ci.line_span[0])
    return args, kwargs


def _final_editability(inst: Inst, gb: GraphBuilder) -> str:
    if inst.editability == "managed":
        return "managed"
    if inst.unregistered or inst.opaque:
        return "params_only"
    if inst.kind == "container":
        return "editable"
    if inst.cls is not None:
        return "params_only" if inst.id in gb.opaque_owner else "editable"
    return inst.editability


def builder_inputs(root: Path) -> dict[str, list[int]]:
    """Input shapes (batch dim excluded, framework layout) recorded by the Builder next to its model.py."""
    import json

    try:
        spec = json.loads((root / "archlens_model.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(spec, dict) or spec.get("format") != "archlens-scratch":
        return {}
    inp = spec.get("input") or {}
    dims, kind = list(inp.get("dims") or []), inp.get("kind")
    if not dims or not all(isinstance(d, int) for d in dims):
        return {}
    if kind == "image" and spec.get("framework") in ("tensorflow", "jax"):
        dims = [*dims[1:], dims[0]]  # (c, h, w) -> NHWC
    if kind == "tokens":
        return {"x": dims}
    return {"x": dims}


def _user_init_kwargs(index: RepoIndex, ci: ClassInfo, args: list[V], kwargs: dict[str, V],
                      user: dict[str, Any]) -> tuple[list[V], dict[str, V]]:
    """``[model] init_kwargs`` from .archlens.toml: a dict updates the fields of a config object the
    scripts build (``args = { n_layers = 61 }`` on ``Transformer(args)``), anything else replaces the value."""
    from archlens.analyzers.tier1_ast.values import DataclassInst

    if not user:
        return args, kwargs
    init = index.mro_method(ci, "__init__")
    names = [p.arg for p in init[1].args.posonlyargs + init[1].args.args][1:] if init else []
    args, kwargs = list(args), dict(kwargs)

    def val(v: Any, key: str) -> V:
        return V(v, "config", ".archlens.toml", config_key=f"model.init_kwargs.{key}")

    for k, v in user.items():
        pos = names.index(k) if k in names and names.index(k) < len(args) else -1
        cur = args[pos] if pos >= 0 else kwargs.get(k)
        if isinstance(v, dict) and cur is not None and isinstance(cur.value, DataclassInst):
            inst = cur.value
            fields = {**inst.fields, **{f: val(x, f"{k}.{f}") for f, x in v.items()}}
            new = V(DataclassInst(inst.cls, fields), cur.prov, cur.ref, cur.expr, cur.config_key)
        elif isinstance(v, dict) and "__class__" not in v:
            continue  # a config object static analysis can't build: Tier 2 still applies it
        else:
            new = val(v, k)
        if pos >= 0:
            args[pos] = new
        else:
            kwargs[k] = new
    return args, kwargs


def analyze_tier1(root: Path, entry: str | None = None, input_shapes: dict[str, list[int]] | None = None,
                  init_kwargs: dict[str, Any] | None = None) -> Tier1Result:
    root = Path(root).resolve()
    index = RepoIndex(root)
    configs = ConfigLoader(root)
    sink = DiagSink()
    for mod in index.modules.values():
        if mod.syntax_error:
            sink.add("SYNTAX_ERROR", "error", "structure", f"Could not parse: {mod.syntax_error}", mod.rel, None)
    facts = collect_facts(index, configs)
    builders = find_builders(index)
    builder: Builder | None = None
    if entry and entry.rpartition(":")[2] and any(b.name == entry.rpartition(":")[2] and b.fdef is not None
                                                  for b in builders):
        file_part, _, fname = entry.rpartition(":")
        builder = next(b for b in builders if b.name == fname and b.fdef is not None
                       and (not file_part or b.mod.rel == file_part.replace("\\", "/").lstrip("./")))  # type: ignore[attr-defined]
        entry_ci = None
    else:
        entry_ci = select_entry(index, facts, entry)
        if builders and not entry and (entry_ci is None or not _model_level(index, entry_ci)):
            builder, entry_ci = builders[0], None

    gb = GraphBuilder(sink)
    shapes = {**builder_inputs(root), **(input_shapes or {})}
    tokens = (root / "archlens_model.json").is_file() and '"tokens"' in (root / "archlens_model.json").read_text(
        encoding="utf-8", errors="replace")
    gb.input_widths = {k: v[-1] for k, v in shapes.items() if v and isinstance(v[-1], int) and not tokens}
    tree: Inst | None = None
    model_meta = None
    if entry_ci is not None:
        args, kwargs = _bindings(entry_ci, facts)
        args, kwargs = _inferred_configs(index, configs, entry_ci, args, kwargs, sink)
        args, kwargs = _user_init_kwargs(index, entry_ci, args, kwargs, init_kwargs or {})
        tree = TreeBuilder(index, configs).build_root(entry_ci, args, kwargs)
        fold_identical_runs(tree)
        for inst in tree.walk():
            if inst is tree:
                continue
            gb.add_node(
                DraftNode(
                    inst.id, inst.label, inst.op_type, inst.kind,
                    (inst.parent.id or None) if inst.parent else None, inst.repeat_count,
                    inst.class_ref, inst.source_init, None, inst.editability, base_inst=inst,
                )
            )
        ForwardExec(index, configs, gb).run_root(tree)
    elif builder is not None:
        tree = Inst(id="", attr="", label=builder.name, op_type=builder.name, kind="module",
                    class_ref=f"{builder.mod.dotted}.{builder.name}", parent=None, framework="keras",  # type: ignore[attr-defined]
                    source_init=SourceLoc(file=builder.mod.rel, line=builder.line_span[0], col=0))  # type: ignore[attr-defined]
        ForwardExec(index, configs, gb).run_builder(tree, builder.mod, builder.body, builder.fdef)  # type: ignore[arg-type]

    # Run every other module class standalone (default args) to collect forward lints: those in the files the
    # model is built from (a vendored library's unrelated models are not the user's concern).
    model_files = {i.cls.module.rel for i in tree.walk() if i.cls is not None} if tree is not None else None
    for ci in index.module_classes():
        if entry_ci is not None and ci.key == entry_ci.key:
            continue
        if model_files and ci.module.rel not in model_files:
            continue
        try:
            sub_tree = TreeBuilder(index, configs).build_root(ci, [], {})
            ForwardExec(index, configs, GraphBuilder(sink)).run_root(sub_tree)
        except Exception:  # pragma: no cover - static analysis must never crash the session
            continue
    lint_classes(index, sink)

    # ---- assemble nodes
    if tree is not None:
        for inst in tree.walk():  # Keras / Flax build weights on the first call: never called -> none
            if inst.framework in ("keras", "flax") and inst.layer is not None and inst.id not in gb.called:
                inst.lazy_unused = True
    counts = annotate(tree) if tree is not None else {}
    inst_by_id = {i.id: i for i in tree.walk()} if tree is not None else {}
    nodes: list[Node] = []
    id_by_loc: dict[tuple[str, int], str] = {}
    for d in gb.nodes.values():
        inst = d.base_inst
        if inst is not None and inst.op_type == "External" and inst.id not in gb.called:
            continue  # unknown object never called as a module
        if inst is not None:
            edit = _final_editability(inst, gb)
            params = {k: v.to_param() for k, v in inst.params.items()}
            cnt = counts.get(inst.id)
        else:
            owner = d.owner_inst
            edit = "editable" if owner is None or owner.id not in gb.opaque_owner else "params_only"
            if d.kind in ("input", "output", "param"):
                edit = "params_only"
            params, cnt = {}, None
            if d.kind == "param" and tree is not None:
                holder = inst_by_id.get(d.parent or "")
                if holder is not None:
                    cnt = holder.param_counts.get(d.id.rsplit(".", 1)[-1])
        if d.source_init is not None and d.kind != "op":
            id_by_loc.setdefault((d.source_init.file, d.source_init.line), d.id)
        nodes.append(
            Node(
                id=d.id, label=d.label, op_type=d.op_type, kind=d.kind,  # type: ignore[arg-type]
                class_ref=d.class_ref, parent_group_id=d.parent, repeat_count=d.repeat_count,
                editability=edit,  # type: ignore[arg-type]
                source_init=d.source_init, source_forward=d.source_forward, params_spec=params,
                static_param_count=cnt,
            )
        )
    valid = {n.id for n in nodes}
    edges = [
        Edge(id=f"e_{i:03d}", source=s, target=t, kind=k)  # type: ignore[arg-type]
        for i, ((s, t), k) in enumerate(
            ((st, k) for st, k in gb.edges.items() if st[0] in valid and st[1] in valid), 1
        )
    ]

    # ---- recipe + recipe/drift lints
    recipe = build_recipe(facts)
    norm_node = next((n.id for n in nodes if n.op_type in ("Norm", "BatchNorm")), None)
    lint_optimizers(facts, norm_node, sink)
    has_bn = any(n.op_type == "BatchNorm" and n.label != "SyncBatchNorm" for n in nodes)
    family = FAMILY[entry_ci.framework] if entry_ci is not None else "tensorflow" if builder is not None else "pytorch"
    # eval() only matters with Dropout / BatchNorm (or layers static analysis can't see into)
    mode_sensitive = tree is None or any(n.op_type in ("Dropout", "BatchNorm", "External") for n in nodes)
    audit(index, facts, has_bn, sink, family, mode_sensitive)
    lint_optimizers_framework(facts, norm_node, sink, family)

    # Attach node ids to class-level diagnostics via declaration location.
    for raw in sink.items.values():
        if raw.node_id is None and raw.file is not None and raw.line is not None:
            raw.node_id = id_by_loc.get((raw.file, raw.line))

    if tree is not None and counts.get("") is None:
        from archlens.analyzers.tier1_ast.static_params import lower_bound

        lb, missing = lower_bound(tree)
        shown = ", ".join(missing[:5]) + (" ..." if len(missing) > 5 else "")
        sink.add(
            "STATIC_PARAMS_PARTIAL", "info", "structure",
            f"Static parameter estimate is at least {lb:,}; {len(missing)} tensor(s) need Tier 2 "
            f"shape tracing: {shown}.",
            None, None, None,
        )
    if entry_ci is not None:
        total = counts.get("")
        model_meta = ModelMeta(
            class_name=entry_ci.name, file_path=entry_ci.module.rel, line_span=entry_ci.line_span,
            framework=FAMILY[entry_ci.framework],  # type: ignore[arg-type]
            total_params=total, trainable_params=None, total_flops=None,
        )
    elif builder is not None:
        model_meta = ModelMeta(
            class_name=builder.name, file_path=builder.mod.rel, line_span=builder.line_span,  # type: ignore[attr-defined]
            framework="tensorflow", total_params=counts.get(""), trainable_params=None, total_flops=None,
        )
    else:
        sink.add("NO_MODEL_FOUND", "info", "structure",
                 "No model found in the repo: no torch.nn.Module, keras.Model / keras.layers.Layer or Flax "
                 "Module subclass, and no function that builds a keras.Model / keras.Sequential.")

    repo_modules = []
    for ci in index.module_classes():
        init = index.mro_method(ci, "__init__")
        params = [a.arg for a in init[1].args.args[1:]] if init else []
        repo_modules.append(
            RepoModule(
                class_ref=ci.key, name=ci.name, file=ci.module.rel, line_span=ci.line_span,
                init_params=params, has_forward=index.mro_method(ci, profile(ci.framework).call) is not None,
            )
        )
    ir = ArchIR(
        repo_hash=repo_hash(root), active_tiers=[1], model_meta=model_meta, nodes=nodes, edges=edges,
        training_recipe=recipe, diagnostics=sink.build(), repo_modules=repo_modules,
    )
    fw = entry_ci.framework if entry_ci is not None else "keras" if builder is not None else "torch"
    return Tier1Result(ir, index, facts, tree, builder, fw)

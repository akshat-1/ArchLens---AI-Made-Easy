"""Config objects nobody constructs where static analysis can follow (HF-style ``__init__(self, config)``).

Shared by Tier 1 (so the static graph uses the same values) and the Tier 2 request builder:

* the class comes from the parameter's annotation, or, when unannotated, from usage: the repo class
  whose fields cover the ``config.x`` attributes ``__init__`` reads;
* its values come from the YAML/JSON/TOML mapping that overlaps the class' fields the most
  (e.g. Hydra's ``config/model.yaml``), else the class defaults.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from archlens.analyzers.tier1_ast.indexer import ClassInfo, PyModule, RepoIndex
from archlens.analyzers.tier1_ast.values import ConfigLoader, Evaluator, V

MAX_CONFIG_FILES = 400


@dataclass
class InferredConfig:
    param: str
    cls: ClassInfo
    kwargs: dict[str, Any] = field(default_factory=dict)
    source: str | None = None  # "conf/model.yaml" (or "conf/x.yaml → model")
    lines: dict[str, tuple[str, int | None, str]] = field(default_factory=dict)  # key -> (file, line, keypath)
    bool_params: list[str] = field(default_factory=list)


def required_params(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.arg]:
    a = fn.args
    pos = (a.posonlyargs + a.args)[1:]
    req = pos[: len(pos) - len(a.defaults)] if a.defaults else pos
    req += [k for k, d in zip(a.kwonlyargs, a.kw_defaults, strict=True) if d is None]
    return req


def annotation_class(index: RepoIndex, mod: PyModule, ann: ast.expr | None) -> ClassInfo | None:
    if ann is None:
        return None
    if isinstance(ann, ast.Constant) and isinstance(ann.value, str):  # "DpVlaConfig" forward ref
        try:
            ann = ast.parse(ann.value, mode="eval").body
        except SyntaxError:
            return None
    if isinstance(ann, ast.BinOp | ast.Subscript):  # Optional[X] / X | None
        parts = [ann.left, ann.right] if isinstance(ann, ast.BinOp) else [ann.slice]
        for p in parts:
            c = annotation_class(index, mod, p)
            if c is not None:
                return c
        return None
    ci = index.class_for(index.qualname(mod, ann))
    return None if ci is None or ci.is_module else ci


def class_fields(ci: ClassInfo) -> set[str]:
    """Dataclass fields, __init__ parameters and ``self.x =`` attributes of a plain class."""
    out: set[str] = set()
    for st in ci.node.body:
        if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
            out.add(st.target.id)
    init = ci.methods.get("__init__")
    if init is not None:
        a = init.args
        out |= {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs} - {"self"}
        for n in ast.walk(init):
            if (isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self"
                    and isinstance(n.ctx, ast.Store)):
                out.add(n.attr)
    return out


def class_by_usage(index: RepoIndex, fn: ast.FunctionDef | ast.AsyncFunctionDef, arg: str) -> ClassInfo | None:
    """Unannotated ``config``: the repo class whose fields cover the ``config.x`` reads in __init__."""
    used = {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
            and n.value.id == arg and isinstance(n.ctx, ast.Load)}
    if len(used) < 2:
        return None
    best: tuple[float, int, str] | None = None
    pick = None
    for ci in index.classes.values():
        if ci.is_module:
            continue
        hit = len(used & class_fields(ci))
        cover = hit / len(used)
        key = (cover, hit, ci.key)
        if hit >= 2 and cover >= 0.6 and (best is None or key[:2] > best[:2]):
            best, pick = key, ci
    return pick


def _init_params(index: RepoIndex, cc: ClassInfo) -> tuple[set[str], list[str]]:
    names: set[str] = set()
    flags: list[str] = []
    for st in cc.node.body:  # dataclass fields
        if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
            names.add(st.target.id)
            if isinstance(st.annotation, ast.Name) and st.annotation.id == "bool":
                flags.append(st.target.id)
    cinit = index.mro_method(cc, "__init__")
    if cinit is not None:
        a = cinit[1].args
        allp = a.posonlyargs + a.args + a.kwonlyargs
        names |= {x.arg for x in allp} - {"self"}
        flags += [x.arg for x in allp if isinstance(x.annotation, ast.Name) and x.annotation.id == "bool"]
    return names, sorted(set(flags))


def best_config_section(root: Path, params: set[str], loader: ConfigLoader | None = None):
    """(values, source, {key: (file, line, keypath)}) of the mapping overlapping ``params`` the most."""
    from archlens.repo import iter_repo_files

    loader = loader or ConfigLoader(root)
    best: tuple[int, dict[str, Any], str, dict[str, tuple[str, int | None, str]]] | None = None
    for f in iter_repo_files(root, {".yaml", ".yml", ".json", ".toml"})[:MAX_CONFIG_FILES]:
        node = loader.load(f.rel)
        if node is None or not isinstance(node.data, dict):
            continue
        stack: list[tuple[Any, str, int]] = [(node.data, "", 0)]
        while stack:
            data, kp, depth = stack.pop()
            if not isinstance(data, dict) or depth > 4:
                continue
            hit = {k: data[k] for k in data if k in params and isinstance(data[k], int | float | str | bool | list)}
            if len(hit) >= 3 and (best is None or len(hit) > best[0]):
                where = f.rel if not kp else f"{f.rel} → {kp}"
                lines = {k: (f.rel, node.lines.get(f"{kp}.{k}" if kp else k), f"{kp}.{k}" if kp else k) for k in hit}
                best = (len(hit), {k: (list(v) if isinstance(v, list) else v) for k, v in hit.items()}, where, lines)
            for k, v in data.items():
                if isinstance(v, dict):
                    stack.append((v, f"{kp}.{k}" if kp else str(k), depth + 1))
    return (best[1], best[2], best[3]) if best else None


def infer_configs(index: RepoIndex, owner: ClassInfo, fn: ast.FunctionDef | ast.AsyncFunctionDef,
                  skip: set[str], loader: ConfigLoader | None = None) -> list[InferredConfig]:
    out: list[InferredConfig] = []
    for p in required_params(fn):
        if p.arg in skip:
            continue
        cc = annotation_class(index, owner.module, p.annotation) or class_by_usage(index, fn, p.arg)
        if cc is None:
            continue
        names, flags = _init_params(index, cc)
        found = best_config_section(index.root, names, loader) if names else None
        ic = InferredConfig(p.arg, cc, bool_params=flags)
        if found:
            ic.kwargs, ic.source, ic.lines = found
        out.append(ic)
    return out


def to_static_value(index: RepoIndex, configs: ConfigLoader, ic: InferredConfig) -> V:
    """Tier 1 value for an inferred config: ``Cls(**yaml_values)`` with config provenance per field."""
    env: dict[str, V] = {}
    kws = []
    for k, v in ic.kwargs.items():
        file, line, kp = ic.lines.get(k, (ic.source or "", None, k))
        name = f"__archlens_cfg_{k}"
        env[name] = V(v, "config", f"{file}:{line}" if line else file, config_key=kp)
        kws.append(ast.keyword(arg=k, value=ast.Name(id=name, ctx=ast.Load())))
    call = ast.Call(func=ast.Name(id=ic.cls.name, ctx=ast.Load()), args=[], keywords=kws)
    ast.fix_missing_locations(ast.copy_location(call, ic.cls.node))
    for n in ast.walk(call):
        n.lineno = getattr(n, "lineno", ic.cls.node.lineno)  # type: ignore[attr-defined]
        n.col_offset = getattr(n, "col_offset", 0)  # type: ignore[attr-defined]
    ev = Evaluator(index, ic.cls.module, env, configs)
    if ic.cls.is_dataclass:
        return V(ev.make_dataclass(ic.cls, call), "dataclass")
    obj = ev.make_object(ic.cls, call)
    return V(obj, "expression") if obj is not None else V()

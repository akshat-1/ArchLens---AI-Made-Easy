"""Class-level structural lints: unused layers, missing super().__init__, plain containers."""

from __future__ import annotations

import ast

from archlens.analyzers.tier1_ast.catalog import torch_layer
from archlens.analyzers.tier1_ast.diagnostics import DiagSink
from archlens.analyzers.tier1_ast.indexer import ClassInfo, PyModule, RepoIndex

CODES = {
    "UNUSED_LAYER": "Layer declared in __init__ but never used outside __init__ (dead parameters).",
    "MISSING_SUPER_INIT": "nn.Module subclass __init__ never calls super().__init__().",
    "PLAIN_CONTAINER_MODULES": "Modules stored in a plain list/dict are not registered.",
}


def _is_module_ctor(index: RepoIndex, mod: PyModule, e: ast.expr) -> bool:
    if isinstance(e, ast.Call):
        q = index.qualname(mod, e.func)
        if torch_layer(q) is not None:
            return True
        ci = index.class_for(q)
        return ci is not None and ci.is_module
    return False


def _contains_module_ctor(index: RepoIndex, mod: PyModule, e: ast.expr) -> bool:
    return any(_is_module_ctor(index, mod, n) for n in ast.walk(e) if isinstance(n, ast.Call))


def _self_attr_target(t: ast.expr) -> str | None:
    if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
        return t.attr
    return None


def lint_classes(index: RepoIndex, sink: DiagSink) -> None:
    subclasses: dict[str, list[ClassInfo]] = {}
    for ci in index.classes.values():
        for b in ci.base_refs:
            subclasses.setdefault(b, []).append(ci)

    for ci in index.module_classes():
        mod = ci.module
        init = ci.methods.get("__init__")
        if init is None:
            continue
        # ---- MISSING_SUPER_INIT
        has_super = any(
            isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "__init__"
            for n in ast.walk(init)
        )
        if not has_super:
            sink.add(
                "MISSING_SUPER_INIT", "error", "structure",
                f"`{ci.name}.__init__` never calls `super().__init__()`; assigning submodules will raise "
                "`AttributeError: cannot assign module before Module.__init__() call`.",
                mod.rel, init.lineno, None, "Call super().__init__() first in __init__.",
            )
        # ---- declarations
        declared: dict[str, int] = {}
        plain_lists: set[str] = set()
        for n in ast.walk(init):
            if isinstance(n, ast.Assign | ast.AnnAssign):
                targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                value = n.value
                if value is None:
                    continue
                for t in targets:
                    attr = _self_attr_target(t)
                    if attr is None:
                        continue
                    if isinstance(value, ast.List | ast.ListComp | ast.Dict | ast.DictComp | ast.Tuple):
                        if _contains_module_ctor(index, mod, value):
                            sink.add(
                                "PLAIN_CONTAINER_MODULES", "warning", "structure",
                                f"`self.{attr}` holds modules in a plain Python "
                                f"{'dict' if isinstance(value, ast.Dict | ast.DictComp) else 'list'}; their "
                                "parameters are invisible to .parameters(), .to(device) and state_dict().",
                                mod.rel, n.lineno, None,
                                "Wrap with nn.ModuleList / nn.ModuleDict.",
                            )
                        elif isinstance(value, ast.List) and not value.elts:
                            plain_lists.add(attr)
                        continue
                    if _is_module_ctor(index, mod, value):
                        declared.setdefault(attr, n.lineno)
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("append", "extend"):
                owner = _self_attr_target(n.func.value)
                if owner in plain_lists and n.args and _contains_module_ctor(index, mod, n.args[0]):
                    sink.add(
                        "PLAIN_CONTAINER_MODULES", "warning", "structure",
                        f"Modules appended to plain list `self.{owner}` are not registered submodules.",
                        mod.rel, n.lineno, None, "Use nn.ModuleList instead of [].",
                    )
        # ---- UNUSED_LAYER
        family = [ci, *_all_subclasses(ci, subclasses)]
        has_forward = any(index.mro_method(c, "forward") is not None for c in family)
        if not has_forward:
            continue
        used: set[str] = set()
        for c in {k.key: k for f in family for k in index.mro_classes(f)}.values():
            for name, m in c.methods.items():
                if name == "__init__":
                    for n in ast.walk(m):
                        # self.x used as an argument while building other modules counts as use
                        if isinstance(n, ast.Call):
                            for a in [*n.args, *[k.value for k in n.keywords]]:
                                for sub in ast.walk(a):
                                    if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == "self":
                                        used.add(sub.attr)
                    continue
                for n in ast.walk(m):
                    if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self":
                        used.add(n.attr)
                    elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "getattr":
                        used.update(_string_consts(n))
        for attr, line in declared.items():
            if attr not in used:
                sink.add(
                    "UNUSED_LAYER", "warning", "ml_lint",
                    f"`self.{attr}` is declared in `{ci.name}.__init__` but never used in forward() "
                    "(dead layer: wasted parameters/memory, and DDP fails without "
                    "find_unused_parameters=True).",
                    mod.rel, line, None, f"Remove `self.{attr}` or call it in forward().",
                )


def _string_consts(call: ast.Call) -> set[str]:
    return {a.value for a in call.args if isinstance(a, ast.Constant) and isinstance(a.value, str)}


def _all_subclasses(ci: ClassInfo, subs: dict[str, list[ClassInfo]]) -> list[ClassInfo]:
    out: list[ClassInfo] = []
    stack = list(subs.get(ci.key, []))
    while stack:
        c = stack.pop()
        if c in out:
            continue
        out.append(c)
        stack.extend(subs.get(c.key, []))
    return out

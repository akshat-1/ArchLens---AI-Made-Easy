"""Repo indexer: parses every .py file once, builds import alias maps and a class table."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path

from archlens.analyzers.tier1_ast.catalog import module_base_framework
from archlens.analyzers.tier1_ast.frameworks import normalize_framework_ref
from archlens.repo import iter_repo_files

# Third-party bases that are nn.Module subclasses.
EXTERNAL_MODULE_BASES = {
    "pytorch_lightning.LightningModule",
    "lightning.LightningModule",
    "lightning.pytorch.LightningModule",
    "pl.LightningModule",
    "L.LightningModule",
}


def normalize_ref(ref: str) -> str:
    """Collapse internal torch / keras / flax paths to their public names."""
    if not ref.startswith("torch."):
        return normalize_framework_ref(ref)
    if ref.startswith("torch.nn.modules."):
        return "torch.nn." + ref.rsplit(".", 1)[-1]
    if ref.startswith("torch.optim.") and ref.count(".") == 3 and not ref.startswith(
        "torch.optim.lr_scheduler."
    ):
        # torch.optim.adamw.AdamW -> torch.optim.AdamW
        return "torch.optim." + ref.rsplit(".", 1)[-1]
    return ref


@dataclass
class PyModule:
    rel: str
    dotted: str
    path: Path
    source: str
    tree: ast.Module | None
    syntax_error: str | None = None
    aliases: dict[str, str] = field(default_factory=dict)
    classes: dict[str, ClassInfo] = field(default_factory=dict)
    functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = field(default_factory=dict)
    constants: dict[str, ast.expr] = field(default_factory=dict)
    managed_regions: list[tuple[int, int]] = field(default_factory=list)

    @property
    def lines(self) -> list[str]:
        return self.source.splitlines()

    def segment(self, node: ast.AST) -> str:
        """Source text of a node (cached UTF-8 line table; ast.get_source_segment re-splits
        the whole file on every call, which dominated runtime on real repos)."""
        seg = None
        lineno, end = getattr(node, "lineno", None), getattr(node, "end_lineno", None)
        col, end_col = getattr(node, "col_offset", None), getattr(node, "end_col_offset", None)
        if None not in (lineno, end, col, end_col):
            lines = self._byte_lines()
            try:
                if lineno == end:
                    seg = lines[lineno - 1][col:end_col].decode("utf-8")
                else:
                    parts = [lines[lineno - 1][col:], *lines[lineno:end - 1], lines[end - 1][:end_col]]
                    seg = b"".join(parts).decode("utf-8")
            except (IndexError, UnicodeDecodeError):
                seg = None
        if seg is None:
            try:
                return ast.unparse(node)
            except Exception:  # pragma: no cover
                return "<expr>"
        return seg

    def _byte_lines(self) -> list[bytes]:
        cache = self.__dict__.get("_blines")
        if cache is None:
            cache = [ln.encode("utf-8") for ln in self.source.splitlines(keepends=True)]
            self.__dict__["_blines"] = cache
        return cache

    def in_managed_region(self, line: int) -> bool:
        return any(a <= line <= b for a, b in self.managed_regions)


@dataclass
class ClassInfo:
    name: str
    key: str  # dotted "pkg.model.Block"
    module: PyModule
    node: ast.ClassDef
    base_refs: list[str] = field(default_factory=list)
    methods: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = field(default_factory=dict)
    is_module: bool = False
    is_dataclass: bool = False
    framework: str = "torch"  # torch | keras | flax | nnx (see frameworks.py)

    @property
    def line_span(self) -> tuple[int, int]:
        return (self.node.lineno, getattr(self.node, "end_lineno", self.node.lineno) or self.node.lineno)


def _dotted_for(rel: str) -> str:
    parts = rel[:-3].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _managed_regions(source: str) -> list[tuple[int, int]]:
    regions: list[tuple[int, int]] = []
    start: int | None = None
    for i, line in enumerate(source.splitlines(), 1):
        s = line.strip()
        if s.startswith("# archlens:managed:start"):
            start = i
        elif s.startswith("# archlens:managed:end") and start is not None:
            regions.append((start, i))
            start = None
    return regions


class RepoIndex:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.modules: dict[str, PyModule] = {}
        self.by_rel: dict[str, PyModule] = {}
        self.classes: dict[str, ClassInfo] = {}
        self._load()

    # ----------------------------------------------------------------- loading
    def _load(self) -> None:
        for rf in iter_repo_files(self.root, {".py"}):
            if rf.rel.startswith("tests/") or "/tests/" in rf.rel:
                continue
            try:
                src = rf.path.read_text(encoding="utf-8-sig")  # tolerate BOM like CPython
            except (OSError, UnicodeDecodeError):
                continue
            dotted = _dotted_for(rf.rel)
            try:
                tree = ast.parse(src, filename=rf.rel)
                err = None
            except SyntaxError as e:
                tree, err = None, f"{e.msg} (line {e.lineno})"
            mod = PyModule(rf.rel, dotted, rf.path, src, tree, err, managed_regions=_managed_regions(src))
            self.modules[dotted] = mod
            self.by_rel[rf.rel] = mod
        for mod in self.modules.values():
            if mod.tree is not None:
                self._collect_defs(mod)
        for mod in self.modules.values():
            if mod.tree is not None:
                self._collect_imports(mod)
        for ci in self.classes.values():
            ci.base_refs = [self.follow_reexport(r) for b in ci.node.bases if (r := self.qualname(ci.module, b))]
        self._mark_modules()

    def _collect_defs(self, mod: PyModule) -> None:
        assert mod.tree is not None
        for stmt in mod.tree.body:
            if isinstance(stmt, ast.ClassDef):
                key = f"{mod.dotted}.{stmt.name}" if mod.dotted else stmt.name
                ci = ClassInfo(stmt.name, key, mod, stmt)
                for b in stmt.body:
                    if isinstance(b, ast.FunctionDef | ast.AsyncFunctionDef):
                        ci.methods[b.name] = b
                ci.is_dataclass = any(_decorator_name(d) == "dataclass" for d in stmt.decorator_list)
                mod.classes[stmt.name] = ci
                self.classes[key] = ci
            elif isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef):
                mod.functions[stmt.name] = stmt
            elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(
                stmt.targets[0], ast.Name
            ):
                mod.constants[stmt.targets[0].id] = stmt.value
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value:
                mod.constants[stmt.target.id] = stmt.value

    def find_module(self, target: str, from_mod: PyModule | None = None) -> PyModule | None:
        if target in self.modules:
            return self.modules[target]
        if from_mod is not None:
            pkg = from_mod.dotted.rsplit(".", 1)[0] if "." in from_mod.dotted else ""
            if pkg and f"{pkg}.{target}" in self.modules:
                return self.modules[f"{pkg}.{target}"]
        matches = [m for d, m in self.modules.items() if d.endswith("." + target)]
        return matches[0] if len(matches) == 1 else None

    def _collect_imports(self, mod: PyModule) -> None:
        assert mod.tree is not None
        for node in ast.walk(mod.tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    local = self.find_module(a.name, mod)
                    full = local.dotted if local else a.name
                    if a.asname:
                        mod.aliases[a.asname] = full
                    else:
                        head = a.name.split(".")[0]
                        mod.aliases.setdefault(head, head)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    base_parts = mod.dotted.split(".")
                    if not mod.rel.endswith("__init__.py"):
                        base_parts = base_parts[:-1]
                    base_parts = base_parts[: max(0, len(base_parts) - (node.level - 1))]
                    src = ".".join([*base_parts, node.module] if node.module else base_parts)
                else:
                    src = node.module or ""
                local = self.find_module(src, mod) if src else None
                src_full = local.dotted if local else src
                for a in node.names:
                    if a.name == "*":
                        continue
                    sub = self.find_module(f"{src_full}.{a.name}") if src_full else None
                    mod.aliases[a.asname or a.name] = (
                        sub.dotted if sub else (f"{src_full}.{a.name}" if src_full else a.name)
                    )
        for name in mod.classes:
            mod.aliases.setdefault(name, f"{mod.dotted}.{name}" if mod.dotted else name)
        for name in mod.functions:
            mod.aliases.setdefault(name, f"{mod.dotted}.{name}" if mod.dotted else name)

    def _mark_modules(self) -> None:
        changed = True
        while changed:
            changed = False
            for ci in self.classes.values():
                if ci.is_module:
                    continue
                for b in ci.base_refs:
                    other = self.classes.get(b)
                    fw = module_base_framework(b)
                    if fw is None and b in EXTERNAL_MODULE_BASES:
                        fw = "torch"
                    if fw is None and other is not None and other.is_module:
                        fw = other.framework
                    if fw is not None:
                        ci.is_module = True
                        ci.framework = fw
                        if fw == "flax":
                            ci.is_dataclass = True  # linen modules are dataclasses
                        changed = True
                        break

    def frameworks(self) -> set[str]:
        return {c.framework for c in self.classes.values() if c.is_module}

    # -------------------------------------------------------------- resolution
    def qualname(self, mod: PyModule, expr: ast.AST) -> str | None:
        if isinstance(expr, ast.Name):
            ref = mod.aliases.get(expr.id)
            return normalize_ref(ref) if ref else None
        if isinstance(expr, ast.Attribute):
            base = self.qualname(mod, expr.value)
            if base is None:
                return None
            sub = self.modules.get(base)
            if sub is not None and expr.attr in sub.aliases:
                return normalize_ref(sub.aliases[expr.attr])
            return normalize_ref(f"{base}.{expr.attr}")
        return None

    def follow_reexport(self, ref: str, depth: int = 0) -> str:
        """`pkg.Name` re-exported from `pkg/__init__.py` -> its defining `pkg.sub.Name`."""
        if depth > 8 or ref in self.classes or "." not in ref:
            return ref
        modname, name = ref.rsplit(".", 1)
        mod = self.modules.get(modname)
        if mod is None or name in mod.classes or name in mod.functions:
            return ref
        target = mod.aliases.get(name)
        if target and target != ref:
            return self.follow_reexport(normalize_ref(target), depth + 1)
        return ref

    def class_for(self, ref: str | None) -> ClassInfo | None:
        if not ref:
            return None
        return self.classes.get(ref) or self.classes.get(self.follow_reexport(ref))

    def function_for(self, ref: str | None) -> tuple[PyModule, ast.FunctionDef] | None:
        if ref:
            ref = self.follow_reexport(ref)
        if not ref or "." not in ref:
            mod = self.modules.get("")
            if ref and mod and ref in mod.functions:
                return mod, mod.functions[ref]  # type: ignore[return-value]
            return None
        modname, fname = ref.rsplit(".", 1)
        mod = self.modules.get(modname)
        if mod and fname in mod.functions:
            return mod, mod.functions[fname]  # type: ignore[return-value]
        return None

    def module_classes(self) -> list[ClassInfo]:
        return sorted((c for c in self.classes.values() if c.is_module), key=lambda c: c.key)

    def mro_method(self, ci: ClassInfo, name: str) -> tuple[ClassInfo, ast.FunctionDef] | None:
        seen: set[str] = set()
        stack = [ci]
        while stack:
            c = stack.pop(0)
            if c.key in seen:
                continue
            seen.add(c.key)
            if name in c.methods:
                return c, c.methods[name]  # type: ignore[return-value]
            for b in c.base_refs:
                bc = self.classes.get(b)
                if bc is not None:
                    stack.append(bc)
        return None

    def class_attr(self, ci: ClassInfo, name: str) -> tuple[ClassInfo, ast.expr] | None:
        """The class-body value of ``name`` (``expansion = 4``), searched along the MRO. None when the repo
        reassigns it anywhere (``Linear.dtype = torch.float8_e4m3fn``): then its value depends on run time."""
        if not hasattr(self, "_reassigned"):
            self._reassigned: set[tuple[str, str]] = set()
            for mod in self.modules.values():
                for n in ast.walk(mod.tree) if mod.tree is not None else ():
                    for t in n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(
                            n, ast.AugAssign | ast.AnnAssign) else []:
                        if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name):
                            self._reassigned.add((t.value.id, t.attr))
        for c in self.mro_classes(ci):
            for st in c.node.body:
                t = st.targets[0] if isinstance(st, ast.Assign) and len(st.targets) == 1 else \
                    st.target if isinstance(st, ast.AnnAssign) and st.value is not None else None
                if isinstance(t, ast.Name) and t.id == name:
                    return None if (c.name, name) in self._reassigned else (c, st.value)  # type: ignore[return-value]
        return None

    def mro_classes(self, ci: ClassInfo) -> list[ClassInfo]:
        out: list[ClassInfo] = []
        stack = [ci]
        while stack:
            c = stack.pop(0)
            if c in out:
                continue
            out.append(c)
            stack.extend(bc for b in c.base_refs if (bc := self.classes.get(b)) is not None)
        return out


def _decorator_name(d: ast.expr) -> str:
    if isinstance(d, ast.Call):
        d = d.func
    if isinstance(d, ast.Attribute):
        return d.attr
    if isinstance(d, ast.Name):
        return d.id
    return ""

"""Static value evaluation with provenance tracking (literals, configs, dataclasses, argparse)."""

from __future__ import annotations

import ast
import json
import math
import operator
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from archlens.analyzers.tier1_ast.indexer import ClassInfo, PyModule, RepoIndex
from archlens.ir.schema import ParamValue

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib


class _Unknown:
    _inst = None

    def __new__(cls):
        if cls._inst is None:
            cls._inst = super().__new__(cls)
        return cls._inst

    def __repr__(self) -> str:
        return "UNKNOWN"

    def __bool__(self) -> bool:
        return False


UNKNOWN: Any = _Unknown()


@dataclass
class V:
    """A statically evaluated value with provenance."""

    value: Any = UNKNOWN
    prov: str = "unresolved"
    ref: str | None = None
    expr: str | None = None
    config_key: str | None = None

    @property
    def known(self) -> bool:
        return self.value is not UNKNOWN and not isinstance(self.value, _Opaque)

    def to_param(self) -> ParamValue:
        val = to_json(self.value)
        prov = self.prov if val is not None or self.value is None else "unresolved"
        return ParamValue(
            value=val, provenance=prov, ref=self.ref, expr=self.expr, config_key=self.config_key
        )


class _Opaque:
    """Base for structured static objects (config nodes, dataclass instances, ...)."""


@dataclass
class ConfigNode(_Opaque):
    data: Any
    file: str
    keypath: str
    lines: dict[str, int]  # keypath -> line

    def child(self, key: Any) -> V:
        try:
            sub = self.data[key]
        except (KeyError, IndexError, TypeError):
            return V()
        kp = f"{self.keypath}.{key}" if self.keypath else str(key)
        line = self.lines.get(kp)
        ref = f"{self.file}:{line}" if line else self.file
        if isinstance(sub, dict | list):
            return V(ConfigNode(sub, self.file, kp, self.lines), "config", ref, config_key=kp)
        return V(_plain(sub), "config", ref, config_key=kp)

    def items(self) -> list[tuple[str, V]]:
        if isinstance(self.data, dict):
            return [(str(k), self.child(k)) for k in self.data]
        return []


@dataclass
class DataclassInst(_Opaque):
    cls: ClassInfo
    fields: dict[str, V]


@dataclass(frozen=True, eq=False)
class ClassRef(_Opaque):
    """A layer / module class used as a value: ``norm_layer = nn.BatchNorm2d``, ``ResNet(BasicBlock, ...)``,
    ``partial(nn.LayerNorm, eps=1e-6)`` (the preset keyword arguments in ``kwargs``)."""

    q: str
    kwargs: tuple[tuple[str, V], ...] = ()


@dataclass
class ArgsNS(_Opaque):
    fields: dict[str, V] = field(default_factory=dict)


@dataclass
class ParserObj(_Opaque):
    fields: dict[str, V] = field(default_factory=dict)


@dataclass
class PathV(_Opaque):
    path: str  # repo-relative posix path (may contain ..)


@dataclass
class FileHandle(_Opaque):
    path: str


@dataclass
class DictV(_Opaque):
    items_: dict[str, V]


def _plain(x: Any) -> Any:
    """Convert ruamel types to plain python."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_plain(v) for v in x]
    if isinstance(x, bool) or x is None:
        return x
    if isinstance(x, int):
        return int(x)
    if isinstance(x, float):
        return float(x)
    if isinstance(x, str):
        return str(x)
    return x


def to_json(x: Any) -> Any:
    if x is UNKNOWN or isinstance(x, _Opaque):
        if isinstance(x, ConfigNode):
            return _plain(x.data)
        if isinstance(x, DataclassInst):
            return {k: to_json(v.value) for k, v in x.fields.items()}
        return None
    if isinstance(x, V):
        return to_json(x.value)
    if isinstance(x, list | tuple):
        return [to_json(v) for v in x]
    if isinstance(x, dict):
        return {str(k): to_json(v) for k, v in x.items()}
    if isinstance(x, bool | int | float | str) or x is None:
        if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
            return None
        return x
    return None


# ----------------------------------------------------------------- config files
class ConfigLoader:
    def __init__(self, root: Path):
        self.root = root
        self._cache: dict[str, ConfigNode | None] = {}

    def load(self, rel: str) -> ConfigNode | None:
        rel = str(PurePosixPath(rel))
        if rel in self._cache:
            return self._cache[rel]
        node = None
        path = (self.root / rel).resolve()
        try:
            path.relative_to(self.root)
        except ValueError:
            self._cache[rel] = None
            return None
        if path.is_file():
            try:
                text = path.read_text(encoding="utf-8")
                if path.suffix in (".yaml", ".yml"):
                    node = self._yaml(text, rel)
                elif path.suffix == ".json":
                    data = json.loads(text)
                    node = ConfigNode(data, rel, "", _scan_lines(data, text, "json"))
                elif path.suffix == ".toml":
                    data = tomllib.loads(text)
                    node = ConfigNode(data, rel, "", _scan_lines(data, text, "toml"))
            except Exception:
                node = None
        self._cache[rel] = node
        return node

    def _yaml(self, text: str, rel: str) -> ConfigNode:
        from ruamel.yaml import YAML

        y = YAML(typ="rt")
        data = y.load(text)
        lines: dict[str, int] = {}

        def walk(obj: Any, prefix: str) -> None:
            if hasattr(obj, "items") and hasattr(obj, "lc"):
                for k, v in obj.items():
                    kp = f"{prefix}.{k}" if prefix else str(k)
                    try:
                        lines[kp] = obj.lc.key(k)[0] + 1
                    except Exception:
                        pass
                    walk(v, kp)
            elif isinstance(obj, list) and hasattr(obj, "lc"):
                for i, v in enumerate(obj):
                    kp = f"{prefix}.{i}"
                    try:
                        lines[kp] = obj.lc.item(i)[0] + 1
                    except Exception:
                        pass
                    walk(v, kp)

        walk(data, "")
        return ConfigNode(_plain(data) if data is not None else {}, rel, "", lines)


def _scan_lines(data: Any, text: str, kind: str) -> dict[str, int]:
    """Approximate key -> line mapping for JSON/TOML (first occurrence after parent)."""
    lines = text.splitlines()
    out: dict[str, int] = {}

    def find(key: str, start: int) -> int | None:
        pat = (
            re.compile(r'^\s*"' + re.escape(key) + r'"\s*:')
            if kind == "json"
            else re.compile(r"^\s*(\[+\s*)?([\w.\-\"']*\.)?\"?" + re.escape(key) + r"\"?\s*(=|\])")
        )
        for i in range(start, len(lines)):
            if pat.search(lines[i]):
                return i + 1
        return None

    def walk(obj: Any, prefix: str, start: int) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                kp = f"{prefix}.{k}" if prefix else str(k)
                ln = find(str(k), start)
                if ln:
                    out[kp] = ln
                walk(v, kp, (ln or start + 1) - 1)

    walk(data, "", 0)
    return out


# ------------------------------------------------------------------- evaluator
_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_CMPOPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}
_SAFE_BUILTINS = {
    "int": int, "float": float, "max": max, "min": min, "abs": abs, "round": round,
    "len": len, "bool": bool, "sum": sum, "tuple": tuple, "list": list, "str": str,
}
_CONFIG_LOADERS = {
    "yaml.safe_load", "yaml.load", "yaml.full_load", "json.load", "tomllib.load", "tomli.load",
    "toml.load", "omegaconf.OmegaConf.load", "OmegaConf.load", "json.loads",
}


class Evaluator:
    """Evaluates expressions against an env of name -> V, with provenance."""

    def __init__(
        self,
        index: RepoIndex,
        mod: PyModule,
        env: dict[str, V] | None = None,
        configs: ConfigLoader | None = None,
        self_env: dict[str, V] | None = None,
    ):
        self.index = index
        self.mod = mod
        self.env: dict[str, V] = env if env is not None else {}
        self.configs = configs or ConfigLoader(index.root)
        self.self_env = self_env
        self._const_stack: set[str] = set()

    # ----------------------------------------------------------- helpers
    def loc(self, node: ast.AST) -> str:
        return f"{self.mod.rel}:{getattr(node, 'lineno', 0)}:{getattr(node, 'col_offset', 0)}"

    def text(self, node: ast.AST) -> str:
        return self.mod.segment(node)

    def lookup(self, name: str) -> V:
        if name in self.env:
            return self.env[name]
        if name in self.mod.constants and name not in self._const_stack:
            self._const_stack.add(name)
            try:
                return self.eval(self.mod.constants[name])
            finally:
                self._const_stack.discard(name)
        if name == "__file__":
            return V(PathV(self.mod.rel), "literal")
        q = self.index.qualname(self.mod, ast.Name(id=name))  # from .vgg import cfgs
        if q and "." in q and len(self._const_stack) < 8:
            dotted, _, attr = q.rpartition(".")
            other = self.index.modules.get(dotted)
            if other is not None and other is not self.mod and attr in other.constants:
                self._const_stack.add(name)
                try:
                    return Evaluator(self.index, other, {}, self.configs).eval(other.constants[attr])
                finally:
                    self._const_stack.discard(name)
        return self._class_ref(ast.Name(id=name), name)

    def _class_ref(self, node: ast.expr, text: str) -> V:
        """A name that refers to a layer or repo class evaluates to a ClassRef (still not a 'known' value)."""
        from archlens.analyzers.tier1_ast.catalog import layer_info

        q = self.index.qualname(self.mod, node)
        if q and (layer_info(q) is not None or self.index.class_for(q) is not None):
            return V(ClassRef(q), "literal", None, text)
        return V(expr=text)

    # ----------------------------------------------------------- main
    def eval(self, node: ast.AST | None) -> V:
        if node is None:
            return V(None, "literal")
        try:
            return self._eval(node)
        except RecursionError:  # pragma: no cover
            return V()
        except Exception:
            return V(expr=self.text(node))

    def _eval(self, node: ast.AST) -> V:
        if isinstance(node, ast.Constant):
            return V(node.value, "literal", self.loc(node), self.text(node))
        if isinstance(node, ast.Name):
            return self.lookup(node.id)
        if isinstance(node, ast.Attribute):
            return self._attribute(node)
        if isinstance(node, ast.Subscript):
            return self._subscript(node)
        if isinstance(node, ast.UnaryOp):
            v = self.eval(node.operand)
            if not v.known:
                return V(expr=self.text(node))
            if isinstance(node.op, ast.USub):
                return V(-v.value, v.prov if v.prov == "literal" else "expression", self.loc(node) if v.prov == "literal" else v.ref, self.text(node), v.config_key)
            if isinstance(node.op, ast.Not):
                return V(not v.value, "expression", v.ref, self.text(node))
            if isinstance(node.op, ast.UAdd):
                return v
            return V(expr=self.text(node))
        if isinstance(node, ast.BinOp):
            a, b = self.eval(node.left), self.eval(node.right)
            if isinstance(node.op, ast.Div) and isinstance(a.value, PathV):
                if b.known and isinstance(b.value, str):
                    return V(PathV(str(PurePosixPath(a.value.path) / b.value)), "expression")
                if isinstance(b.value, PathV):
                    return V(PathV(str(PurePosixPath(a.value.path) / b.value.path)), "expression")
            fn = _BINOPS.get(type(node.op))
            if fn and a.known and b.known:
                try:
                    return V(fn(a.value, b.value), "expression", self.loc(node), self.text(node))
                except Exception:
                    pass
            return V(expr=self.text(node))
        if isinstance(node, ast.BoolOp):
            # Python semantics: `a or b` / `a and b` return an operand, not a bool.
            vals = [self.eval(v) for v in node.values]
            is_or = isinstance(node.op, ast.Or)
            for v in vals:
                if not v.known and v.value is not None:
                    return V(expr=self.text(node))  # cannot decide short-circuit statically
                if bool(v.value) == is_or:
                    return v
            return vals[-1]
        if isinstance(node, ast.Compare):
            left = self.eval(node.left)
            if not left.known and left.value is not None:
                return V(expr=self.text(node))
            cur = left.value
            for op, comp in zip(node.ops, node.comparators, strict=False):
                r = self.eval(comp)
                if not r.known and r.value is not None:
                    return V(expr=self.text(node))
                fn = _CMPOPS.get(type(op))
                if fn is None:
                    return V(expr=self.text(node))
                if not fn(cur, r.value):
                    return V(False, "expression", expr=self.text(node))
                cur = r.value
            return V(True, "expression", expr=self.text(node))
        if isinstance(node, ast.IfExp):
            t = self.eval(node.test)
            if t.known:
                return self.eval(node.body if t.value else node.orelse)
            return V(expr=self.text(node))
        if isinstance(node, ast.Tuple | ast.List):
            vals = [self.eval(e) for e in node.elts]
            if all(v.known for v in vals):
                provs = {v.prov for v in vals}
                prov = "literal" if provs <= {"literal"} else (provs.pop() if len(provs) == 1 else "expression")
                ref = self.loc(node) if prov == "literal" else (vals[0].ref if vals else None)
                return V([v.value for v in vals], prov, ref, self.text(node))
            return V(expr=self.text(node))
        if isinstance(node, ast.Dict):
            items: dict[str, V] = {}
            for k, v in zip(node.keys, node.values, strict=False):
                if k is None:
                    sub = self.eval(v)
                    if isinstance(sub.value, DictV):
                        items.update(sub.value.items_)
                    continue
                kv = self.eval(k)
                if kv.known:
                    items[str(kv.value)] = self.eval(v)
            return V(DictV(items), "literal", self.loc(node), self.text(node))
        if isinstance(node, ast.Call):
            return self._call(node)
        if isinstance(node, ast.JoinedStr):  # f"blocks_{i}" with known parts
            parts: list[str] = []
            for v in node.values:
                if isinstance(v, ast.Constant):
                    parts.append(str(v.value))
                    continue
                if not isinstance(v, ast.FormattedValue) or v.format_spec is not None or v.conversion != -1:
                    return V(expr=self.text(node))
                sub = self.eval(v.value)
                if not sub.known or not isinstance(sub.value, str | int | float | bool):
                    return V(expr=self.text(node))
                parts.append(str(sub.value))
            return V("".join(parts), "expression", self.loc(node), self.text(node))
        return V(expr=self.text(node))

    def _attribute(self, node: ast.Attribute) -> V:
        if isinstance(node.value, ast.Name) and node.value.id == "self" and self.self_env is not None:
            if node.attr in self.self_env:
                return self.self_env[node.attr]
            return V(expr=self.text(node))
        base = self.eval(node.value)
        obj = base.value
        if isinstance(obj, ConfigNode):
            return obj.child(node.attr)
        if isinstance(obj, DataclassInst | ArgsNS):
            return obj.fields.get(node.attr, V(expr=self.text(node)))
        if isinstance(obj, PathV):
            if node.attr == "parent":
                return V(PathV(str(PurePosixPath(obj.path).parent)), "expression")
            return V(expr=self.text(node))
        if isinstance(obj, DictV) and node.attr in obj.items_:
            return obj.items_[node.attr]
        if isinstance(obj, ClassRef):  # block.expansion: a class attribute
            ci = self.index.class_for(obj.q)
            found = self.index.class_attr(ci, node.attr) if ci is not None else None
            if found is not None:
                return Evaluator(self.index, found[0].module, {}, self.configs).eval(found[1])
            return V(expr=self.text(node))
        q = self.index.qualname(self.mod, node)
        if q:
            if q.startswith("torch.") and q.rsplit(".", 1)[-1] in _DTYPES:
                return V(q.rsplit(".", 1)[-1], "literal", self.loc(node), self.text(node))
            if q == "math.pi":
                return V(math.pi, "literal", self.loc(node), self.text(node))
            dotted, _, attr = q.rpartition(".")  # vgg.cfgs: a constant of another repo module
            other = self.index.modules.get(dotted)
            if other is not None and other is not self.mod and attr in other.constants and len(self._const_stack) < 8:
                self._const_stack.add(q)
                try:
                    return Evaluator(self.index, other, {}, self.configs).eval(other.constants[attr])
                finally:
                    self._const_stack.discard(q)
        return self._class_ref(node, self.text(node))

    def _subscript(self, node: ast.Subscript) -> V:
        base = self.eval(node.value)
        if isinstance(node.slice, ast.Slice):  # hidden_channels[:-1]
            parts = [self.eval(p) if p is not None else V(None, "literal")
                     for p in (node.slice.lower, node.slice.upper, node.slice.step)]
            if base.known and isinstance(base.value, list | tuple | str) and all(
                    p.known and (p.value is None or isinstance(p.value, int)) for p in parts):
                return V(base.value[slice(*(p.value for p in parts))], "expression", base.ref, self.text(node),
                         base.config_key)
            return V(expr=self.text(node))
        key = self.eval(node.slice)
        if not key.known:
            return V(expr=self.text(node))
        obj = base.value
        if isinstance(obj, ConfigNode):
            return obj.child(key.value)
        if isinstance(obj, DictV):
            return obj.items_.get(str(key.value), V(expr=self.text(node)))
        if isinstance(obj, list | tuple | dict | str) and base.known:
            try:
                return V(obj[key.value], base.prov, base.ref, self.text(node), base.config_key)
            except Exception:
                return V(expr=self.text(node))
        return V(expr=self.text(node))

    def _resolve_path(self, v: V) -> str | None:
        obj = v.value
        if isinstance(obj, PathV):
            p = obj.path
        elif isinstance(obj, FileHandle):
            p = obj.path
        elif isinstance(obj, str):
            p = obj
        else:
            return None
        # Paths are relative to the script's dir or the repo root; prefer what exists.
        script_dir = PurePosixPath(self.mod.rel).parent
        cands = []
        if isinstance(obj, PathV) and obj.path.endswith(".py"):
            return None
        cands.append(str(PurePosixPath(*(script_dir / p).parts)))
        cands.append(p)
        for c in cands:
            norm = _normpath(c)
            if norm and (self.index.root / norm).is_file():
                return norm
        return _normpath(cands[-1])

    def _call(self, node: ast.Call) -> V:
        q = self.index.qualname(self.mod, node.func)
        args = node.args
        if q == "typing.cast" and len(args) == 2:
            return self.eval(args[1])
        if q == "functools.partial" and args:  # partial(nn.LayerNorm, eps=1e-6)
            f = self.eval(args[0])
            if isinstance(f.value, ClassRef) and len(args) == 1:
                kw = tuple((k.arg, self.eval(k.value)) for k in node.keywords if k.arg)
                return V(ClassRef(f.value.q, f.value.kwargs + kw), "expression", self.loc(node), self.text(node))
        if q == "torch.get_default_dtype" and not args:  # float32 unless the repo changes it at run time
            return V("float32", "expression", self.loc(node), self.text(node))
        # Path / open / config loaders
        if q in ("pathlib.Path", "Path", "pathlib.PurePath"):
            if args:
                a = self.eval(args[0])
                if isinstance(a.value, PathV):
                    return a
                if a.known and isinstance(a.value, str):
                    return V(PathV(a.value), "literal", a.ref, self.text(node))
            return V()
        if q in ("os.path.dirname",) and args:
            a = self.eval(args[0])
            if isinstance(a.value, PathV):
                return V(PathV(str(PurePosixPath(a.value.path).parent)), "expression")
        if q in ("os.path.join",):
            parts = [self.eval(a) for a in args]
            if parts and all(isinstance(p.value, PathV | str) for p in parts):
                acc = PurePosixPath()
                for p in parts:
                    acc = acc / (p.value.path if isinstance(p.value, PathV) else p.value)
                return V(PathV(str(acc)), "expression")
        if isinstance(node.func, ast.Name) and node.func.id == "open" and args:
            a = self.eval(args[0])
            p = self._resolve_path(a)
            return V(FileHandle(p), "expression") if p else V()
        if q in _CONFIG_LOADERS or (q and q.endswith("OmegaConf.load")):
            if args:
                a = self.eval(args[0])
                p = self._resolve_path(a)
                if p:
                    cfg = self.configs.load(p)
                    if cfg is not None:
                        return V(cfg, "config", f"{cfg.file}", self.text(node))
            return V(expr=self.text(node))
        # argparse
        if q == "argparse.ArgumentParser":
            return V(ParserObj(), "expression")
        if isinstance(node.func, ast.Attribute):
            owner = self.eval(node.func.value)
            if isinstance(owner.value, ParserObj):
                if node.func.attr == "add_argument":
                    self._add_argument(owner.value, node)
                    return V(None, "literal")
                if node.func.attr in ("parse_args", "parse_known_args"):
                    ns = ArgsNS(dict(owner.value.fields))
                    return V(ns, "argparse")
            if isinstance(owner.value, ConfigNode | DictV) and node.func.attr == "get" and args:
                k = self.eval(args[0])
                if k.known:
                    if isinstance(owner.value, ConfigNode):
                        got = owner.value.child(k.value)
                    else:
                        got = owner.value.items_.get(str(k.value), V())
                    if got.known or got.value is None and got.prov != "unresolved":
                        return got
                    if len(args) > 1:
                        return self.eval(args[1])
                return V(expr=self.text(node))
        if isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(args) >= 2:
            owner = self.eval(args[0])
            k = self.eval(args[1])
            if k.known and isinstance(owner.value, DataclassInst | ArgsNS | ConfigNode):
                got = (
                    owner.value.child(k.value)
                    if isinstance(owner.value, ConfigNode)
                    else owner.value.fields.get(k.value, V())
                )
                if got.known or got.prov != "unresolved":
                    return got
                if len(args) > 2:
                    return self.eval(args[2])
            return V(expr=self.text(node))
        if isinstance(node.func, ast.Name) and node.func.id == "dict":
            items = {kw.arg: self.eval(kw.value) for kw in node.keywords if kw.arg}
            return V(DictV(items), "literal", self.loc(node), self.text(node))
        # Dataclass construction
        ci = self.index.class_for(q)
        if ci is not None and ci.is_dataclass:
            return V(self.make_dataclass(ci, node), "dataclass", self.loc(node), self.text(node))
        if ci is not None and not ci.is_module and self.index.mro_method(ci, "__init__") is not None:
            obj = self.make_object(ci, node)
            if obj is not None:
                return V(obj, "expression", self.loc(node), self.text(node))
        # Builtins over known args
        if isinstance(node.func, ast.Name) and node.func.id in _SAFE_BUILTINS and not node.keywords:
            vals = [self.eval(a) for a in args]
            if all(v.known for v in vals):
                try:
                    res = _SAFE_BUILTINS[node.func.id](*[v.value for v in vals])
                    return V(res, "expression", self.loc(node), self.text(node))
                except Exception:
                    pass
        if q in ("math.sqrt", "math.ceil", "math.floor", "math.log2", "math.log") and args:
            vals = [self.eval(a) for a in args]
            if all(v.known for v in vals):
                try:
                    res = getattr(math, q.split(".")[1])(*[v.value for v in vals])
                    return V(res, "expression", self.loc(node), self.text(node))
                except Exception:
                    pass
        return V(expr=self.text(node))

    def _add_argument(self, parser: ParserObj, node: ast.Call) -> None:
        dest = None
        for kw in node.keywords:
            if kw.arg == "dest":
                d = self.eval(kw.value)
                if d.known:
                    dest = d.value
        if dest is None:
            names = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
            longs = [n for n in names if n.startswith("--")]
            pick = longs[0] if longs else (names[0] if names else None)
            if pick is None:
                return
            dest = pick.lstrip("-").replace("-", "_")
        default = V(None, "argparse", self.loc(node))
        for kw in node.keywords:
            if kw.arg == "default":
                d = self.eval(kw.value)
                default = V(d.value, "argparse", d.ref or self.loc(kw.value), d.expr)
            elif kw.arg == "action" and isinstance(kw.value, ast.Constant):
                if kw.value.value == "store_true" and default.value is None:
                    default = V(False, "argparse", self.loc(node))
                elif kw.value.value == "store_false" and default.value is None:
                    default = V(True, "argparse", self.loc(node))
        parser.fields[dest] = default

    def make_dataclass(self, ci: ClassInfo, call: ast.Call | None) -> DataclassInst:
        fields: dict[str, V] = {}
        order: list[str] = []
        fev = Evaluator(self.index, ci.module, {}, self.configs)
        for stmt in ci.node.body:
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                name = stmt.target.id
                order.append(name)
                if stmt.value is not None:
                    v = fev.eval(stmt.value)
                    if isinstance(stmt.value, ast.Call) and _is_field_call(stmt.value):
                        v = V()
                        for kw in stmt.value.keywords:
                            if kw.arg == "default":
                                v = fev.eval(kw.value)
                    if v.prov == "literal":
                        v = V(v.value, "dataclass", v.ref, v.expr)
                    fields[name] = v
                else:
                    fields[name] = V(expr=name)
        if call is not None:
            for i, a in enumerate(call.args):
                if i < len(order):
                    fields[order[i]] = self.eval(a)
            for kw in call.keywords:
                if kw.arg:
                    fields[kw.arg] = self.eval(kw.value)
                else:
                    sub = self.eval(kw.value)
                    for k, v in _mapping_items(sub):
                        fields[k] = v
        return DataclassInst(ci, fields)


_OBJ_DEPTH: list[int] = [0]


def _exec_init(ev: Evaluator, body: list[ast.stmt], fields: dict[str, V]) -> None:
    for st in body:
        if isinstance(st, ast.Assign | ast.AnnAssign) and st.value is not None:
            targets = st.targets if isinstance(st, ast.Assign) else [st.target]
            val = ev.eval(st.value)
            for t in targets:
                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                    fields[t.attr] = val
                elif isinstance(t, ast.Name):
                    ev.env[t.id] = val
        elif isinstance(st, ast.If):
            test = ev.eval(st.test)
            if test.known:
                _exec_init(ev, st.body if test.value else st.orelse, fields)
            else:
                _exec_init(ev, st.body, fields)
                _exec_init(ev, st.orelse, fields)
        elif isinstance(st, ast.With | ast.Try):
            _exec_init(ev, st.body, fields)


def _make_object(self: Evaluator, ci: ClassInfo, call: ast.Call | None) -> DataclassInst | None:
    """Statically instantiate a plain config class (e.g. HF ``PretrainedConfig`` subclasses):
    bind ``__init__`` args (defaults + call site) and collect ``self.x = ...`` assignments."""
    found = self.index.mro_method(ci, "__init__")
    if found is None or _OBJ_DEPTH[0] > 4:
        return None
    owner, fn = found
    _OBJ_DEPTH[0] += 1
    try:
        fev = Evaluator(self.index, owner.module, {}, self.configs)
        a = fn.args
        names = [p.arg for p in a.posonlyargs + a.args][1:]
        env: dict[str, V] = {}
        offset = len(names) - len(a.defaults)
        for i, n in enumerate(names):
            if i >= offset:
                d = fev.eval(a.defaults[i - offset])
                env[n] = V(d.value, "default_arg" if d.prov == "literal" else d.prov, d.ref, d.expr, d.config_key)
            else:
                env[n] = V(expr=n)
        for kwa, d in zip(a.kwonlyargs, a.kw_defaults, strict=False):
            env[kwa.arg] = fev.eval(d) if d is not None else V(expr=kwa.arg)
        extra: dict[str, V] = {}
        if call is not None:
            for i, arg in enumerate(call.args):
                if i < len(names) and not isinstance(arg, ast.Starred):
                    env[names[i]] = self.eval(arg)
            for kw in call.keywords:
                if kw.arg is None:
                    for k, v in _mapping_items(self.eval(kw.value)):
                        (env if k in env else extra)[k] = v
                elif kw.arg in env:
                    env[kw.arg] = self.eval(kw.value)
                else:
                    extra[kw.arg] = self.eval(kw.value)
        fields: dict[str, V] = {}
        # class-level attributes (e.g. model_type = "dp_vla")
        for c in reversed(self.index.mro_classes(ci)):
            cev = Evaluator(self.index, c.module, {}, self.configs)
            for st in c.node.body:
                if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                    fields[st.targets[0].id] = cev.eval(st.value)
        fields.update(extra)  # **kwargs stored as attributes (HF behavior)
        fev.env.update(env)
        _exec_init(fev, fn.body, fields)
        return DataclassInst(ci, fields)
    finally:
        _OBJ_DEPTH[0] -= 1


Evaluator.make_object = _make_object  # type: ignore[attr-defined]


DTYPE_BYTES = {"float32": 4, "float": 4, "float16": 2, "half": 2, "bfloat16": 2, "float64": 8, "double": 8,
               "int8": 1, "int32": 4, "int64": 8, "long": 8, "uint8": 1, "bool": 1, "float8_e4m3fn": 1,
               "float8_e5m2": 1}

_DTYPES = {
    "float32", "float", "float16", "half", "bfloat16", "float64", "double", "int8", "int32",
    "int64", "long", "uint8", "bool", "float8_e4m3fn", "float8_e5m2",
}


def _is_field_call(call: ast.Call) -> bool:
    f = call.func
    return (isinstance(f, ast.Name) and f.id == "field") or (
        isinstance(f, ast.Attribute) and f.attr == "field"
    )


def _normpath(p: str) -> str | None:
    parts: list[str] = []
    for seg in PurePosixPath(p).parts:
        if seg in ("", "."):
            continue
        if seg == "..":
            if not parts:
                return None
            parts.pop()
        else:
            parts.append(seg)
    return "/".join(parts) if parts else None


def _mapping_items(v: V) -> list[tuple[str, V]]:
    obj = v.value
    if isinstance(obj, ConfigNode):
        return obj.items()
    if isinstance(obj, DictV):
        return list(obj.items_.items())
    if isinstance(obj, DataclassInst):
        return list(obj.fields.items())
    return []


mapping_items = _mapping_items

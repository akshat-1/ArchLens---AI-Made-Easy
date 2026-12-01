"""Map IR source locations (ast line + UTF-8 byte column) onto LibCST nodes."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field

import libcst as cst
from libcst.metadata import MetadataWrapper, ParentNodeProvider, PositionProvider

from archlens.editor import EditError


def read_source(raw: bytes) -> tuple[str, bool]:
    """Decode a source file, remembering a UTF-8 BOM so it can be written back verbatim."""
    bom = raw.startswith(b"\xef\xbb\xbf")
    return raw[3 if bom else 0:].decode("utf-8"), bom


def encode_source(text: str, bom: bool) -> bytes:
    return (b"\xef\xbb\xbf" if bom else b"") + text.encode("utf-8")


@dataclass
class Located:
    """A parsed module with position + parent indexes over ``wrapper.module``."""

    text: str
    module: cst.Module
    pos: dict[cst.CSTNode, object]
    parent: dict[cst.CSTNode, cst.CSTNode]
    by_start: dict[tuple[int, int], list[cst.CSTNode]] = field(default_factory=dict)
    lines: list[str] = field(default_factory=list)

    @classmethod
    def parse(cls, text: str) -> Located:
        try:
            mod = cst.parse_module(text)
        except cst.ParserSyntaxError as e:
            raise EditError(f"could not parse source: {e.message}") from e
        wrapper = MetadataWrapper(mod, unsafe_skip_copy=True)
        pos = wrapper.resolve(PositionProvider)
        parent = wrapper.resolve(ParentNodeProvider)
        by_start: dict[tuple[int, int], list[cst.CSTNode]] = defaultdict(list)
        for node, rng in pos.items():
            by_start[(rng.start.line, rng.start.column)].append(node)
        return cls(text, mod, dict(pos), dict(parent), dict(by_start), text.splitlines())

    # ------------------------------------------------------------------ lookups
    def char_col(self, line: int, byte_col: int) -> int:
        if not (1 <= line <= len(self.lines)):
            return byte_col
        return len(self.lines[line - 1].encode("utf-8")[:byte_col].decode("utf-8", errors="ignore"))

    def nodes_at(self, line: int, byte_col: int) -> list[cst.CSTNode]:
        return self.by_start.get((line, self.char_col(line, byte_col)), [])

    def find(self, line: int, byte_col: int, pred: Callable[[cst.CSTNode], bool]) -> cst.CSTNode | None:
        """Smallest node starting at (line, col) that satisfies ``pred``."""
        cands = [n for n in self.nodes_at(line, byte_col) if pred(n)]
        if not cands:
            return None
        return min(cands, key=self.span_len)

    def span_len(self, n: cst.CSTNode) -> int:
        r = self.pos[n]
        return (r.end.line - r.start.line) * 100_000 + (r.end.column - r.start.column)  # type: ignore[attr-defined]

    def code(self, n: cst.CSTNode) -> str:
        return self.module.code_for_node(n)

    def ancestors(self, n: cst.CSTNode):
        cur = self.parent.get(n)
        while cur is not None:
            yield cur
            cur = self.parent.get(cur)

    def enclosing(self, n: cst.CSTNode, kind: type) -> cst.CSTNode | None:
        for a in self.ancestors(n):
            if isinstance(a, kind):
                return a
        return None

    def statement(self, n: cst.CSTNode) -> cst.CSTNode:
        """The simple/compound statement that directly contains ``n``."""
        for a in [n, *self.ancestors(n)]:
            if isinstance(a, cst.SimpleStatementLine | cst.BaseCompoundStatement):
                return a
        raise EditError("expression is not inside a statement")

    def class_named(self, name: str) -> cst.ClassDef | None:
        for n in self.module.body:
            if isinstance(n, cst.ClassDef) and n.name.value == name:
                return n
        for n in self.pos:
            if isinstance(n, cst.ClassDef) and n.name.value == name:
                return n
        return None


def method(cls: cst.ClassDef, name: str) -> cst.FunctionDef | None:
    body = cls.body.body if isinstance(cls.body, cst.IndentedBlock) else []
    for s in body:
        if isinstance(s, cst.FunctionDef) and s.name.value == name:
            return s
    return None


def is_self_attr(n: cst.CSTNode, attr: str | None = None) -> bool:
    return (
        isinstance(n, cst.Attribute)
        and isinstance(n.value, cst.Name)
        and n.value.value == "self"
        and (attr is None or n.attr.value == attr)
    )


def is_literal(n: cst.CSTNode) -> bool:
    if isinstance(n, cst.Integer | cst.Float | cst.Imaginary | cst.SimpleString | cst.ConcatenatedString):
        return True
    if isinstance(n, cst.Name) and n.value in ("True", "False", "None"):
        return True
    if isinstance(n, cst.UnaryOperation) and isinstance(n.operator, cst.Minus | cst.Plus):
        return is_literal(n.expression)
    if isinstance(n, cst.Tuple | cst.List):
        return all(is_literal(e.value) for e in n.elements)
    return False


def py_literal(value: object) -> str:
    """Python source for a JSON-ish value."""
    if isinstance(value, bool) or value is None:
        return repr(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        r = repr(value)
        if r in ("inf", "-inf", "nan"):
            return f'float("{r}")'
        return re.sub(r"e([+-])0+(\d)", r"e\1\2", r)  # 1e-05 -> 1e-5
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(value, list | tuple):
        inner = ", ".join(py_literal(v) for v in value)
        if isinstance(value, tuple):
            return f"({inner},)" if len(value) == 1 else f"({inner})"
        return f"[{inner}]"
    raise EditError(f"unsupported value {value!r}")

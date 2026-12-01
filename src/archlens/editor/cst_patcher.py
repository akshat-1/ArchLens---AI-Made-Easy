"""Apply one declarative edit operation to an in-memory workspace with LibCST.

Four kinds of change, each touching only the code that must change:

1. *Value patch:* replace one literal (or one constructor argument when detaching).
2. *Container patch:* insert/delete/reorder elements of a literal ``nn.Sequential(...)``.
3. *Paired patch:* append ``self.<attr> = Block(...)`` to ``__init__`` and splice the call (or a
   residual ``v + self.<attr>(v)``) into exactly the expression that carries the chosen edge.
4. *Managed synthesis:* palette templates become a class inside an ArchLens-managed region.

Node and edge ids always refer to the IR of the workspace *before* this operation (the
verifier re-analyzes between operations), so edits compose.
"""

from __future__ import annotations

import keyword
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import libcst as cst

from archlens.analyzers.tier1_ast.catalog import TORCH_LAYERS
from archlens.editor import EditError
from archlens.editor.locator import (
    Located,
    encode_source,
    is_literal,
    is_self_attr,
    method,
    py_literal,
    read_source,
)
from archlens.editor.managed_synth import ensure_template_class, template_for
from archlens.editor.yaml_patcher import patch_config
from archlens.ir.patch_schema import (
    DeleteBlockOp,
    EditOperation,
    InsertBlockOnEdgeOp,
    ReorderContainerOp,
    UpdateParamOp,
)
from archlens.ir.schema import ArchIR, Node, SourceLoc

BINOPS = {"Add": cst.Add, "Sub": cst.Subtract, "Mul": cst.Multiply, "Div": cst.Divide, "MatMul": cst.MatrixMultiply}


# ----------------------------------------------------------------------------- workspace
@dataclass
class Workspace:
    """Lazily loaded file texts; only files that differ from disk are written anywhere."""

    root: Path
    texts: dict[str, str] = field(default_factory=dict)
    original: dict[str, bytes | None] = field(default_factory=dict)
    bom: dict[str, bool] = field(default_factory=dict)

    def get(self, rel: str) -> str:
        if rel not in self.texts:
            p = self.root / rel
            if not p.is_file():
                raise EditError(f"file not found: {rel}")
            raw = p.read_bytes()
            self.original[rel] = raw
            self.texts[rel], self.bom[rel] = read_source(raw)
        return self.texts[rel]

    def set(self, rel: str, text: str) -> None:
        if rel not in self.texts:
            if (self.root / rel).is_file():
                self.get(rel)
            else:
                self.original[rel] = None
        self.texts[rel] = text

    def changed(self) -> dict[str, bytes]:
        out = {}
        for rel, text in self.texts.items():
            data = encode_source(text, self.bom.get(rel, False))
            if data != self.original.get(rel):
                out[rel] = data
        return out


class _Edit(cst.CSTTransformer):
    """Identity-keyed replace / insert-before / insert-after / remove in one pass."""

    def __init__(self) -> None:
        self.replace: dict[int, Callable[[cst.CSTNode], cst.CSTNode]] = {}
        self.extra: dict[int, list[Callable[[cst.CSTNode], cst.CSTNode]]] = {}
        self.before: dict[int, list[cst.CSTNode]] = {}
        self.after: dict[int, list[cst.CSTNode]] = {}
        self.remove: set[int] = set()

    def remove_stmt(self, loc: Located, stmt: cst.CSTNode) -> None:
        """Delete a statement but hand its leading blank lines/comments to the next one."""
        self.remove.add(id(stmt))
        lead = list(getattr(stmt, "leading_lines", []))
        parent = loc.parent.get(stmt)
        body = list(getattr(parent, "body", []))
        if lead and stmt in body:
            nxt = next((b for b in body[body.index(stmt) + 1:] if id(b) not in self.remove), None)
            if nxt is not None:
                self.extra.setdefault(id(nxt), []).append(
                    lambda u: u.with_changes(leading_lines=[*lead, *u.leading_lines]))

    def on_leave(self, original_node, updated_node):  # type: ignore[override]
        k = id(original_node)
        if k in self.remove:
            return cst.RemovalSentinel.REMOVE
        if k in self.replace:
            updated_node = self.replace[k](updated_node)
        for fn in self.extra.get(k, []):
            updated_node = fn(updated_node)
        pre, post = self.before.get(k, []), self.after.get(k, [])
        if pre or post:
            return cst.FlattenSentinel([*pre, updated_node, *post])
        return updated_node

    def run(self, loc: Located) -> str:
        return loc.module.visit(self).code


# ----------------------------------------------------------------------------- helpers
def _node(ir: ArchIR, nid: str) -> Node:
    for n in ir.nodes:
        if n.id == nid:
            return n
    raise EditError(f"unknown node {nid!r}")


def _class_name(ref: str | None) -> str:
    return (ref or "").rsplit(".", 1)[-1]


def _parse_ref(ref: str | None) -> tuple[str, int, int | None]:
    if not ref:
        raise EditError("value has no source reference")
    parts = ref.rsplit(":", 2)
    if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
        return parts[0], int(parts[1]), int(parts[2])
    file, _, line = ref.rpartition(":")
    if not line.isdigit():
        raise EditError(f"bad source reference {ref!r}")
    return file, int(line), None


def _call_at(loc: Located, at: SourceLoc) -> cst.Call:
    call = loc.find(at.line, at.col, lambda n: isinstance(n, cst.Call))
    if call is None:
        nodes = loc.nodes_at(at.line, at.col)
        for n in nodes:
            stmt = loc.statement(n)
            if isinstance(stmt, cst.SimpleStatementLine):
                for small in stmt.body:
                    if isinstance(small, cst.Assign | cst.AnnAssign) and isinstance(small.value, cst.Call):
                        return small.value
    if not isinstance(call, cst.Call):
        raise EditError(f"no constructor call at {at.file}:{at.line}")
    return call


def _ctor_param_names(node: Node, ir: ArchIR) -> list[str]:
    name = _class_name(node.class_ref)
    if (node.class_ref or "").startswith("torch.") and name in TORCH_LAYERS:
        return list(TORCH_LAYERS[name].params)
    for rm in ir.repo_modules:
        if rm.class_ref == node.class_ref:
            return list(rm.init_params)
    return []


def _clean(c):
    """A comma with the same layout but without the trailing comment of the line it came from."""
    if isinstance(c, cst.Comma) and isinstance(c.whitespace_after, cst.ParenthesizedWhitespace):
        ws = c.whitespace_after
        return c.with_changes(whitespace_after=ws.with_changes(
            first_line=cst.TrailingWhitespace(newline=ws.first_line.newline), empty_lines=[]))
    return c


def _relayout(comment_src, layout_src):
    """Comma that keeps ``comment_src``'s trailing comment but ``layout_src``'s next-line indent."""
    a, b = comment_src, layout_src
    if isinstance(a, cst.Comma) and isinstance(b, cst.Comma):
        wa, wb = a.whitespace_after, b.whitespace_after
        if isinstance(wa, cst.ParenthesizedWhitespace) and isinstance(wb, cst.ParenthesizedWhitespace):
            return b.with_changes(whitespace_after=wb.with_changes(first_line=wa.first_line, empty_lines=wa.empty_lines))
        return b
    return _clean(b) if isinstance(b, cst.Comma) else b


def _middle_comma(call: cst.Call):
    args = list(call.args)
    for a in args[:-1]:
        if isinstance(a.comma, cst.Comma):
            return _clean(a.comma)
    lead = call.whitespace_before_args
    if isinstance(lead, cst.ParenthesizedWhitespace):  # one arg per line, single arg so far
        return cst.Comma(whitespace_after=lead.with_changes(
            first_line=cst.TrailingWhitespace(newline=lead.first_line.newline), empty_lines=[]))
    return cst.Comma(whitespace_after=cst.SimpleWhitespace(" "))


def _insert_arg(call: cst.Call, idx: int, value: cst.BaseExpression, kw: str | None = None) -> cst.Call:
    args = list(call.args)
    new = cst.Arg(value=value)
    if kw is not None:
        new = new.with_changes(keyword=cst.Name(kw), equal=cst.AssignEqual(
            whitespace_before=cst.SimpleWhitespace(""), whitespace_after=cst.SimpleWhitespace("")))
    mid = _middle_comma(call)
    if not args:
        return call.with_changes(args=[new])
    if idx >= len(args):
        prev = args[-1]
        trailing = prev.comma
        args[-1] = prev.with_changes(comma=_relayout(prev.comma, mid) if isinstance(prev.comma, cst.Comma) else mid)
        args.append(new.with_changes(comma=_clean(trailing)))
    else:
        args.insert(idx, new.with_changes(comma=mid))
    return call.with_changes(args=args)


def set_call_arg(call: cst.Call, param: str, positional: list[str], value_src: str) -> cst.Call:
    value = cst.parse_expression(value_src)
    args = list(call.args)
    for i, a in enumerate(args):
        if a.keyword is not None and a.keyword.value == param:
            args[i] = a.with_changes(value=value)
            return call.with_changes(args=args)
    if param in positional:
        idx = positional.index(param)
        pos_args = [a for a in args if a.keyword is None and not a.star]
        starred = any(a.star for a in args)
        if idx < len(pos_args) and not starred:
            j = args.index(pos_args[idx])
            args[j] = args[j].with_changes(value=value)
            return call.with_changes(args=args)
    return _insert_arg(call, len(args), value, kw=param)


def _drop_arg(call: cst.Call, idx: int) -> cst.Call:
    args = list(call.args)
    removed = args.pop(idx)
    if args and idx == len(args):  # removed the last one: the new last takes its closing layout
        last = args[-1]
        args[-1] = last.with_changes(comma=_relayout(last.comma, removed.comma)
                                     if isinstance(removed.comma, cst.Comma) else cst.MaybeSentinel.DEFAULT)
    return call.with_changes(args=args)


def _permute_args(call: cst.Call, perm: list[int]) -> cst.Call:
    """Move whole arguments (with their trailing comments) while keeping the line layout."""
    args = list(call.args)
    out = []
    for i, p in enumerate(perm):
        moved = args[p]
        layout = args[i].comma
        out.append(moved.with_changes(comma=_relayout(moved.comma, layout) if isinstance(layout, cst.Comma)
                                      else layout))
    return call.with_changes(args=out)


def _sequential_call(loc: Located, cont: Node) -> cst.Call:
    if not cont.source_init:
        raise EditError(f"{cont.id}: no source location")
    call = _call_at(loc, cont.source_init)
    fn = loc.code(call.func)
    if not fn.endswith("Sequential"):
        raise EditError(f"{cont.id} is not a literal nn.Sequential(...) call")
    if any(a.star or a.keyword for a in call.args):
        raise EditError(f"{cont.id} is built dynamically (nn.Sequential(*layers)); edit it in code or a managed region")
    return call


def _seq_children(ir: ArchIR, cont: Node) -> list[str]:
    kids = [n.id for n in ir.nodes if n.parent_group_id == cont.id and n.id.rsplit(".", 1)[-1].isdigit()]
    return sorted(kids, key=lambda i: int(i.rsplit(".", 1)[-1]))


def _is_sequential(n: Node | None) -> bool:
    return n is not None and n.kind == "container" and _class_name(n.class_ref) == "Sequential"


# ----------------------------------------------------------------------------- imports / naming
def nn_alias(loc: Located) -> tuple[str, str | None]:
    """How this module spells ``torch.nn`` (adding ``from torch import nn`` if needed)."""
    has_torch = False
    for stmt in loc.module.body:
        if not isinstance(stmt, cst.SimpleStatementLine):
            continue
        for s in stmt.body:
            if isinstance(s, cst.Import):
                for a in s.names:
                    name = loc.code(a.name)
                    if name == "torch.nn" and a.asname:
                        return loc.code(a.asname.name), None
                    if name == "torch":
                        has_torch = True
            elif isinstance(s, cst.ImportFrom) and s.module is not None and loc.code(s.module) == "torch":
                if not isinstance(s.names, cst.ImportStar):
                    for a in s.names:
                        if loc.code(a.name) == "nn":
                            return (loc.code(a.asname.name) if a.asname else "nn"), None
    if has_torch:
        return "torch.nn", None
    return "nn", "from torch import nn"


def _module_names(loc: Located) -> set[str]:
    names: set[str] = set()
    for stmt in loc.module.body:
        if isinstance(stmt, cst.ClassDef | cst.FunctionDef):
            names.add(stmt.name.value)
        elif isinstance(stmt, cst.SimpleStatementLine):
            for s in stmt.body:
                if isinstance(s, cst.ImportFrom) and not isinstance(s.names, cst.ImportStar):
                    for a in s.names:
                        names.add(loc.code(a.asname.name) if a.asname else loc.code(a.name).split(".")[0])
                elif isinstance(s, cst.Import):
                    for a in s.names:
                        names.add(loc.code(a.asname.name) if a.asname else loc.code(a.name).split(".")[0])
    return names


def _add_import(ed: _Edit, loc: Located, line: str) -> None:
    stmt = cst.parse_statement(line + "\n")
    body = loc.module.body
    last_import = None
    for s in body:
        if isinstance(s, cst.SimpleStatementLine) and all(isinstance(x, cst.Import | cst.ImportFrom) for x in s.body):
            last_import = s
    if last_import is not None:
        ed.after.setdefault(id(last_import), []).append(stmt)
        return
    first = next((s for s in body if not (isinstance(s, cst.SimpleStatementLine)
                                          and isinstance(s.body[0], cst.Expr)
                                          and isinstance(s.body[0].value, cst.SimpleString))), None)
    if first is None:
        raise EditError("cannot place an import in an empty module")
    ed.before.setdefault(id(first), []).append(stmt)


def snake(name: str) -> str:
    s = re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", name).lower()
    return re.sub(r"[^a-z0-9_]", "_", s).strip("_") or "block"


def class_attrs(loc: Located, cls: cst.ClassDef) -> set[str]:
    taken = set()
    for n in loc.pos:
        if isinstance(n, cst.Attribute) and is_self_attr(n) and loc.enclosing(n, cst.ClassDef) is cls:
            taken.add(n.attr.value)
    body = cls.body.body if isinstance(cls.body, cst.IndentedBlock) else []
    for s in body:
        if isinstance(s, cst.FunctionDef | cst.ClassDef):
            taken.add(s.name.value)
    return taken


TEMPLATE_ATTRS = {"ResidualBlock": "res_block", "PreNormTransformer": "transformer_block", "SwiGLUMLP": "swiglu",
                  "ConvNormAct": "conv_norm_act", "SEBlock": "se_block"}


def pick_attr(requested: str | None, block_cls: str, taken: set[str]) -> str:
    if requested:
        if not requested.isidentifier() or keyword.iskeyword(requested):
            raise EditError(f"{requested!r} is not a valid Python identifier")
        if requested in taken:
            raise EditError(f"attribute {requested!r} already exists in this module")
        return requested
    base = TEMPLATE_ATTRS.get(block_cls) or snake(block_cls)
    if base not in taken:
        return base
    k = 2
    while f"{base}_{k}" in taken:
        k += 1
    return f"{base}_{k}"


# ----------------------------------------------------------------------------- block reference
@dataclass
class BlockRef:
    expr: str  # how to spell the class in the target module
    imports: list[str]
    template: object | None = None


def block_ref(block_type: str, loc: Located, rel: str, ir: ArchIR) -> BlockRef:
    if template_for(block_type) is not None:
        alias, imp = nn_alias(loc)
        return BlockRef("", [imp] if imp else [], template_for(block_type))
    if block_type.startswith("torch.nn."):
        name = block_type[len("torch.nn."):]
        if "." in name or not name.isidentifier():
            raise EditError(f"unsupported block type {block_type!r}")
        alias, imp = nn_alias(loc)
        return BlockRef(f"{alias}.{name}", [imp] if imp else [])
    for rm in ir.repo_modules:
        if rm.class_ref == block_type:
            if rm.file == rel:
                return BlockRef(rm.name, [])
            mod = block_type.rsplit(".", 1)[0]
            if rm.name in _module_names(loc):
                return BlockRef(rm.name, [])
            return BlockRef(rm.name, [f"from {mod} import {rm.name}"])
    raise EditError(f"unknown block type {block_type!r} (use torch.nn.<Layer>, a repo class or a template)")


def ctor_src(expr: str, params: dict) -> str:
    return f"{expr}({', '.join(f'{k}={py_literal(v)}' for k, v in params.items())})"


# ----------------------------------------------------------------------------- forward-site matching
def _op_name(n: Node) -> str:
    return n.label


def locate_use(loc: Located, n: Node) -> cst.CSTNode | None:
    """The expression that evaluates node ``n`` at its forward call site."""
    at = n.source_forward
    if at is None:
        return None
    if n.kind == "op":
        name = _op_name(n)
        if name in BINOPS:
            want = BINOPS[name]
            return loc.find(at.line, at.col, lambda x: isinstance(x, cst.BinaryOperation) and isinstance(x.operator, want))
        short = name.rsplit(".", 1)[-1]

        def is_op_call(x: cst.CSTNode) -> bool:
            if not isinstance(x, cst.Call):
                return False
            f = x.func
            return (isinstance(f, cst.Attribute) and f.attr.value == short) or loc.code(f) == name
        return loc.find(at.line, at.col, is_op_call)
    return loc.find(at.line, at.col, lambda x: isinstance(x, cst.Call))


def _descendants(root: cst.CSTNode):
    stack = [root]
    while stack:
        cur = stack.pop()
        yield cur
        stack.extend(reversed(list(cur.children)))


def _name_in(expr: cst.CSTNode, var: str, loc: Located) -> cst.Name | None:
    for d in _descendants(expr):
        if isinstance(d, cst.Name) and d.value == var:
            par = loc.parent.get(d)
            if isinstance(par, cst.Attribute) and par.attr is d:
                continue  # obj.<var>
            if isinstance(par, cst.Arg) and par.keyword is d:
                continue  # f(<var>=...)
            return d
    return None


def _params_of(fn: cst.FunctionDef) -> list[str]:
    p = fn.params
    return [x.name.value for x in [*p.posonly_params, *p.params, *p.kwonly_params] if x.name.value != "self"]


def find_edge_value(loc: Located, e_t: cst.CSTNode, src: Node, fn: cst.FunctionDef) -> cst.CSTNode:
    """Sub-expression of ``e_t`` that carries the value produced by ``src``."""
    e_s = None
    if src.kind == "input":
        var = src.id.split(":", 1)[1]
        hit = _name_in(e_t, var, loc)
        if hit is not None:
            return hit
    elif src.source_forward is not None:
        e_s = locate_use(loc, src)
    if e_s is not None and e_s is not e_t and e_t in set(loc.ancestors(e_s)):
        return e_s
    if e_s is not None and loc.enclosing(e_s, cst.FunctionDef) is fn:
        stmt = loc.statement(e_s)
        if isinstance(stmt, cst.SimpleStatementLine) and isinstance(stmt.body[0], cst.Assign):
            asg = stmt.body[0]
            if asg.value is e_s and len(asg.targets) == 1 and isinstance(asg.targets[0].target, cst.Name):
                hit = _name_in(e_t, asg.targets[0].target.value, loc)
                if hit is not None:
                    return hit
    for p in _params_of(fn):
        hit = _name_in(e_t, p, loc)
        if hit is not None:
            return hit
    raise EditError(f"could not find where the output of {src.id} enters this expression; "
                    "try a neighbouring edge")


# ----------------------------------------------------------------------------- operations
def apply_update_param(op: UpdateParamOp, ir: ArchIR, ws: Workspace) -> list[str]:
    node = _node(ir, op.node_id)
    if node.kind not in ("module", "container"):
        raise EditError(f"{node.id} has no constructor parameters")
    pv = node.params_spec.get(op.param)
    notes: list[str] = []
    if op.scope == "config_global":
        if pv is None or pv.provenance != "config" or not pv.config_key:
            raise EditError(f"{node.id}.{op.param} does not come from a config file")
        file, line, _ = _parse_ref(pv.ref)
        ws.set(file, patch_config(file, ws.get(file), pv.config_key, op.value, line))
        notes.append(f"updated {file}:{line} `{pv.config_key}` -> {op.value!r} (all uses of this key)")
        return notes
    if op.scope == "literal" and pv is not None:
        if pv.provenance == "config":
            raise EditError(f"{op.param} comes from {pv.ref} (`{pv.config_key}`); choose "
                            "'Update config globally' or 'Detach & hardcode'")
        if pv.provenance in ("expression", "unresolved"):
            raise EditError(f"{op.param} is derived from `{pv.expr or '?'}`; use 'Detach & hardcode' "
                            "to set a literal at this layer")
        file, line, col = _parse_ref(pv.ref)
        if col is None:
            raise EditError(f"no column information for {pv.ref}")
        loc = Located.parse(ws.get(file))
        lit = loc.find(line, col, is_literal)
        if lit is None:
            raise EditError(f"{pv.ref} is not a plain literal; use 'Detach & hardcode'")
        ed = _Edit()
        ed.replace[id(lit)] = lambda _u: cst.parse_expression(py_literal(op.value))
        ws.set(file, ed.run(loc))
        if pv.provenance != "literal":
            notes.append(f"changed the {pv.provenance.replace('_', ' ')} at {pv.ref}; every user of that default changes")
            twins = config_twins(ws.root, op.param, pv.value)
            if twins:
                notes.append(f"heads-up: `{op.param}: {pv.value!r}` is also set in {', '.join(twins)}. If your "
                             "training run loads that file (e.g. via Hydra), it overrides this default: edit it there too")
        return notes
    # detach_literal, or a parameter not passed yet: write it at this layer's constructor call.
    if node.source_init is None:
        raise EditError(f"{node.id} has no constructor call to edit")
    file = node.source_init.file
    loc = Located.parse(ws.get(file))
    call = _call_at(loc, node.source_init)
    positional = _ctor_param_names(node, ir)
    if pv is None and not positional:
        raise EditError(f"{node.class_ref} has no known parameter {op.param!r}")
    if pv is None and op.param not in positional:
        raise EditError(f"{_class_name(node.class_ref)} has no parameter {op.param!r}")
    ed = _Edit()
    ed.replace[id(call)] = lambda u: set_call_arg(u, op.param, positional, py_literal(op.value))  # type: ignore[arg-type]
    ws.set(file, ed.run(loc))
    if node.repeat_count > 1:
        notes.append(f"{node.id} is repeated x{node.repeat_count}; the change applies to every instance")
    return notes


def apply_insert(op: InsertBlockOnEdgeOp, ir: ArchIR, ws: Workspace) -> list[str]:
    edge = next((e for e in ir.edges if e.id == op.edge_id), None)
    if edge is None:
        raise EditError(f"unknown edge {op.edge_id!r}")
    src, tgt = _node(ir, edge.source), _node(ir, edge.target)
    by_id = {n.id: n for n in ir.nodes}
    block_cls = op.block_type.rsplit(".", 1)[-1]

    # ---- container patch: the edge runs between / into / out of a literal nn.Sequential
    cont_id = None
    idx = 0
    sp, tp = by_id.get(src.parent_group_id or ""), by_id.get(tgt.parent_group_id or "")
    if _is_sequential(tp) and tgt.id == f"{tp.id}.0" and (sp is not tp):
        cont_id, idx = tp.id, 0
    elif _is_sequential(sp) and sp is tp:
        cont_id, idx = sp.id, int(src.id.rsplit(".", 1)[-1]) + 1
    elif _is_sequential(sp) and src.id == _seq_children(ir, sp)[-1] and tp is not sp:
        cont_id, idx = sp.id, len(_seq_children(ir, sp))
    if cont_id is not None:
        if op.wrap_residual:
            raise EditError("residual wrapping is not possible inside nn.Sequential; insert a template "
                            "such as Residual Block instead")
        cont = by_id[cont_id]
        rel = cont.source_init.file  # type: ignore[union-attr]
        loc = Located.parse(ws.get(rel))
        call = _sequential_call(loc, cont)
        ref = block_ref(op.block_type, loc, rel, ir)
        ed = _Edit()
        for imp in ref.imports:
            _add_import(ed, loc, imp)
        expr_src = _ctor_for(ref, op, ws, rel, loc, ed)
        ed.replace[id(call)] = lambda u: _insert_arg(u, idx, cst.parse_expression(expr_src))  # type: ignore[arg-type]
        _finish(ws, rel, loc, ed, ref)
        return [f"inserted {block_cls} into {cont_id} at position {idx}"]

    # ---- paired __init__ + forward patch
    if tgt.kind == "output" and src.source_forward is None:
        raise EditError("insert before the output is not supported for this edge")
    rel, loc, value, fn, cls = _splice_site(src, tgt, ws, ir)
    init = method(cls, "__init__")
    if init is None:
        raise EditError(f"class {cls.name.value} has no __init__")
    ref = block_ref(op.block_type, loc, rel, ir)
    attr = pick_attr(op.attr_name, block_cls if ref.template is None else ref.template.name,  # type: ignore[attr-defined]
                     class_attrs(loc, cls))  # type: ignore[arg-type]
    ed = _Edit()
    for imp in ref.imports:
        _add_import(ed, loc, imp)
    expr_src = _ctor_for(ref, op, ws, rel, loc, ed)
    anchor = _init_anchor(init)
    ed.after.setdefault(id(anchor), []).append(cst.parse_statement(f"self.{attr} = {expr_src}\n"))
    if not op.wrap_residual:
        ed.replace[id(value)] = lambda u: cst.Call(func=cst.parse_expression(f"self.{attr}"), args=[cst.Arg(u)])  # type: ignore[arg-type]
    elif isinstance(value, cst.Name):
        v = value.value
        ed.replace[id(value)] = lambda _u: cst.parse_expression(f"({v} + self.{attr}({v}))")
    else:
        tmp = pick_attr(None, f"{attr}_in", _local_names(loc, fn))  # type: ignore[arg-type]
        stmt = loc.statement(value)
        code = loc.code(value)
        ed.before.setdefault(id(stmt), []).append(cst.parse_statement(f"{tmp} = {code}\n"))
        ed.replace[id(value)] = lambda _u: cst.parse_expression(f"({tmp} + self.{attr}({tmp}))")
    _finish(ws, rel, loc, ed, ref)
    where = f"{cls.name.value}.{fn.name.value}()"  # type: ignore[union-attr]
    notes = [f"added self.{attr} in {cls.name.value}.__init__ and spliced it into {where}"]  # type: ignore[union-attr]
    rep = max([1, *(n.repeat_count for n in ir.nodes if n.class_ref and n.class_ref.endswith("." + cls.name.value))])
    if rep > 1:
        notes.append(f"{cls.name.value} is repeated x{rep}: every instance gets the new block")
    fan_out = sum(1 for e in ir.edges if e.source == src.id)
    if value is not None and fan_out > 1 and rel == (src.source_forward.file if src.source_forward else None) \
            and loc.code(value) == loc.code(locate_use(loc, src) or value):
        notes.append(f"{src.id} feeds {fan_out} consumers; the block is applied to its output for all of them")
    return notes


def _method_scope(loc: Located, node: cst.CSTNode | None):
    fn = loc.enclosing(node, cst.FunctionDef) if node is not None else None
    cls = loc.enclosing(fn, cst.ClassDef) if fn is not None else None
    return fn, cls


def _chain(ir: ArchIR | None, n: Node) -> list[Node]:
    """``n`` and its enclosing groups, innermost first."""
    if ir is None:
        return [n]
    by_id = {x.id: x for x in ir.nodes}
    out, cur = [n], n
    while cur.parent_group_id and cur.parent_group_id in by_id and len(out) < 32:
        cur = by_id[cur.parent_group_id]
        out.append(cur)
    return out


def _splice_site(src: Node, tgt: Node, ws: Workspace, ir: ArchIR | None = None):
    """Where to splice a block on the edge src -> tgt: (file, located, expr to wrap, fn, class).

    * src and tgt are used in the same method: wrap the exact operand inside tgt's expression;
    * src is produced inside a submodule and consumed after it (e.g. last ``block`` ->
      ``self.final_layer(x)``): lift src to the enclosing call (``x = block(x)``) and wrap the
      operand at tgt's (lifted) call, as long as that call is not itself repeated;
    * the edge crosses into a submodule (e.g. ``x = self.embed(x)`` -> ``Block.forward``): wrap
      the producing expression where src is computed, in the outer method;
    * src is a forward() argument: wrap its use at tgt.
    """
    parsed: dict[str, Located] = {}

    def located(rel: str) -> Located:
        if rel not in parsed:
            parsed[rel] = Located.parse(ws.get(rel))
        return parsed[rel]

    e_s = loc_s = None
    if src.source_forward is not None and src.kind != "input":
        loc_s = located(src.source_forward.file)
        e_s = locate_use(loc_s, src)
    e_t = loc_t = None
    if tgt.source_forward is not None:
        loc_t = located(tgt.source_forward.file)
        e_t = locate_use(loc_t, tgt)
    fn_s, cls_s = _method_scope(loc_s, e_s) if loc_s else (None, None)
    fn_t, cls_t = _method_scope(loc_t, e_t) if loc_t else (None, None)
    same = (e_s is not None and e_t is not None and src.source_forward.file == tgt.source_forward.file
            and fn_s is fn_t and fn_t is not None)
    if e_t is not None and fn_t is not None and cls_t is not None and (same or e_s is None):
        value = find_edge_value(loc_t, e_t, src, fn_t)  # type: ignore[arg-type]
        return tgt.source_forward.file, loc_t, value, fn_t, cls_t  # type: ignore[union-attr]
    if e_s is not None:
        lifted = _lifted_site(src, tgt, ir, located)
        if lifted is not None:
            return lifted
    if e_s is not None and fn_s is not None and cls_s is not None:
        return src.source_forward.file, loc_s, e_s, fn_s, cls_s  # type: ignore[union-attr]
    raise EditError(f"the edge {src.id} -> {tgt.id} runs through a helper function; "
                    "insert on an edge inside a module's forward()")


def _class_site(ir: ArchIR, group: Node | None) -> tuple[str, str] | None:
    """(file, class name) whose forward() wires the children of ``group`` (None = the model)."""
    if group is None:
        m = ir.model_meta
        return (m.file_path, m.class_name) if m else None
    for rm in ir.repo_modules:
        if rm.class_ref == group.class_ref:
            return rm.file, rm.name
    return None


def _child_call(loc: Located, fn: cst.FunctionDef, attr: str) -> cst.Call | None:
    """The call of ``self.<attr>`` in ``fn``: direct, indexed, or through ``for blk in self.<attr>:``."""
    loop_vars: set[str] = set()
    want = f"self.{attr}"

    def is_attr(x: cst.CSTNode) -> bool:  # self.blocks / self.transformer.h (through a ModuleDict)
        return isinstance(x, cst.Attribute) and loc.code(x) == want

    for d in _descendants(fn):
        if isinstance(d, cst.For):
            it = d.iter
            if isinstance(it, cst.Call) and loc.code(it.func) == "enumerate" and it.args:
                it = it.args[0].value
            if is_attr(it) and isinstance(d.target, cst.Name):
                loop_vars.add(d.target.value)
            elif is_attr(it) and isinstance(d.target, cst.Tuple) and d.target.elements:
                last = d.target.elements[-1].value
                if isinstance(last, cst.Name):
                    loop_vars.add(last.value)
    for d in _descendants(fn):
        if not isinstance(d, cst.Call):
            continue
        f = d.func
        if isinstance(f, cst.Subscript):
            f = f.value
        if is_attr(f) or (isinstance(f, cst.Name) and f.value in loop_vars):
            return d
    return None


def _in_loop(loc: Located, node: cst.CSTNode, fn: cst.FunctionDef) -> bool:
    for a in loc.ancestors(node):
        if a is fn:
            return False
        if isinstance(a, cst.For | cst.While):
            return True
    return False


def _lifted_site(src: Node, tgt: Node, ir: ArchIR | None, located: Callable[[str], Located]):
    """Splice at the lowest common ancestor's forward(): ``x = block(x)`` ... ``self.head(x)``.

    Used when src lives inside a submodule (e.g. the last of N repeated blocks) and the value is
    consumed after it returns; wrapping the producer instead would change every repeat.
    """
    if ir is None:
        return None
    cs, ct = _chain(ir, src), _chain(ir, tgt)
    t_ids = {x.id for x in ct}
    lca = next((x for x in cs[1:] if x.id in t_ids), None)
    if lca is None and (cs[-1].parent_group_id or ct[-1].parent_group_id):
        return None
    a = next((x for x in cs if x.parent_group_id == (lca.id if lca else None)), None)
    b = next((x for x in ct if x.parent_group_id == (lca.id if lca else None)), None)
    if a is None or b is None or a is src or a is b:
        return None
    by_id = {x.id: x for x in ir.nodes}
    owner = lca
    while owner is not None and owner.kind == "container":  # ModuleDict / ModuleList have no forward()
        owner = by_id.get(owner.parent_group_id) if owner.parent_group_id else None
    site = _class_site(ir, owner)
    if site is None:
        return None
    rel, cname = site
    loc = located(rel)
    cls = loc.class_named(cname)
    fn = method(cls, "forward") if cls is not None else None
    if cls is None or fn is None:
        return None
    rel_a = a.id[len(owner.id) + 1:] if owner else a.id  # e.g. "transformer.h" (dotted through containers)
    e_a = _child_call(loc, fn, rel_a)
    if b is tgt and tgt.source_forward is not None and tgt.source_forward.file == rel:
        e_b = locate_use(loc, tgt)
    else:
        rel_b = b.id[len(owner.id) + 1:] if owner else b.id
        e_b = _child_call(loc, fn, rel_b)
    if e_a is None or e_b is None or _method_scope(loc, e_b)[0] is not fn or _in_loop(loc, e_b, fn):
        return None  # the consumer runs per iteration: fall back to wrapping the producer
    stmt = loc.statement(e_a)
    if not (isinstance(stmt, cst.SimpleStatementLine) and isinstance(stmt.body[0], cst.Assign)):
        return None
    asg = stmt.body[0]
    if asg.value is not e_a or len(asg.targets) != 1 or not isinstance(asg.targets[0].target, cst.Name):
        return None
    hit = _name_in(e_b, asg.targets[0].target.value, loc)
    return (rel, loc, hit, fn, cls) if hit is not None else None


def config_twins(root: Path, key: str, value: Any, limit: int = 3) -> list[str]:
    """``file:line`` of YAML/JSON/TOML entries named ``key`` holding ``value`` (shadowing a default)."""
    from archlens.analyzers.tier1_ast.values import ConfigLoader
    from archlens.repo import iter_repo_files

    loader, out = ConfigLoader(root), []
    for f in iter_repo_files(root, {".yaml", ".yml", ".json", ".toml"})[:400]:
        node = loader.load(f.rel)
        if node is None:
            continue
        stack: list[tuple[Any, str]] = [(node.data, "")]
        while stack and len(out) < limit:
            data, kp = stack.pop()
            if not isinstance(data, dict):
                continue
            for k, v in data.items():
                path = f"{kp}.{k}" if kp else str(k)
                if str(k) == key and not isinstance(v, dict | list) and isinstance(v, bool) == isinstance(value, bool) and v == value:
                    line = node.lines.get(path)
                    out.append(f"{f.rel}:{line}" if line else f.rel)
                elif isinstance(v, dict):
                    stack.append((v, path))
    return out


def _local_names(loc: Located, fn: cst.FunctionDef) -> set[str]:
    return {d.value for d in _descendants(fn) if isinstance(d, cst.Name)}


def _ctor_for(ref: BlockRef, op: InsertBlockOnEdgeOp, ws: Workspace, rel: str, loc: Located, ed: _Edit) -> str:
    if ref.template is None:
        return ctor_src(ref.expr, op.params)
    alias, _ = nn_alias(loc)
    _, name = ensure_template_class(loc.text, ref.template, alias, _module_names(loc))  # type: ignore[arg-type]
    ref.expr = name
    return ctor_src(name, op.params)


def _finish(ws: Workspace, rel: str, loc: Located, ed: _Edit, ref: BlockRef) -> None:
    text = ed.run(loc)
    if ref.template is not None:
        alias, _ = nn_alias(Located.parse(text))
        text, _ = ensure_template_class(text, ref.template, alias, _module_names(Located.parse(text)))  # type: ignore[arg-type]
    ws.set(rel, text)


def _init_anchor(init: cst.FunctionDef) -> cst.CSTNode:
    body = init.body.body if isinstance(init.body, cst.IndentedBlock) else []
    if not body:
        raise EditError("__init__ has an empty body")
    last_self, sup = None, None
    for s in body:
        if isinstance(s, cst.SimpleStatementLine):
            for small in s.body:
                if isinstance(small, cst.Assign) and any(is_self_attr(t.target) for t in small.targets):
                    last_self = s
                elif isinstance(small, cst.AnnAssign) and is_self_attr(small.target):
                    last_self = s
                elif isinstance(small, cst.Expr) and "super(" in cst.Module([]).code_for_node(small.value):
                    sup = s
    return last_self or sup or body[-1]


def apply_delete(op: DeleteBlockOp, ir: ArchIR, ws: Workspace) -> list[str]:
    node = _node(ir, op.node_id)
    by_id = {n.id: n for n in ir.nodes}
    if node.kind not in ("module", "container"):
        raise EditError(f"{node.id} is a {node.kind}; only layers/blocks can be deleted")
    if node.editability == "params_only" and node.kind != "container":
        parent = by_id.get(node.parent_group_id or "")
        if parent is None or parent.editability == "params_only":
            raise EditError(f"{node.id} lives in code ArchLens cannot rewrite safely (params only)")
    parent = by_id.get(node.parent_group_id or "")
    if _is_sequential(parent):
        assert parent is not None
        rel = parent.source_init.file  # type: ignore[union-attr]
        loc = Located.parse(ws.get(rel))
        call = _sequential_call(loc, parent)
        kids = _seq_children(ir, parent)
        if len(kids) != len(call.args):
            raise EditError(f"{parent.id}: children do not match the literal arguments")
        idx = kids.index(node.id)

        ed = _Edit()
        ed.replace[id(call)] = lambda u: _drop_arg(u, idx)  # type: ignore[arg-type]
        ws.set(rel, ed.run(loc))
        return [f"removed {node.id} from {parent.id}"]
    leaf = node.id.rsplit(".", 1)[-1].split("#")[0]
    if leaf.isdigit():
        raise EditError(f"{node.id} is an element of a repeated container; change the repeat count instead")
    if node.source_init is None:
        raise EditError(f"{node.id} has no declaration to delete")
    rel = node.source_init.file
    loc = Located.parse(ws.get(rel))
    decl = None
    for n in loc.nodes_at(node.source_init.line, node.source_init.col):
        try:
            decl = loc.statement(n)
            break
        except EditError:
            continue
    if decl is None:
        raise EditError(f"could not find the declaration of {node.id}")
    cls = loc.enclosing(decl, cst.ClassDef)
    ok = (isinstance(decl, cst.SimpleStatementLine) and len(decl.body) == 1 and isinstance(decl.body[0], cst.Assign)
          and len(decl.body[0].targets) == 1 and is_self_attr(decl.body[0].targets[0].target, leaf))
    if not ok or cls is None:
        raise EditError(f"{node.id} is not declared as `self.{leaf} = ...`; delete it in code")
    ed = _Edit()
    ed.remove_stmt(loc, decl)
    uses = []
    for n in loc.pos:
        if is_self_attr(n, leaf) and loc.enclosing(n, cst.ClassDef) is cls and not _inside(loc, n, decl):
            uses.append(n)
    for u in uses:
        call = loc.parent.get(u)
        if not (isinstance(call, cst.Call) and call.func is u):
            used = " ".join(loc.code(loc.statement(u)).split())[:90]
            raise EditError(f"self.{leaf} is used outside a plain call (`{used}`); delete it in code")
        pos = [a for a in call.args if not a.keyword and not a.star]
        if len(call.args) != 1 or len(pos) != 1:
            raise EditError(f"self.{leaf} takes {len(call.args)} inputs; it cannot be bypassed automatically")
        if not op.rewire_bypass:
            raise EditError(f"self.{leaf} is still used in forward(); enable rewire_bypass")
        arg = pos[0].value
        stmt = loc.statement(call)
        if (isinstance(stmt, cst.SimpleStatementLine) and len(stmt.body) == 1 and isinstance(stmt.body[0], cst.Assign)
                and stmt.body[0].value is call and isinstance(arg, cst.Name)
                and len(stmt.body[0].targets) == 1 and isinstance(stmt.body[0].targets[0].target, cst.Name)
                and stmt.body[0].targets[0].target.value == arg.value):
            ed.remove_stmt(loc, stmt)  # `x = self.drop(x)` -> (nothing)
        else:
            ed.replace[id(call)] = _const(arg)
    ws.set(rel, ed.run(loc))
    return [f"removed self.{leaf} from {cls.name.value} and bypassed {len(uses)} call(s)"]


def _const(node: cst.CSTNode) -> Callable[[cst.CSTNode], cst.CSTNode]:
    return lambda _u: node


def _inside(loc: Located, n: cst.CSTNode, container: cst.CSTNode) -> bool:
    return container in set(loc.ancestors(n))


def apply_reorder(op: ReorderContainerOp, ir: ArchIR, ws: Workspace) -> list[str]:
    cont = _node(ir, op.container_node_id)
    if not _is_sequential(cont):
        raise EditError(f"{cont.id} is not an nn.Sequential container")
    kids = _seq_children(ir, cont)
    if sorted(op.child_order) != sorted(kids):
        raise EditError(f"child_order must be a permutation of {kids}")
    rel = cont.source_init.file  # type: ignore[union-attr]
    loc = Located.parse(ws.get(rel))
    call = _sequential_call(loc, cont)
    if len(call.args) != len(kids):
        raise EditError(f"{cont.id}: children do not match the literal arguments")
    perm = [kids.index(c) for c in op.child_order]

    ed = _Edit()
    ed.replace[id(call)] = lambda u: _permute_args(u, perm)  # type: ignore[arg-type]
    ws.set(rel, ed.run(loc))
    return [f"reordered {cont.id}: {', '.join(op.child_order)}"]


def apply_op(op: EditOperation, ir: ArchIR, ws: Workspace) -> list[str]:
    if isinstance(op, UpdateParamOp):
        return apply_update_param(op, ir, ws)
    if isinstance(op, InsertBlockOnEdgeOp):
        return apply_insert(op, ir, ws)
    if isinstance(op, DeleteBlockOp):
        return apply_delete(op, ir, ws)
    if isinstance(op, ReorderContainerOp):
        return apply_reorder(op, ir, ws)
    raise EditError(f"unsupported operation {op!r}")  # pragma: no cover

"""The "Open model…" dialog: browse the local filesystem, pick a .py file and an nn.Module class in it.

A model file lives inside a repo whose root must go on ``sys.path`` for imports to work. We guess
that root by climbing out of Python packages (directories with ``__init__.py``); the user can
override it in the dialog.
"""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from archlens.repo import _is_skipped_dir

MAX_ENTRIES = 400
ROOT_MARKERS = ("pyproject.toml", "setup.py", "setup.cfg", ".git", ".archlens.toml")


class OpenModelError(ValueError):
    pass


def guess_root(path: Path) -> Path:
    """Directory above the outermost package containing ``path`` (or the nearest marked root)."""
    path = path.resolve()
    d = path if path.is_dir() else path.parent
    top = d
    while (top / "__init__.py").is_file() and top.parent != top:
        top = top.parent
    # A repo marker a little above (e.g. `repo/src/pkg`) wins when it is close by.
    for cand in [top, *list(top.parents)[:2]]:
        if any((cand / m).exists() for m in ROOT_MARKERS):
            return cand
    return top


def browse(path: str | None, exts: tuple[str, ...] = (".py",)) -> dict[str, Any]:
    p = Path(path).expanduser() if path else Path.home()
    try:
        p = p.resolve()
    except OSError as e:
        raise OpenModelError(str(e)) from None
    if p.is_file():
        p = p.parent
    if not p.is_dir():
        raise OpenModelError(f"not a directory: {p}")
    dirs: list[dict[str, Any]] = []
    pys: list[dict[str, Any]] = []
    try:
        names = sorted(os.listdir(p), key=str.lower)
    except OSError as e:
        raise OpenModelError(f"cannot list {p}: {e.strerror or e}") from None
    for name in names:
        q = p / name
        try:
            if q.is_dir():
                if not _is_skipped_dir(name):
                    dirs.append({"name": name, "kind": "dir", "package": (q / "__init__.py").is_file()})
            elif name.lower().endswith(exts):
                pys.append({"name": name, "kind": "py" if name.endswith(".py") else "file", "size": q.stat().st_size})
        except OSError:
            continue
    entries = (dirs + pys)[:MAX_ENTRIES]
    return {"path": str(p), "parent": str(p.parent) if p.parent != p else None, "home": str(Path.home()),
            "entries": entries, "truncated": len(dirs) + len(pys) > MAX_ENTRIES}


@dataclass
class ClassChoice:
    name: str
    line: int
    is_module: bool
    bases: list[str]
    lines: int
    doc: str


_MODULE_BASES = ("Module", "PreTrainedModel", "LightningModule", "ModelMixin")


def _base_name(b: ast.expr) -> str:
    if isinstance(b, ast.Subscript):
        b = b.value
    try:
        return ast.unparse(b)
    except Exception:  # noqa: BLE001
        return "?"


def file_classes(root: Path, file: Path) -> list[ClassChoice]:
    """Classes in ``file``; ``is_module`` uses the repo index when possible (cross-file bases)."""
    try:
        tree = ast.parse(file.read_bytes())
    except (OSError, SyntaxError, ValueError) as e:
        raise OpenModelError(f"cannot parse {file.name}: {e}") from None
    known: set[str] = set()
    try:
        from archlens.analyzers.tier1_ast.indexer import RepoIndex

        rel = file.resolve().relative_to(root.resolve()).as_posix()
        mod = RepoIndex(root).by_rel.get(rel)
        if mod is not None:
            known = {c.name for c in mod.classes.values() if c.is_module}
    except (ValueError, OSError, RecursionError):
        pass
    out: list[ClassChoice] = []
    local: dict[str, ClassChoice] = {}
    for n in tree.body:
        if not isinstance(n, ast.ClassDef):
            continue
        bases = [_base_name(b) for b in n.bases]
        is_mod = n.name in known or any(b.rsplit(".", 1)[-1].endswith(_MODULE_BASES) for b in bases) or any(
            local.get(b) is not None and local[b].is_module for b in bases)
        end = getattr(n, "end_lineno", n.lineno) or n.lineno
        doc = (ast.get_docstring(n) or "").strip().split("\n", 1)[0][:140]
        c = ClassChoice(n.name, n.lineno, is_mod, bases, end - n.lineno + 1, doc)
        local[n.name] = c
        out.append(c)
    return out


def suggest_class(tree_classes: list[ClassChoice], file: Path) -> str | None:
    """The largest nn.Module class not built by another class in the same file (the top model)."""
    mods = [c for c in tree_classes if c.is_module]
    if not mods:
        return None
    try:
        tree = ast.parse(file.read_bytes())
    except (OSError, SyntaxError, ValueError):
        return mods[-1].name
    names = {c.name for c in mods}
    used: set[str] = set()
    for cls in (n for n in tree.body if isinstance(n, ast.ClassDef)):
        for x in ast.walk(cls):
            if isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id in names and x.func.id != cls.name:
                used.add(x.func.id)
    top = [c for c in mods if c.name not in used] or mods
    return max(top, key=lambda c: c.lines).name


def inspect_file(path: str, root: str | None = None) -> dict[str, Any]:
    f = Path(path).expanduser()
    if not f.is_file() or f.suffix != ".py":
        raise OpenModelError(f"not a Python file: {path}")
    f = f.resolve()
    r = Path(root).expanduser().resolve() if root else guess_root(f)
    try:
        rel = f.relative_to(r).as_posix()
    except ValueError:
        raise OpenModelError(f"{f} is not inside the repo root {r}") from None
    classes = file_classes(r, f)
    return {
        "file": str(f), "root": str(r), "rel": rel,
        "classes": [c.__dict__ for c in classes],
        "suggested": suggest_class(classes, f),
    }


def resolve_open(path: str, root: str | None, class_name: str | None) -> tuple[Path, str | None]:
    """(repo root, entry spec) for a file or a directory the user picked."""
    p = Path(path).expanduser()
    if p.is_dir():
        return (Path(root).expanduser().resolve() if root else p.resolve()), None
    info = inspect_file(path, root)
    names = {c["name"]: c for c in info["classes"]}
    cls = class_name or info["suggested"]
    if not cls:
        raise OpenModelError(f"no nn.Module class found in {Path(info['file']).name}")
    if cls not in names:
        raise OpenModelError(f"class {cls!r} is not defined in {info['rel']}")
    return Path(info["root"]), f"{info['rel']}:{cls}"

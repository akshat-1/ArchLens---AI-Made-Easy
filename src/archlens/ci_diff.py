"""``archlens ci-diff``: architecture / lint / memory diff between two git refs, for PR comments.

Both refs are materialised with ``git archive`` into temp dirs (the checkout and its worktrees are
never touched), analyzed (Tier 1 by default: no code runs, so it is safe on untrusted PRs), and
compared with :mod:`archlens.ir.diff`. Output is GitHub-flavoured Markdown (plus JSON), and an
optional SVG thumbnail of the head architecture with added / changed blocks highlighted.
"""

from __future__ import annotations

import io
import subprocess
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from archlens.ir.diff import IRDiff, diff_ir
from archlens.ir.schema import ArchIR
from archlens.version import __version__

WORKTREE = "WORKTREE"
MARKER = "<!-- archlens-ci-diff -->"  # lets a bot find and update its previous comment
MAX_ROWS = 40


class CiDiffError(RuntimeError):
    pass


@dataclass
class CiDiffResult:
    base: str
    head: str
    base_sha: str
    head_sha: str
    diff: IRDiff
    base_ir: ArchIR
    head_ir: ArchIR
    tier: int


def parse_range(spec: str) -> tuple[str, str]:
    """``a..b`` -> (a, b); ``a...b`` -> (merge-base(a, b), b) is resolved later; ``a`` -> (a, worktree)."""
    if "..." in spec:
        a, b = spec.split("...", 1)
        return f"{a}...{b}", b or "HEAD"
    if ".." in spec:
        a, b = spec.split("..", 1)
        return a or "HEAD", b or "HEAD"
    return spec, WORKTREE


def _git(repo: Path, *args: str, binary: bool = False) -> Any:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=False, timeout=120)
    if r.returncode != 0:
        raise CiDiffError(f"git {' '.join(args)} failed: {r.stderr.decode(errors='replace').strip()[:400]}")
    return r.stdout if binary else r.stdout.decode().strip()


def resolve(repo: Path, ref: str) -> str:
    if "..." in ref:
        a, b = ref.split("...", 1)
        return _git(repo, "merge-base", a or "HEAD", b or "HEAD")
    return _git(repo, "rev-parse", "--verify", f"{ref}^{{commit}}")


def materialize(repo: Path, sha: str, dest: Path) -> Path:
    data = _git(repo, "archive", "--format=tar", sha, binary=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        for m in t.getmembers():  # path traversal guard
            if m.name.startswith(("/", "..")) or "/../" in m.name or m.issym() or m.islnk():
                continue
            t.extract(m, dest, filter="data") if hasattr(tarfile, "data_filter") else t.extract(m, dest)
    return dest


def _analyze(root: Path, tier: str, entry: str | None) -> tuple[ArchIR, int]:
    from archlens.analyzers.orchestrator import inspect_repo
    from archlens.config import load_settings

    res = inspect_repo(root, load_settings(root), tier, entry, cache=False)
    return res.ir, res.effective_tier


def run_ci_diff(repo: Path, spec: str, tier: str = "1", entry: str | None = None, subdir: str = "") -> CiDiffResult:
    repo = Path(repo).resolve()
    top = Path(_git(repo, "rev-parse", "--show-toplevel"))
    sub = subdir or (repo.relative_to(top).as_posix() if repo != top else "")
    base_ref, head_ref = parse_range(spec)
    base_sha = resolve(top, base_ref)
    with tempfile.TemporaryDirectory(prefix="archlens-ci-") as td:
        a = materialize(top, base_sha, Path(td) / "base")
        if head_ref == WORKTREE:
            b, head_sha = top, "worktree"
        else:
            head_sha = resolve(top, head_ref)
            b = materialize(top, head_sha, Path(td) / "head")
        ir_a, _ = _analyze(a / sub if sub else a, tier, entry)
        ir_b, eff = _analyze(b / sub if sub else b, tier, entry)
    return CiDiffResult(base_ref.split("...")[0], head_ref, base_sha, head_sha, diff_ir(ir_a, ir_b), ir_a, ir_b, eff)


# ----------------------------------------------------------------------------- formatting
def _num(v: Any) -> str:
    if v is None:
        return "—"
    v = float(v)
    for unit, div in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(v) >= div:
            return f"{v / div:.2f}{unit}"
    return f"{v:.0f}"


def _bytes(v: Any) -> str:
    if v is None:
        return "—"
    v = float(v)
    for unit, div in (("GB", 2**30), ("MB", 2**20), ("KB", 2**10)):
        if abs(v) >= div:
            return f"{v / div:.2f} {unit}"
    return f"{v:.0f} B"


def _delta(a: Any, b: Any, fmt) -> str:
    if a is None or b is None:
        return "—"
    d = b - a
    if d == 0:
        return "no change"
    sign = "+" if d > 0 else "−"
    pct = f" ({sign}{abs(d) / a * 100:.1f}%)" if a else ""
    return f"**{sign}{fmt(abs(d))}**{pct}"


def _short(v: Any) -> str:
    s = repr(v) if not isinstance(v, str) else v
    s = s.replace("|", "\\|").replace("\n", " ")
    return f"`{s[:60]}`"


def _sha(s: str) -> str:
    return s[:7] if s != "worktree" else "working tree"


def to_markdown(r: CiDiffResult, svg_url: str | None = None) -> str:
    d = r.diff
    t = d.totals
    lines = [MARKER, f"### ArchLens: architecture diff `{_sha(r.base_sha)}` → `{_sha(r.head_sha)}`", ""]
    model = r.head_ir.model_meta.class_name if r.head_ir.model_meta else "model"
    broken = [x for x in r.head_ir.diagnostics if x.code in ("SYNTAX_ERROR", "NO_MODEL_FOUND", "ENTRY_NOT_FOUND")]
    if r.head_ir.model_meta is None or any(x.code == "SYNTAX_ERROR" for x in broken):
        why = "; ".join(f"`{x.code}`" + (f" in `{x.file}`" if x.file else "") + f": {x.message[:160]}" for x in broken)
        lines += [f"> [!WARNING]\n> The head commit could not be analyzed ({why or 'no nn.Module found'}). "
                  "Totals and lint changes below are not meaningful until this is fixed.", ""]
    if d.empty:
        lines += [f"No architecture, hyperparameter or lint changes in **{model}**.", ""]
    else:
        bits = []
        for n, word in ((len(d.added), "added"), (len(d.removed), "removed"), (len(d.retyped), "replaced")):
            if n:
                bits.append(f"{n} module{'s' if n != 1 else ''} {word}")
        if d.repeats:
            bits.append(f"{len(d.repeats)} repeat count{'s' if len(d.repeats) != 1 else ''} changed")
        if d.params:
            bits.append(f"{len(d.params)} hyperparameter{'s' if len(d.params) != 1 else ''} changed")
        if d.lints_new:
            bits.append(f"**{len(d.lints_new)} new lint finding{'s' if len(d.lints_new) != 1 else ''}**")
        if d.lints_resolved:
            bits.append(f"{len(d.lints_resolved)} resolved")
        lines += [f"**{model}**: " + (", ".join(bits) if bits else "totals changed") + ".", ""]
    lines += ["| | base | head | change |", "|---|---:|---:|---:|"]
    rows = [("Parameters", "params", _num), ("Training memory (est.)", "vram", _bytes), ("FLOPs / forward", "flops", _num),
            ("Modules", "modules", _num), ("Lint errors + warnings", "lints", _num)]
    for label, key, fmt in rows:
        a, b = t.get(key, (None, None))
        if a is None and b is None:
            continue
        lines.append(f"| {label} | {fmt(a)} | {fmt(b)} | {_delta(a, b, fmt)} |")
    lines.append("")
    if svg_url:
        lines += [f"![head architecture, changes highlighted]({svg_url})", ""]

    def section(title: str, header: str, body: list[str]) -> None:
        if not body:
            return
        more = len(body) - MAX_ROWS
        lines.extend([f"<details><summary>{title}</summary>", "", header,
                      "|" + "---|" * header.count("|", 1), *body[:MAX_ROWS]])
        if more > 0:
            lines.append(f"\n…and {more} more.")
        lines.extend(["", "</details>", ""])

    section(f"Added modules ({len(d.added)})", "| module | type | ×N |",
            [f"| `{n.id}` | {n.label} | {n.repeat_count} |" for n in d.added])
    section(f"Removed modules ({len(d.removed)})", "| module | type | ×N |",
            [f"| `{n.id}` | {n.label} | {n.repeat_count} |" for n in d.removed])
    section(f"Replaced modules ({len(d.retyped)})", "| module | before | after |",
            [f"| `{i}` | {a} | {b} |" for i, a, b in d.retyped])
    section(f"Repeat counts ({len(d.repeats)})", "| module | before | after |",
            [f"| `{i}` | ×{a} | ×{b} |" for i, a, b in d.repeats])
    section(f"Hyperparameters ({len(d.params)})", "| module | parameter | before | after | source |",
            [f"| `{c.node_id}`{f' (+{c.uses - 1} more)' if c.uses > 1 else ''} | `{c.param}` | {_short(c.before)} | "
             f"{_short(c.after)} | {f'`{c.ref}`' if c.ref else ''} |" for c in d.params])
    section(f"New lint findings ({len(d.lints_new)})", "| severity | code | where | message |",
            [f"| {x.severity} | `{x.code}` | {f'`{x.file}:{x.line}`' if x.file else (f'`{x.node_id}`' if x.node_id else '')} | "
             f"{x.message.replace('|', chr(92) + '|')[:220]} |" for x in d.lints_new])
    section(f"Resolved lint findings ({len(d.lints_resolved)})", "| code | message |",
            [f"| `{x.code}` | {x.message.replace('|', chr(92) + '|')[:220]} |" for x in d.lints_resolved])
    how = "static analysis, no code executed" if r.tier <= 1 else "meta-device tracing (no real compute)"
    lines.append(f"<sub>Generated by ArchLens {__version__} · Tier {r.tier} ({how}).</sub>")
    return "\n".join(lines) + "\n"


def to_json(r: CiDiffResult) -> dict[str, Any]:
    d = r.diff
    return {
        "base": r.base_sha, "head": r.head_sha, "tier": r.tier, "empty": d.empty,
        "totals": {k: {"base": a, "head": b} for k, (a, b) in d.totals.items()},
        "added": [n.id for n in d.added], "removed": [n.id for n in d.removed],
        "retyped": [{"id": i, "before": a, "after": b} for i, a, b in d.retyped],
        "repeats": [{"id": i, "before": a, "after": b} for i, a, b in d.repeats],
        "params": [{"id": c.node_id, "param": c.param, "before": c.before, "after": c.after, "ref": c.ref,
                    "uses": c.uses} for c in d.params],
        "lints_new": [x.model_dump(mode="json") for x in d.lints_new],
        "lints_resolved": [x.model_dump(mode="json") for x in d.lints_resolved],
    }


def thumbnail_svg(r: CiDiffResult) -> str:
    """Head architecture (module view) with added blocks outlined green and changed ones amber."""
    from archlens.exporter.api import export
    from archlens.exporter.scene import ExportSettings

    svg = export(r.head_ir, ExportSettings(level="module", theme="grayscale", show_clutter=False), "svg").data.decode()
    added = {n.id for n in r.diff.added}
    changed = r.diff.changed_node_ids() - added

    def sel(ids: set[str]) -> str:
        return ",".join(f'g[data-node-id="{i}"] rect' for i in sorted(ids)) or "g.__none__ rect"

    style = (f"<style>{sel(added)}{{stroke:#1a7f37 !important;stroke-width:2.5 !important}}"
             f"{sel(changed)}{{stroke:#bf8700 !important;stroke-width:2.5 !important}}</style>")
    i = svg.find(">", svg.find("<svg")) + 1
    return svg[:i] + style + svg[i:]

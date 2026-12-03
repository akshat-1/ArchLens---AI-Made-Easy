"""5-stage pre-save verification gate. Everything runs on a shadow overlay; the repo is only
written by :func:`apply_patch` after all stages pass.

1. **rules:** stale ``base_repo_hash``, unknown ids, invalid identifiers, domain rules
   (``embed_dim % num_heads``, ...) and cycles. Domain rules are evaluated on the patched graph.
2. **static_patch:** LibCST/ruamel patches, ``ast`` re-parse, Tier 1 re-analysis of the shadow,
   proof that the requested mutation appears, and lint deltas.
3. **shape_check:** Tier 2 meta/FakeTensor forward in the shadow. Without a torch environment
   it falls back to static width propagation, with an amber warning.
4. **empirical_benchmark:** optional real training step (Tier 4) on the current vs the edited code.
5. **diff_preview:** unified diffs plus a ``git status`` dirty-file warning.
"""

from __future__ import annotations

import ast
import difflib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from archlens.analyzers.tier1_ast.analyze import Tier1Result, analyze_tier1
from archlens.config import Settings
from archlens.editor import EditError
from archlens.editor.cst_patcher import Workspace, apply_op
from archlens.editor.history import Entry, commit
from archlens.editor.shadow import overlay
from archlens.editor.shape_rules import ShapeIssue, domain_issues, has_cycle, propagate
from archlens.ir.patch_schema import (
    DeleteBlockOp,
    EditPatch,
    FileDiff,
    InsertBlockOnEdgeOp,
    ReorderContainerOp,
    StageResult,
    UpdateParamOp,
    VerificationDeltas,
    VerificationReport,
)
from archlens.ir.schema import ArchIR
from archlens.repo import git_dirty_files, repo_hash, sha256_bytes

LINT_CATS = ("ml_lint", "drift", "structure")
BYTES_PER_PARAM_TRAIN = 16  # fp32 weights + grads + AdamW m, v


class StaleBaseError(EditError):
    pass


@dataclass
class VerifyResult:
    report: VerificationReport
    ir: ArchIR | None
    changes: dict[str, bytes] = field(default_factory=dict)
    before: dict[str, str | None] = field(default_factory=dict)
    shape_issues: list[ShapeIssue] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    shape_tier: int = 1
    timings_ms: dict[str, float] = field(default_factory=dict)


def _lints(ir: ArchIR) -> set[str]:
    return {f"{d.code}@{d.node_id or d.file or ''}" for d in ir.diagnostics if d.category in LINT_CATS
            and not d.code.startswith(("TIER2_", "STATIC_PARAMS", "INPUT_SIZE"))}


def _stage(n: int, name: str, status: str, msgs: list[str]) -> StageResult:
    return StageResult(stage=n, name=name, status=status, messages=msgs)  # type: ignore[arg-type]


def _diff(rel: str, old: bytes | None, new: bytes) -> FileDiff:
    a = (old or b"").decode("utf-8", errors="replace").splitlines(keepends=True)
    b = new.decode("utf-8", errors="replace").splitlines(keepends=True)
    text = "".join(difflib.unified_diff(a, b, fromfile=f"a/{rel}", tofile=f"b/{rel}", n=3))
    return FileDiff(file=rel, unified_diff=text, before_sha256=sha256_bytes(old) if old is not None else "",
                    after_sha256=sha256_bytes(new))


def _mutation_check(op, before: ArchIR, after: ArchIR) -> str | None:
    """None if the re-analyzed graph shows the requested change, else a message."""
    b = {n.id: n for n in before.nodes}
    a = {n.id: n for n in after.nodes}
    if isinstance(op, UpdateParamOp):
        n = a.get(op.node_id)
        if n is None:
            return f"{op.node_id} disappeared after the edit"
        pv = n.params_spec.get(op.param)
        if pv is None or pv.value is None:
            return None  # value no longer statically resolvable: Tier 2 decides
        same = pv.value == op.value or (isinstance(pv.value, list) and isinstance(op.value, int | float)
                                        and pv.value and pv.value[-1] == op.value)
        return None if same else f"re-analysis reads {op.node_id}.{op.param} = {pv.value!r}, expected {op.value!r}"
    if isinstance(op, InsertBlockOnEdgeOp):
        cls = op.block_type.rsplit(".", 1)[-1]
        new = [n for i, n in a.items() if i not in b]
        if not new:
            return f"re-analysis shows no new node for {cls}"
        return None
    if isinstance(op, DeleteBlockOp):
        node = b.get(op.node_id)
        if node is None:
            return None
        cnt = lambda ir: sum(1 for x in ir.nodes if x.class_ref == node.class_ref)  # noqa: E731
        return None if cnt(after) < cnt(before) else f"{op.node_id} is still present after the edit"
    if isinstance(op, ReorderContainerOp):
        labels_b = [b[c].class_ref for c in op.child_order if c in b]
        kids = sorted((n for n in after.nodes if n.parent_group_id == op.container_node_id
                       and n.id.rsplit(".", 1)[-1].isdigit()), key=lambda n: int(n.id.rsplit(".", 1)[-1]))
        return None if [k.class_ref for k in kids] == labels_b else "re-analysis shows a different order"
    return None


def _training_vram(ir: ArchIR) -> int | None:
    meta = ir.model_meta
    if meta is None or meta.total_params is None:
        return None
    acts = sum((n.tier2_metrics.activation_bytes_fp16 or 0) * n.repeat_count for n in ir.nodes
               if n.tier2_metrics and n.kind == "module" and not any(m.parent_group_id == n.id for m in ir.nodes))
    return meta.total_params * BYTES_PER_PARAM_TRAIN + acts


BENCH_PARAMS = {"iters": 3, "warmup": 1, "steps": 1, "time_budget_s": 30}


def _benchmark(repo: Path, shadow: Path, settings: Settings, python: str | None, base_t1: Any, base_ir: ArchIR,
               base_t2: Any, new_t1: Any, new_ir: ArchIR, new_t2: Any) -> tuple[str, list[str]]:
    """Real training step on the current code vs the shadow copy: step time, peak memory, gradients."""
    from archlens.analyzers.tier4_host import Tier4Unavailable, build_request
    from archlens.jobs.worker_launcher import run_worker

    if python is None:
        return "skipped", ["needs a Python environment with torch"]
    if base_t1 is None or base_t2 is None or new_t2 is None:
        return "skipped", ["needs Tier 2 results (forward() inputs) for both versions"]
    try:
        reqs = [build_request(base_t1, base_ir, settings, repo, base_t2, ["profile", "stress"], BENCH_PARAMS),
                build_request(new_t1, new_ir, settings, shadow, new_t2, ["profile", "stress"], BENCH_PARAMS)]
    except Tier4Unavailable as e:
        return "skipped", [str(e)]
    runs = []
    for req, cwd in zip(reqs, (repo, shadow), strict=True):
        r = run_worker(python, "tier4", req, cwd, timeout=600).response
        if r.status == "error" or not r.payload:
            who = "current code" if cwd == repo else "edited code"
            return ("failed" if cwd == shadow else "warning"), [
                f"benchmark on the {who} failed: {r.error.type if r.error else 'error'}: "
                f"{(r.error.message if r.error else '')[:300]}"]
        runs.append(r.payload.get("tasks") or {})
    (bp, bs), (np_, ns) = [(t.get("profile") or {}, t.get("stress") or {}) for t in runs]
    if np_.get("error") or ns.get("error"):
        e = np_.get("error") or ns.get("error")
        return "failed", [f"the edited model fails a real training step: {e.get('type')}: {str(e.get('message'))[:300]}"]
    msgs, status = [], "passed"

    def cmp(label: str, a: float | None, b: float | None, fmt) -> None:
        nonlocal status
        if a is None or b is None:
            return
        pct = 100.0 * (b - a) / a if a else 0.0
        msgs.append(f"{label}: {fmt(a)} -> {fmt(b)} ({pct:+.0f}%)")
        if pct > 25:
            status = "warning"

    cmp("step time", bp.get("step_ms"), np_.get("step_ms"), lambda v: f"{v:.2f} ms")
    cmp("peak memory", bp.get("peak_bytes"), np_.get("peak_bytes"), lambda v: f"{v / 2**20:.2f} MB")
    bad = [g for g in ns.get("nonfinite_grads") or [] if g not in (bs.get("nonfinite_grads") or [])]
    if bad:
        status = "failed"
        msgs.append(f"gradients become NaN/Inf after the edit: {', '.join(bad[:5])}")
    else:
        msgs.append("gradients stay finite in every layer")
    return status, msgs


def verify(
    repo: Path,
    patch: EditPatch,
    settings: Settings,
    base_ir: ArchIR | None = None,
    python: str | None = None,
    run_tier2: bool = True,
    shadow_parent: Path | None = None,
    entry: str | None = None,
    base_tier1: Any = None,
    base_tier2: Any = None,
) -> VerifyResult:
    repo = Path(repo).resolve()
    t_start = time.perf_counter()
    timings: dict[str, float] = {}
    entry = entry or settings.model.entry
    stages: list[StageResult] = []

    def done(ok: bool, ir: ArchIR | None = None, shape_issues: list[ShapeIssue] | None = None,
             **report_kw) -> VerifyResult:
        names = ["rules", "static_patch", "shape_check", "empirical_benchmark", "diff_preview"]
        have = {s.stage for s in stages}
        for i, nm in enumerate(names, 1):
            if i not in have:
                stages.append(_stage(i, nm, "skipped", ["not run (an earlier stage failed)"] if not ok else []))
        stages.sort(key=lambda s: s.stage)
        timings["total"] = round((time.perf_counter() - t_start) * 1000, 1)
        rep = VerificationReport(ok=ok, base_repo_hash=patch.base_repo_hash, stages=stages, **report_kw)
        return VerifyResult(rep, ir, shape_issues=shape_issues or [], timings_ms=timings)

    # ---- stage 1a: stale base
    current = repo_hash(repo)
    if patch.base_repo_hash != current:
        stages.append(_stage(1, "rules", "failed", [
            "The repository changed on disk since Edit Mode was opened (base_repo_hash mismatch). "
            "Reload to pick up the external changes, then redo the edit."]))
        return done(False)
    if base_ir is None or base_ir.repo_hash != current:
        base_ir = analyze_tier1(repo, entry, settings.model.input_shapes, settings.model.init_kwargs).ir

    # ---- apply ops (stage 2 work), re-analysing between ops so ids stay meaningful
    ws = Workspace(repo)
    cur_ir = base_ir
    notes: list[str] = []
    t1_new: Tier1Result | None = None
    with _shadow(repo, shadow_parent) as mk:
        for i, op in enumerate(patch.operations, 1):
            try:
                notes += apply_op(op, cur_ir, ws)
            except EditError as e:
                stages.append(_stage(1, "rules", "failed", [f"operation {i} ({op.op}): {e}"]))
                return done(False)
            changes = ws.changed()
            for rel, data in changes.items():
                if rel.endswith(".py"):
                    try:
                        ast.parse(data)
                    except SyntaxError as e:
                        stages.append(_stage(1, "rules", "passed", ["operations are well-formed"]))
                        stages.append(_stage(2, "static_patch", "failed", [f"{rel} no longer parses: {e}"]))
                        return done(False)
            t0 = time.perf_counter()
            shadow = mk(changes)
            t1_new = analyze_tier1(shadow, entry, settings.model.input_shapes, settings.model.init_kwargs)
            timings[f"tier1_op{i}"] = round((time.perf_counter() - t0) * 1000, 1)
            bad = _mutation_check(op, cur_ir, t1_new.ir)
            if bad:
                stages.append(_stage(1, "rules", "passed", ["operations are well-formed"]))
                stages.append(_stage(2, "static_patch", "failed", [f"operation {i}: {bad}"]))
                return done(False)
            cur_ir = t1_new.ir
        assert t1_new is not None
        new_ir = t1_new.ir
        changes = ws.changed()
        before = {rel: (sha256_bytes(ws.original[rel]) if ws.original.get(rel) is not None else None) for rel in changes}

        # ---- stage 1: rules on the patched graph
        base_dom = {i.message for i in domain_issues(base_ir)}
        dom = [i for i in domain_issues(new_ir) if i.message not in base_dom]
        rule_msgs = [i.message for i in dom]
        if has_cycle(new_ir) and not has_cycle(base_ir):
            rule_msgs.append("the edit creates a cycle in the data-flow graph")
        stages.append(_stage(1, "rules", "failed" if rule_msgs else "passed",
                             rule_msgs or [f"{len(patch.operations)} operation(s) valid; domain rules hold"]))

        # ---- stage 2: static patch + lint deltas
        lints_before, lints_after = _lints(base_ir), _lints(new_ir)
        added = sorted(lints_after - lints_before)
        resolved = sorted(lints_before - lints_after)
        msgs2 = [*notes, f"{len(changes)} file(s) patched, all re-parse; Tier 1 re-analysis OK"]
        if added:
            msgs2.append("new lint findings: " + ", ".join(added))
        stages.append(_stage(2, "static_patch", "warning" if added else "passed", msgs2))
        if rule_msgs:
            return done(False, new_ir, diffs=[_diff(r, ws.original.get(r), d) for r, d in changes.items()])

        # ---- stage 3: shape check
        _, base_static = propagate(base_ir)
        _, new_static = propagate(new_ir)
        known = {(i.node_id, i.message) for i in base_static}
        static_new = [i for i in new_static if (i.node_id, i.message) not in known]
        shape_tier = 1
        final_ir = new_ir
        msgs3: list[str] = []
        status3 = "passed"
        shadow_t2 = None
        if python and run_tier2:
            from archlens.analyzers.tier2_host import run_tier2 as _run_t2
            from archlens.ir.merge import merge_tier2

            t0 = time.perf_counter()
            out = _run_t2(t1_new, settings, shadow, python, None, settings.model.tier2_timeout_s)
            timings["tier2"] = round((time.perf_counter() - t0) * 1000, 1)
            shadow_t2 = out.payload
            base_forward_ok = 2 in base_ir.active_tiers and not any(
                d.code in ("TIER2_FORWARD_FAILED", "TIER2_PARTIAL_FORWARD") for d in base_ir.diagnostics)
            base_partial = any(d.code == "TIER2_PARTIAL_FORWARD" for d in base_ir.diagnostics)
            if out.payload is not None and out.payload.partial_forward and base_partial:
                # MoE-style routing stops the zero-memory trace at the same place as before the edit
                fe = out.payload.forward_error
                final_ir = merge_tier2(new_ir, out.payload)
                status3 = "warning"
                msgs3.append(f"Tier 2 traced forward() up to {fe.module if fe else '?'} (data-dependent routing "
                             "stops it there, as before the edit); later blocks are checked statically")
            elif out.payload is not None and out.payload.forward_ok:
                shape_tier = 2
                final_ir = merge_tier2(new_ir, out.payload)
                outs = ", ".join(str(s) for s in out.payload.outputs[:2])
                msgs3.append("Tier 2 traced forward() on the meta device" + (f": output {outs}" if outs else
                                                                             ": all shapes line up"))
            elif out.payload is not None and base_forward_ok:
                fe = out.payload.forward_error
                status3 = "failed"
                where = f" in {fe.module}" if fe and fe.module else ""
                msgs3.append(f"forward() fails after the edit{where}: {fe.type if fe else 'Error'}: "
                             f"{(fe.message if fe else '')[:400]}")
                final_ir = merge_tier2(new_ir, out.payload)
            elif out.payload is not None:
                final_ir = merge_tier2(new_ir, out.payload)
                msgs3.append("Tier 2 built the model but forward() was not traceable before the edit either; "
                             "falling back to static width checks")
            else:
                msgs3.append(f"Tier 2 unavailable ({(out.banner or '').split('.')[0]}); static width checks only")
        else:
            msgs3.append("Tier 1-only mode: static width propagation (configure a torch environment for an "
                         "exact meta-device forward check)")
        exact = shape_tier == 2 or status3 == "failed"  # Tier 2 ran forward(): its verdict is authoritative
        if exact:
            static_new = []
        if static_new and status3 != "failed":
            status3 = "failed"
        if static_new:
            msgs3 += [i.message for i in static_new]
        if status3 == "passed" and shape_tier == 1:
            status3 = "warning"
        stages.append(_stage(3, "shape_check", status3, msgs3))
        if status3 == "failed":
            return done(False, final_ir, static_new,
                        diffs=[_diff(r, ws.original.get(r), d) for r, d in changes.items()])

        # ---- stage 4: empirical benchmark (Tier 4)
        if not patch.run_empirical_benchmark:
            stages.append(_stage(4, "empirical_benchmark", "skipped", ["not requested"]))
        else:
            t0 = time.perf_counter()
            status4, msgs4 = _benchmark(repo, shadow, settings, python, base_tier1, base_ir, base_tier2,
                                        t1_new, final_ir, shadow_t2)
            timings["benchmark"] = round((time.perf_counter() - t0) * 1000, 1)
            stages.append(_stage(4, "empirical_benchmark", status4, msgs4))
            if status4 == "failed":
                return done(False, final_ir, static_new,
                            diffs=[_diff(r, ws.original.get(r), d) for r, d in changes.items()])

        # ---- stage 5: diff preview
        diffs = [_diff(r, ws.original.get(r), d) for r, d in changes.items()]
        dirty = sorted(set(git_dirty_files(repo)) & set(changes))
        msgs5 = [f"{len(diffs)} file(s) will change"]
        if dirty:
            msgs5.append("uncommitted changes in: " + ", ".join(dirty) + " (commit first to keep a clean undo point)")
        stages.append(_stage(5, "diff_preview", "warning" if dirty else "passed", msgs5))
        new_hash = repo_hash(shadow)

    deltas = VerificationDeltas(
        params_before=base_ir.model_meta.total_params if base_ir.model_meta else None,
        params_after=final_ir.model_meta.total_params if final_ir.model_meta else None,
        vram_bytes_before=_training_vram(base_ir),
        vram_bytes_after=_training_vram(final_ir),
        lints_added=added, lints_resolved=resolved,
    )
    final_ir = final_ir.model_copy(update={"repo_hash": new_hash})
    res = done(True, final_ir, static_new, diffs=diffs, deltas=deltas, new_repo_hash=new_hash, dirty_files=dirty)
    res.changes, res.before, res.notes, res.shape_tier = changes, before, notes, shape_tier
    return res


class _shadow:
    """Lazily (re)builds the overlay for the current set of changes."""

    def __init__(self, repo: Path, parent: Path | None):
        self.repo, self.parent = repo, parent
        self._cm = None

    def __enter__(self):
        return self._make

    def _make(self, changes: dict[str, bytes]) -> Path:
        self._close()
        self._cm = overlay(self.repo, changes, self.parent)
        return self._cm.__enter__()

    def _close(self) -> None:
        if self._cm is not None:
            self._cm.__exit__(None, None, None)
            self._cm = None

    def __exit__(self, *exc) -> None:
        self._close()


def apply_patch(repo: Path, res: VerifyResult, patch: EditPatch) -> Entry:
    """Write a verified patch atomically (with snapshot). Re-checks the base hash first."""
    if not res.report.ok:
        raise EditError("verification failed; nothing was written")
    if repo_hash(repo) != patch.base_repo_hash:
        raise StaleBaseError("the repository changed on disk after verification; nothing was written")
    summary = "; ".join(res.notes) or f"{len(patch.operations)} operation(s)"
    return commit(repo, res.changes, summary, expected_before=res.before)

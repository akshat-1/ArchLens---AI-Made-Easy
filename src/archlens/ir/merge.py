"""Merge higher-tier worker results into the Tier 1 IR by node id.

Tier 1 collapses repeated children to instance ``0`` (``blocks.0`` with ``repeat_count``);
Tier 2 sees every instance (``blocks.0`` ... ``blocks.N-1``). Paths are mapped back onto
Tier 1 ids. The exact instance count replaces the static guess, and per-instance metrics come
from instance 0. A node missing on either side becomes a diagnostic, never a crash.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable

from archlens.analyzers.tier1_ast.catalog import TORCH_LAYERS
from archlens.ir.schema import ArchIR, Diagnostic, Edge, Node, Tier2Metrics
from archlens.ir.worker_schema import CallRecord, ModuleRecord, Tier2Payload

STRUCTURAL = ("module", "container")
BUILTIN_REFS = ("torch.", "keras.", "tensorflow.", "tf_keras.", "flax.")  # framework layers: internals stay hidden


Runs = dict[str, list[tuple[int, int]]]


def repeat_runs(ir: ArchIR) -> Runs:
    """container id -> [(first index, count)] for collapsed sibling runs (``layers.1`` x26)."""
    by_id = {n.id: n for n in ir.nodes}
    runs: Runs = {}
    for n in ir.nodes:
        prefix, _, last = n.id.rpartition(".")
        if not last.isdigit() or n.parent_group_id != prefix or n.repeat_count <= 1:
            continue
        parent = by_id.get(prefix)
        count = n.repeat_count // max(1, parent.repeat_count if parent else 1)
        if count > 1:
            runs.setdefault(prefix, []).append((int(last), count))
    return runs


def map_path(path: str, ids: set[str], runs: Runs | None = None) -> tuple[str | None, int, bool]:
    """Tier 2 module path -> (Tier 1 id or None, own instance index, is any ancestor non-first).

    ``own instance`` is the offset inside the collapsed run at the *last* segment (``blocks.3`` ->
    3; ``layers.7`` in the run ``layers.1`` x26 -> 6); collapses higher up (``blocks.3.attn``)
    only mark the path as a non-first copy.
    """
    if path in ids:
        return path, 0, False
    out: list[str] = []
    segs = path.split(".")
    own, other = 0, False
    for i, seg in enumerate(segs):
        cand = ".".join([*out, seg])
        if seg.isdigit() and cand not in ids:
            prefix, k = ".".join(out), int(seg)
            start = next((st for st, c in (runs or {}).get(prefix, []) if st <= k < st + c), None)
            if start is None and ".".join([*out, "0"]) in ids:
                start = 0
            if start is not None:
                out.append(str(start))
                if i == len(segs) - 1:
                    own = k - start
                elif k != start:
                    other = True
                continue
        out.append(seg)
    res = ".".join(out)
    return (res if res in ids else None), own, other


def _metrics(rec: ModuleRecord, call: CallRecord | None) -> Tier2Metrics:
    return Tier2Metrics(
        param_count=rec.params,
        trainable=(rec.trainable > 0) if rec.params else None,
        flops=call.flops if call else None,
        activation_bytes_fp16=call.act_bytes_fp16 if call else None,
        receptive_field=call.rf if call else None,
        input_shapes=[list(s) for s in call.in_] if call else None,
        output_shapes=[list(s) for s in call.out] if call else None,
    )


def merge_tier2(ir: ArchIR, p: Tier2Payload) -> ArchIR:
    ids = {n.id for n in ir.nodes}
    by_id = {n.id: n for n in ir.nodes}
    runs = repeat_runs(ir)
    diags: list[Diagnostic] = []

    # ---- map every Tier 2 module onto Tier 1
    mapped: dict[str, tuple[str, ModuleRecord]] = {}  # tier1 id -> instance-0 record
    instances: dict[str, set[int]] = defaultdict(set)
    inst_params: dict[str, set[int]] = defaultdict(set)
    extra: list[tuple[str, ModuleRecord]] = []
    for path, rec in p.modules.items():
        if path == "":
            continue
        tid, inst, copy = map_path(path, ids, runs)
        if tid is None:
            extra.append((path, rec))
            continue
        if copy:
            continue  # inside a non-zero copy of a collapsed ancestor: instance 0 represents it
        instances[tid].add(inst)
        inst_params[tid].add(rec.params)
        if inst == 0 or tid not in mapped:
            mapped[tid] = (path, rec)

    # ---- per-node metrics (call-site nodes "relu#2" take the matching call)
    updates: dict[str, dict] = {}
    for n in ir.nodes:
        base, _, k = n.id.partition("#")
        if base not in mapped:
            continue
        _, rec = mapped[base]
        idx = int(k) - 1 if k.isdigit() else 0
        call = rec.calls[idx] if idx < len(rec.calls) else (rec.calls[0] if rec.calls else None)
        updates[n.id] = {"tier2_metrics": _metrics(rec, call)}

    # ---- exact repeat counts (dynamic ModuleList unrolling)
    corrected: dict[str, tuple[int, int]] = {}
    for tid, insts in instances.items():
        node = by_id[tid]
        n_inst = max(insts) + 1
        is_repeat_slot = tid.rsplit(".", 1)[-1] == "0" or node.repeat_count > 1
        if not is_repeat_slot or n_inst <= 1:
            continue
        parent_rep = by_id[node.parent_group_id].repeat_count if node.parent_group_id in by_id else 1
        own_old = max(1, node.repeat_count // max(1, parent_rep))
        if own_old != n_inst and (tid.rsplit(".", 1)[-1] == "0"):
            corrected[tid] = (node.repeat_count, parent_rep * n_inst)
        if len(inst_params[tid]) > 1:
            diags.append(Diagnostic(
                id="", severity="info", category="structure", code="TIER2_HETEROGENEOUS_REPEAT", node_id=tid,
                message=f"{tid}: the {n_inst} repeated instances differ in size "
                        f"({', '.join(f'{c:,}' for c in sorted(inst_params[tid]))} params); metrics show instance 0.",
            ))
    for tid, (old, new) in sorted(corrected.items(), key=lambda kv: len(kv[0])):
        for n in ir.nodes:
            if n.id == tid or n.id.startswith((tid + ".", tid + "@", tid + "#")):
                cur = updates.setdefault(n.id, {}).get("repeat_count", n.repeat_count)
                if cur % max(1, old) == 0:
                    updates[n.id]["repeat_count"] = cur // max(1, old) * new
        diags.append(Diagnostic(
            id="", severity="info", category="structure", code="TIER2_UNROLLED", node_id=tid,
            message=f"{tid}: Tier 2 unrolled {new} instance(s) (static estimate: {old}).",
        ))

    nodes = [n.model_copy(update=updates[n.id]) if n.id in updates else n for n in ir.nodes]

    # ---- modules Tier 1 could not see (e.g. inside external/opaque blocks)
    added = 0
    known = {n.id for n in nodes}
    for path, rec in sorted(extra, key=lambda kv: kv[0].count(".")):
        parent_path, _, leaf = path.rpartition(".")
        pid, inst, copy = map_path(parent_path, known, runs) if parent_path else (None, 0, False)
        if parent_path and pid is None:
            continue
        if inst != 0 or copy or added >= 500:
            continue
        parent = next((n for n in nodes if n.id == pid), None)
        if parent is not None and (parent.op_type == "External" or (parent.class_ref or "").startswith(BUILTIN_REFS)):
            continue  # internals of built-in / third-party layers (MultiheadAttention.out_proj, timm Mlp.fc1)
        nid = f"{pid}.{leaf}" if pid else leaf
        if nid in known:
            continue
        info = TORCH_LAYERS.get(rec.type)
        parent_rep = next((n.repeat_count for n in nodes if n.id == pid), 1) if pid else 1
        nodes.append(Node(
            id=nid, label=leaf, op_type=info.op_type if info else rec.type, kind="module",
            class_ref=rec.class_ref, parent_group_id=pid, repeat_count=parent_rep, editability="params_only",
            tier2_metrics=_metrics(rec, rec.calls[0] if rec.calls else None),
        ))
        known.add(nid)
        added += 1
    if added:
        diags.append(Diagnostic(
            id="", severity="info", category="structure", code="TIER2_EXTRA_MODULES",
            message=f"Tier 2 found {added} submodule(s) that static analysis could not see "
                    "(shown without data-flow edges).",
        ))

    missing = [n.id for n in ir.nodes if n.kind in STRUCTURAL and n.id.split("#")[0] not in mapped]
    if missing:
        shown = ", ".join(missing[:6]) + (" ..." if len(missing) > 6 else "")
        diags.append(Diagnostic(
            id="", severity="warning", category="structure", code="TIER2_NOT_FOUND",
            node_id=missing[0],
            message=f"{len(missing)} module(s) from static analysis do not exist in the instantiated "
                    f"model: {shown}. A branch in __init__ may depend on runtime values.",
        ))

    # ---- edge shapes
    inputs = {i.name: i for i in p.inputs}
    metr = {n.id: n.tier2_metrics for n in nodes if n.tier2_metrics}
    parent_of = {n.id: n.parent_group_id for n in nodes}

    def groups_of(nid: str) -> list[str]:
        out, cur = [], parent_of.get(nid)
        while cur and len(out) < 32:
            out.append(cur)
            cur = parent_of.get(cur)
        return out
    edges: list[Edge] = []
    for e in ir.edges:
        shape, dtype = None, None
        if e.source.startswith("input:"):
            spec = inputs.get(e.source.split(":", 1)[1])
            if spec and spec.shape:
                shape, dtype = spec.shape, spec.dtype
        else:
            m = metr.get(e.source)
            if m and m.output_shapes:
                shape = m.output_shapes[0]
        if shape is None:
            m = metr.get(e.target)
            if m and m.input_shapes:
                shape = m.input_shapes[0]
        if shape is None:
            shape = _boundary_shape(e, groups_of, metr)
        if dtype is None and e.source in mapped:
            c = mapped[e.source][1].calls
            dtype = c[0].dtype if c else None
        edges.append(e.model_copy(update={"tensor_shape": shape, "dtype": dtype}) if shape else e)

    # ---- forward problems / alignment sweep
    if not p.forward_ok and p.forward_error is not None and p.partial_forward:
        fe = p.forward_error
        diags.append(Diagnostic(
            id="", severity="info", category="env", code="TIER2_PARTIAL_FORWARD",
            node_id=_node_for(fe.module, known),
            message=f"Tier 2 traced forward() up to {fe.module or 'a data-dependent op'}, where the model "
                    f"routes on tensor values ({fe.type}: {(fe.message or '').split(chr(10))[0][:120]}); "
                    "typical of Mixture-of-Experts gating. Shapes and FLOPs are exact up to there; "
                    "parameter counts are exact for the whole model.",
            suggestion="Blocks after that point show static shapes only. Real-data profiling (Tier 4) "
                       "measures the routed experts.",
        ))
    elif not p.forward_ok and p.forward_error is not None:
        fe = p.forward_error
        diags.append(Diagnostic(
            id="", severity="warning", category="env", code="TIER2_FORWARD_FAILED",
            node_id=_node_for(fe.module, known),
            message=f"Tier 2 built the model (exact parameter counts) but could not trace forward(): "
                    f"{fe.type}: {fe.message[:300]}",
            suggestion="Set input shapes under [model] input_shapes in .archlens.toml, e.g. "
                       '{ x = [2, 3, 224, 224] } or { "batch.images" = [2, 3, 224, 224] }.',
        ))
    fails = [s for s in p.sweep if not s.ok]
    if fails:
        oks = [s.size for s in p.sweep if s.ok]
        base = next((i.shape[-1] for i in p.inputs if i.shape and len(i.shape) >= 3), None)
        for s in fails:
            # A concat/add shape clash is the encoder-decoder skip misalignment signature.
            skip_like = any(k in (s.error or "") for k in ("Sizes of tensors must match", "must match the size"))
            diags.append(Diagnostic(
                id="", severity="warning" if oks and skip_like else "info", category="structure",
                code="INPUT_SIZE_MISALIGN",
                node_id=_node_for(s.module, known),
                message=f"Input size {s.size} fails (traced at {base}): {s.error}"
                        + (f". Sizes that work: {', '.join(map(str, [base, *oks]))}." if oks else
                           ". The model appears to accept only a fixed input size."),
            ))

    model_meta = ir.model_meta
    if model_meta is not None:
        model_meta = model_meta.model_copy(update={
            "total_params": p.total_params, "trainable_params": p.trainable_params,
            "total_flops": p.total_flops,
        })
    kept = [d for d in ir.diagnostics if d.code != "STATIC_PARAMS_PARTIAL"]
    n0 = len(kept)
    numbered = [d.model_copy(update={"id": f"t2_{n0 + i:03d}"}) for i, d in enumerate(diags, 1)]
    tiers = sorted({*ir.active_tiers, 2})
    return ir.model_copy(update={
        "nodes": nodes, "edges": edges, "model_meta": model_meta, "active_tiers": tiers,
        "diagnostics": [*kept, *numbered],
    })


def _boundary_shape(e: Edge, groups_of: Callable[[str], list[str]], metr: dict[str, Tier2Metrics]):
    """Shape of an op-level wire crossing a module boundary: the module's single output / input."""
    gs, gt = groups_of(e.source), groups_of(e.target)
    left = [g for g in gs if g not in gt]  # groups the value leaves, innermost first
    for g in reversed(left):  # outermost: the value returned by that module's forward()
        m = metr.get(g)
        if m and m.output_shapes and len(m.output_shapes) == 1:
            return m.output_shapes[0]
    entered = [g for g in gt if g not in gs]
    for g in reversed(entered):
        m = metr.get(g)
        if m and m.input_shapes and len(m.input_shapes) == 1:
            return m.input_shapes[0]
    return None


def _node_for(module_path: str | None, ids: set[str]) -> str | None:
    if not module_path:
        return None
    tid = map_path(module_path, ids)[0]
    while tid is None and "." in module_path:
        module_path = module_path.rsplit(".", 1)[0]
        tid = map_path(module_path, ids)[0]
    return tid

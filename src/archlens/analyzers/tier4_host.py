"""Host side of Tier 4: request building and merging measured results into the IR (torch-free)."""

from __future__ import annotations

import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from archlens.analyzers.tier1_ast.analyze import Tier1Result
from archlens.config import Settings
from archlens.ir.merge import map_path, repeat_runs
from archlens.ir.schema import ArchIR, Diagnostic, Tier4Profile
from archlens.ir.worker_schema import Tier2Payload

TASKS = ("profile", "batch", "stress", "quant", "compile", "erf")
TASK_TITLES = {
    "profile": "Latency & memory profile", "batch": "Max batch size & checkpointing", "stress": "Gradient & AMP stress test",
    "quant": "Quantization sensitivity", "compile": "Compile & ONNX dry-run", "erf": "Effective receptive field",
}


class Tier4Unavailable(Exception):
    pass


def _int_high(ir: ArchIR) -> int:
    """Upper bound for random integer inputs: the smallest embedding table (token ids must fit)."""
    sizes = []
    for n in ir.nodes:
        if (n.class_ref or "").endswith("Embedding") or n.op_type == "Embedding":
            v = n.params_spec.get("num_embeddings")
            if v is not None and isinstance(v.value, int) and v.value > 1:
                sizes.append(v.value)
    return min(sizes) if sizes else 2


def build_request(t1: Tier1Result, ir: ArchIR, settings: Settings, repo_root: Path, tier2: Tier2Payload | None,
                  tasks: list[str], params: dict[str, Any] | None = None) -> dict[str, Any]:
    from archlens.analyzers.tier2_host import Tier2Unavailable
    from archlens.analyzers.tier2_host import build_request as t2_request

    try:
        base = t2_request(t1, settings, repo_root)
    except Tier2Unavailable as e:
        raise Tier4Unavailable(str(e)) from None
    inputs: list[dict[str, Any]] = []
    if tier2 is not None and tier2.inputs and (tier2.forward_ok or tier2.partial_forward):
        inputs = [i.model_dump(exclude_none=False) for i in tier2.inputs]
    elif settings.model.input_shapes:
        for name, shape in settings.model.input_shapes.items():
            if "." not in name:
                inputs.append({"name": name, "shape": list(shape),
                               "dtype": settings.model.input_dtypes.get(name, "float32")})
    if not inputs:
        raise Tier4Unavailable("forward() inputs are unknown: Tier 2 could not trace forward(). Set "
                               "[model] input_shapes in .archlens.toml.")
    p = dict(params or {})
    if p.get("batch"):
        b = int(p["batch"])
        for i in inputs:
            if i.get("shape"):
                i["shape"] = [b, *i["shape"][1:]]
    req = {
        "repo_root": str(Path(repo_root).resolve()), "entry": base["entry"], "init_args": base["init_args"],
        "init_kwargs": base["init_kwargs"], "default_dtype": base.get("default_dtype"), "inputs": inputs,
        "tasks": [t for t in tasks if t in TASKS], "device": p.get("device") or settings.defaults.device,
        "int_high": _int_high(ir), "warmup": int(p.get("warmup", 2)), "iters": int(p.get("iters", 5)),
        "steps": int(p.get("steps", 3)), "max_batch": int(p.get("max_batch", 4096)),
        "budget_mb": p.get("budget_mb"), "time_budget_s": float(p.get("time_budget_s", 60)),
        "quant_threshold": float(p.get("quant_threshold", 1e-3)),
    }
    if p.get("weights"):
        req["weights"] = str(p["weights"])
        req["weights_transform"] = p.get("weights_transform") or {}
        req["allow_unsafe_pickle"] = bool(p.get("allow_unsafe_pickle") or settings.security.allow_unsafe_pickle)
    return req


# ----------------------------------------------------------------------------- merge
def _break_nodes(ir: ArchIR, frames: list[dict[str, Any]], repo_root: str) -> list[str]:
    """Graph nodes a dynamo graph-break frame points at (exact forward line, else the class)."""
    out: list[str] = []
    root = repo_root.rstrip("/") + "/"
    for f in reversed(frames):
        file = str(f.get("file") or "")
        if not file.startswith(root):
            continue
        rel, line = file[len(root):], int(f.get("line") or 0)
        hit = [n.id for n in ir.nodes if n.source_forward and n.source_forward.file == rel and n.source_forward.line == line]
        if hit:
            return hit[:1]
        cls = next((m for m in ir.repo_modules if m.file == rel and m.line_span[0] <= line <= m.line_span[1]), None)
        if cls is not None:
            owner = [n.id for n in ir.nodes if n.class_ref == cls.class_ref]
            if owner:
                return owner[:1]
            if ir.model_meta and ir.model_meta.class_name == cls.name:
                return []
    return out


def merge_tier4(ir: ArchIR, payload: dict[str, Any], repo_root: str = "") -> ArchIR:
    ids = {n.id for n in ir.nodes if n.kind in ("module", "container")}
    runs = repeat_runs(ir)
    dev = (payload.get("device") or {}).get("name")
    tasks = payload.get("tasks") or {}
    per: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    def put(path: str, field: str, v: Any) -> None:
        if v is None or path == "":
            return
        nid, _, _ = map_path(path, ids, runs)
        if nid is not None:
            per[nid][field].append(float(v))

    prof = tasks.get("profile") or {}
    for path, r in (prof.get("modules") or {}).items():
        put(path, "fwd_ms", r.get("fwd_ms"))
        put(path, "peak_vram_bytes", r.get("mem_bytes"))
    stress = tasks.get("stress") or {}
    for path, r in (stress.get("modules") or {}).items():
        put(path, "grad_l2_norm", r.get("grad_l2"))
        put(path, "dead_activation_pct", r.get("dead_activation_pct"))
        put(path, "attention_entropy", r.get("attention_entropy"))
        put(path, "fp16_cosine_vs_fp32", r.get("amp_cosine"))
    quant = tasks.get("quant") or {}
    for path, r in (quant.get("layers") or {}).items():
        put(path, "quant_int8_mse", r.get("int8_mse"))
    breaks: dict[str, list[str]] = defaultdict(list)
    diags: list[Diagnostic] = []
    comp = tasks.get("compile") or {}
    for b in comp.get("breaks") or []:
        nodes = _break_nodes(ir, b.get("frames") or [], repo_root)
        where = next((f"{f['file'].rsplit('/', 1)[-1]}:{f['line']}" for f in reversed(b.get("frames") or [])), "")
        for nid in nodes:
            breaks[nid].append(b["reason"][:200])
        diags.append(Diagnostic(id="", severity="warning", category="profile", code="GRAPH_BREAK",
                                node_id=nodes[0] if nodes else None,
                                message=f"torch.compile graph break{' at ' + where if where else ''}: {b['reason'][:240]}",
                                suggestion="Each break splits the compiled graph; move host syncs / data-dependent "
                                           "Python out of forward()."))
    onnx = comp.get("onnx") or {}
    if comp and not onnx.get("ok") and onnx.get("error"):
        diags.append(Diagnostic(id="", severity="warning", category="profile", code="ONNX_EXPORT_FAILED",
                                message=f"ONNX export failed: {onnx['error'][:300]}"))
    elif onnx.get("max_abs_diff") is not None and onnx["max_abs_diff"] > 1e-3:
        diags.append(Diagnostic(id="", severity="warning", category="profile", code="ONNX_MISMATCH",
                                message=f"onnxruntime output differs from PyTorch by up to {onnx['max_abs_diff']:.2e}."))
    agg_min = {"fp16_cosine_vs_fp32"}
    agg_max = {"quant_int8_mse"}
    updates: dict[str, Tier4Profile] = {}
    for nid in set(per) | set(breaks):
        vals = per.get(nid, {})

        def red(field: str, vals: dict[str, list[float]] = vals) -> float | None:
            xs = vals.get(field)
            if not xs:
                return None
            if field in agg_min:
                return min(xs)
            if field in agg_max:
                return max(xs)
            return statistics.mean(xs)

        pv = red("peak_vram_bytes")
        updates[nid] = Tier4Profile(
            device=dev, fwd_ms=_r(red("fwd_ms"), 4), bwd_ms=None, peak_vram_bytes=int(pv) if pv is not None else None,
            grad_l2_norm=_r(red("grad_l2_norm"), 8), dead_activation_pct=_r(red("dead_activation_pct"), 3),
            attention_entropy=_r(red("attention_entropy"), 4), fp16_cosine_vs_fp32=_r(red("fp16_cosine_vs_fp32"), 6),
            quant_int8_mse=red("quant_int8_mse"), compile_graph_breaks=breaks.get(nid, [])[:10],
            onnx_max_abs_diff=None,
        )
    # ---- diagnostics from measurements
    if stress.get("nonfinite_loss_steps"):
        loaded = (payload.get("weights") or {}).get("path")
        diags.append(Diagnostic(id="", severity="error", category="profile", code="NONFINITE_LOSS",
                                message=f"The training loss was NaN/Inf in {stress['nonfinite_loss_steps']} of "
                                        f"{stress.get('steps')} stress-test step(s)"
                                        + (f" with the weights from {Path(loaded).name}." if loaded else "."),
                                suggestion="Check the Weights tab for NaN/Inf tensors, or lower the learning rate."))
    bad_grads = stress.get("nonfinite_grads") or []
    if 0 < len(bad_grads) <= 5:
        for path in bad_grads:
            nid = map_path(path.rsplit(".", 1)[0], ids, runs)[0]
            diags.append(Diagnostic(id="", severity="error", category="profile", code="NONFINITE_GRAD", node_id=nid,
                                    message=f"{path}: gradient became NaN/Inf during the stress test."))
    elif bad_grads:  # usually one bad weight poisoning everything: one diagnostic, not hundreds
        diags.append(Diagnostic(id="", severity="error", category="profile", code="NONFINITE_GRAD",
                                message=f"Gradients became NaN/Inf in {len(bad_grads)} parameter(s) during the stress "
                                        f"test (e.g. {', '.join(bad_grads[:3])}). A single NaN weight or loss spreads "
                                        "to every gradient; fix the first one."))
    for nid, u in updates.items():
        if u.dead_activation_pct is not None and u.dead_activation_pct >= 50:
            diags.append(Diagnostic(id="", severity="warning", category="profile", code="DEAD_ACTIVATIONS", node_id=nid,
                                    message=f"{nid}: {u.dead_activation_pct:.0f}% of units never activate on the test batch.",
                                    suggestion="Check init / normalisation before this activation, or use a leaky variant."))
        if u.fp16_cosine_vs_fp32 is not None and u.fp16_cosine_vs_fp32 < 0.99:
            diags.append(Diagnostic(id="", severity="warning", category="profile", code="AMP_DIVERGENCE", node_id=nid,
                                    message=f"{nid}: {stress.get('amp_dtype', 'low')}-precision output has cosine "
                                            f"{u.fp16_cosine_vs_fp32:.4f} to fp32; keep this block in fp32."))
    grads = [u.grad_l2_norm for u in updates.values() if u.grad_l2_norm]
    if len(grads) >= 4:
        med = statistics.median(grads)
        for nid, u in updates.items():
            if u.grad_l2_norm is not None and med > 0 and u.grad_l2_norm < med * 1e-4:
                diags.append(Diagnostic(id="", severity="info", category="profile", code="VANISHING_GRAD", node_id=nid,
                                        message=f"{nid}: gradient norm {u.grad_l2_norm:.1e} is 10,000x below the "
                                                f"median ({med:.1e})."))
    batch = tasks.get("batch") or {}
    if batch.get("no_oom_up_to"):
        diags.append(Diagnostic(id="", severity="info", category="profile", code="MAX_BATCH",
                                message=f"No out-of-memory on {dev} up to batch {batch['no_oom_up_to']} (the search "
                                        "cap); raise it in the job settings to search further."))
    elif batch.get("max_batch"):
        how = "measured with real OOMs" if batch.get("method") == "measured" else "extrapolated from measured memory"
        diags.append(Diagnostic(id="", severity="info", category="profile", code="MAX_BATCH",
                                message=f"Largest training batch on {dev}: about {batch['max_batch']} ({how})."))
    if quant.get("keep_list"):
        k = quant["keep_list"]
        diags.append(Diagnostic(id="", severity="info", category="profile", code="QUANT_KEEP_LIST",
                                message=f"Quantization: {len(k.get('int4', []))} layer(s) INT4-safe, "
                                        f"{len(k.get('int8', []))} INT8-safe, {len(k.get('keep_high_precision', []))} "
                                        "should stay in high precision."))
    for name, t in tasks.items():
        if isinstance(t, dict) and t.get("error"):
            e = t["error"]
            diags.append(Diagnostic(id="", severity="warning", category="profile", code="TIER4_TASK_FAILED",
                                    message=f"Tier 4 {name} failed: {e.get('type')}: {str(e.get('message'))[:240]}"))
    nodes = [n.model_copy(update={"tier4_profile": updates[n.id]}) if n.id in updates else n for n in ir.nodes]
    keep = [d for d in ir.diagnostics if d.category != "profile"]
    n0 = len(keep)
    numbered = [d.model_copy(update={"id": f"diag_{n0 + i + 1:03d}"}) for i, d in enumerate(diags)]
    return ir.model_copy(update={"nodes": nodes, "diagnostics": [*keep, *numbered],
                                 "active_tiers": sorted({*ir.active_tiers, 4})})


def _r(v: float | None, nd: int) -> float | None:
    return round(v, nd) if v is not None else None

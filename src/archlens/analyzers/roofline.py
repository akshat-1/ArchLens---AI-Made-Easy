"""Target-hardware roofline + activation-checkpointing simulator (host side, pure Python).

Runs on the Tier 2 metrics already in the IR (FLOPs and shapes traced at a small batch). For
each leaf block:

    bytes  = 2 * (params + input numel + output numel)       (fp16/bf16 storage)
    AI     = flops / bytes            ridge = peak_flops / bandwidth
    bound  = "compute" if AI >= ridge else "memory"
    time   = max(flops / peak, bytes / bandwidth)            (per instance, ideal)

Checkpointing a block keeps only its input instead of every internal activation:

    saved = (sum of internal activations - block input) * instances
"""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from functools import lru_cache
from importlib.resources import files
from typing import Any

from archlens.ir.schema import ArchIR, Node

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib


@dataclass(frozen=True)
class Hardware:
    key: str
    name: str
    fp32_tflops: float
    half_tflops: float
    bandwidth_gbs: float
    memory_gb: float

    def peak(self, precision: str) -> float:
        return (self.fp32_tflops if precision == "fp32" else self.half_tflops) * 1e12


@lru_cache(maxsize=1)
def hardware_table() -> dict[str, Hardware]:
    raw = tomllib.loads((files("archlens") / "data" / "hardware.toml").read_text(encoding="utf-8"))
    return {k: Hardware(key=k, **v) for k, v in raw.items()}


def _numel(shape: list[int | str]) -> int:
    n = 1
    for s in shape:
        n *= int(s) if isinstance(s, int) else 1
    return n


NO_OP_TYPES = {"Identity", "Dropout"}  # free at inference: never "slow blocks"


def _leaf_ids(ir: ArchIR) -> set[str]:
    # only child *modules* make a block non-leaf; inlined op / param nodes of its forward don't
    parents = {n.parent_group_id for n in ir.nodes if n.parent_group_id and n.kind in ("module", "container")
               and n.op_type not in NO_OP_TYPES}
    return {n.id for n in ir.nodes
            if n.kind == "module" and n.id not in parents and n.tier2_metrics and n.op_type not in NO_OP_TYPES}


@dataclass
class BlockRoof:
    id: str
    label: str
    op_type: str
    instances: int
    flops: int
    bytes: int
    intensity: float
    bound: str
    est_us: float  # all instances, at the requested batch


@dataclass
class CheckpointCandidate:
    id: str
    label: str
    instances: int
    activation_bytes: int
    saved_bytes: int
    recompute_flops: int


def _scale(n: Node, batch: int, traced: int) -> float:
    return batch / max(1, traced)


def roofline(ir: ArchIR, hw_key: str, batch: int | None = None, precision: str = "half") -> dict[str, Any]:
    table = hardware_table()
    hw = table.get(hw_key) or table["a100"]
    traced = _traced_batch(ir)
    batch = batch or traced
    peak, bw = hw.peak(precision), hw.bandwidth_gbs * 1e9
    ridge = peak / bw
    elem = 4 if precision == "fp32" else 2
    blocks: list[BlockRoof] = []
    for n in ir.nodes:
        if n.id not in _leaf_ids(ir):
            continue
        m = n.tier2_metrics
        assert m is not None
        if m.output_shapes is None and m.flops is None:
            continue  # never called as a module (e.g. MLA uses wkv_b.weight directly); cost is in its parent
        k = _scale(n, batch, traced)
        flops = int((m.flops or 0) * k)
        acts = sum(_numel(s) for s in (m.input_shapes or [])) + sum(_numel(s) for s in (m.output_shapes or []))
        weights = m.param_count or 0
        if "embedding" in (n.op_type + (n.class_ref or "")).lower():
            # a lookup reads only the gathered rows (= the output), not the whole table
            weights = min(weights, int(sum(_numel(s) for s in (m.output_shapes or [])) * k))
        nbytes = int(elem * (weights + acts * k))
        ai = flops / nbytes if nbytes else 0.0
        t = max(flops / peak, nbytes / bw) * 1e6 * n.repeat_count
        blocks.append(BlockRoof(n.id, n.label, n.op_type, n.repeat_count, flops, nbytes, round(ai, 2),
                                "compute" if ai >= ridge else "memory", round(t, 3)))
    total_t = sum(b.est_us for b in blocks)
    return {
        "hardware": asdict(hw),
        "hardware_options": {k: v.name for k, v in table.items()},
        "precision": precision,
        "batch": batch,
        "traced_batch": traced,
        "ridge_flops_per_byte": round(ridge, 1),
        "blocks": [asdict(b) for b in blocks],
        "est_forward_ms": round(total_t / 1000, 6),
        "checkpointing": [asdict(c) for c in checkpoint_candidates(ir, batch, traced, elem)],
        "activation_bytes_total": int(sum(
            (n.tier2_metrics.activation_bytes_fp16 or 0) * (elem / 2) * n.repeat_count * batch / max(1, traced)
            for n in ir.nodes if n.id in _leaf_ids(ir) and n.tier2_metrics
        )),
    }


def _traced_batch(ir: ArchIR) -> int:
    for e in ir.edges:
        if e.source.startswith("input:") and e.tensor_shape:
            b = e.tensor_shape[0]
            if isinstance(b, int) and b > 0:
                return b
    return 2


def checkpoint_candidates(ir: ArchIR, batch: int, traced: int, elem: int = 2) -> list[CheckpointCandidate]:
    by_id = {n.id: n for n in ir.nodes}
    leaves = _leaf_ids(ir)
    k = batch / max(1, traced) * elem / 2
    out: list[CheckpointCandidate] = []
    for n in ir.nodes:
        if n.kind != "module" or n.id in leaves or not n.tier2_metrics:
            continue
        parent = by_id.get(n.parent_group_id or "")
        # One candidate per repeated slot / top-level block (not every nested submodule).
        if parent is not None and parent.kind == "module" and parent.tier2_metrics:
            continue
        inside = [by_id[i] for i in leaves if i.startswith(n.id + ".")]
        per_inst = sum((c.tier2_metrics.activation_bytes_fp16 or 0) for c in inside if c.tier2_metrics)
        own = n.repeat_count
        inst = max(1, own // max(1, parent.repeat_count if parent else 1))
        first_in = (n.tier2_metrics.input_shapes or [[]])
        keep = 2 * sum(_numel(s) for s in first_in)
        saved = max(0, per_inst - keep) * own
        if saved <= 0:
            continue
        out.append(CheckpointCandidate(n.id, n.label, inst, int(per_inst * own * k), int(saved * k),
                                       int((n.tier2_metrics.flops or 0) * own * batch / max(1, traced))))
    out.sort(key=lambda c: -c.saved_bytes)
    return out[:24]


def annotate_bounds(ir: ArchIR, hw_key: str) -> ArchIR:
    """Fill ``Tier2Metrics.bound`` for leaf blocks using the default target hardware."""
    res = roofline(ir, hw_key)
    bound = {b["id"]: b["bound"] for b in res["blocks"]}
    nodes = [
        n.model_copy(update={"tier2_metrics": n.tier2_metrics.model_copy(update={"bound": bound[n.id]})})
        if n.id in bound and n.tier2_metrics else n
        for n in ir.nodes
    ]
    return ir.model_copy(update={"nodes": nodes})

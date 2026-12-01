"""Host side of Tier 3: key remap workbench, merge of weight health into the IR, job request.

Torch-free. The worker (``tier3_weights.worker``) reads tensors; everything about *names* (which
checkpoint key belongs to which graph node, prefix drift, missing/orphan keys, the generated
``remap_state_dict()``) happens here, so the Remap Workbench also works for ``.safetensors`` files
without any torch environment (from the file header alone).
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from archlens.ir.merge import map_path, repeat_runs
from archlens.ir.schema import ArchIR, Diagnostic, Node, Tier3Weights

COMMON_PREFIXES = ("module.", "_orig_mod.", "model.", "net.", "network.", "backbone.", "ema.", "ema_model.",
                   "state_dict.", "encoder.", "student.", "teacher.")
HEAD_HINTS = ("head", "fc", "classifier", "lm_head", "cls", "logits", "out_proj_final", "output")
STATUS_RANK = {"exact": 0, "prefix_drift": 1, "orphan": 2, "missing": 3, "shape_mismatch": 4}


# ----------------------------------------------------------------------------- expected keys
def _ints(v: Any) -> list[int] | None:
    if isinstance(v, int) and not isinstance(v, bool):
        return [v]
    if isinstance(v, list | tuple) and all(isinstance(x, int) and not isinstance(x, bool) for x in v):
        return list(v)
    return None


def _p(n: Node, *names: str, default: Any = None) -> Any:
    for k in names:
        pv = n.params_spec.get(k)
        if pv is not None and pv.value is not None:
            return pv.value
    return default


def static_param_shapes(n: Node) -> dict[str, list[int] | None]:
    """state_dict entries (relative names) of a built-in torch layer, from its constructor args."""
    cls = (n.class_ref or "").rsplit(".", 1)[-1]
    bias = _p(n, "bias", default=True)
    out: dict[str, list[int] | None] = {}
    if cls == "Linear":
        i, o = _p(n, "in_features"), _p(n, "out_features")
        out["weight"] = [o, i] if isinstance(i, int) and isinstance(o, int) else None
        if bias:
            out["bias"] = [o] if isinstance(o, int) else None
    elif cls in ("Conv1d", "Conv2d", "Conv3d", "ConvTranspose1d", "ConvTranspose2d", "ConvTranspose3d"):
        nd = int(cls[-2])
        i, o, g = _p(n, "in_channels"), _p(n, "out_channels"), _p(n, "groups", default=1)
        k = _ints(_p(n, "kernel_size"))
        if k is not None and len(k) == 1:
            k = k * nd
        ok = isinstance(i, int) and isinstance(o, int) and isinstance(g, int) and k is not None
        if ok:
            out["weight"] = [i, o // g, *k] if cls.startswith("ConvTranspose") else [o, i // g, *k]
        else:
            out["weight"] = None
        if bias:
            out["bias"] = [o] if isinstance(o, int) else None
    elif cls in ("BatchNorm1d", "BatchNorm2d", "BatchNorm3d", "SyncBatchNorm"):
        c = _p(n, "num_features")
        shape = [c] if isinstance(c, int) else None
        if _p(n, "affine", default=True):
            out.update(weight=shape, bias=shape)
        if _p(n, "track_running_stats", default=True):
            out.update(running_mean=shape, running_var=shape, num_batches_tracked=[])
    elif cls in ("LayerNorm", "RMSNorm"):
        s = _ints(_p(n, "normalized_shape"))
        if _p(n, "elementwise_affine", default=True):
            out["weight"] = s
            if cls == "LayerNorm" and _p(n, "bias", default=True):
                out["bias"] = s
    elif cls == "GroupNorm":
        c = _p(n, "num_channels")
        if _p(n, "affine", default=True):
            out.update(weight=[c] if isinstance(c, int) else None, bias=[c] if isinstance(c, int) else None)
    elif cls == "Embedding":
        v, d = _p(n, "num_embeddings"), _p(n, "embedding_dim")
        out["weight"] = [v, d] if isinstance(v, int) and isinstance(d, int) else None
    elif cls == "MultiheadAttention":
        e = _p(n, "embed_dim")
        ok = isinstance(e, int)
        out.update({"in_proj_weight": [3 * e, e] if ok else None, "out_proj.weight": [e, e] if ok else None})
        if bias:
            out.update({"in_proj_bias": [3 * e] if ok else None, "out_proj.bias": [e] if ok else None})
    return out


def _instances(ir: ArchIR) -> dict[str, list[str]]:
    """Graph node id -> every concrete module path it stands for (collapsed repeats expanded)."""
    runs = repeat_runs(ir)
    out: dict[str, list[str]] = {}
    for n in ir.nodes:
        if n.kind not in ("module", "container", "param"):
            continue
        paths = [""]
        segs = n.id.split(".")
        for i, seg in enumerate(segs):
            prefix = ".".join(segs[:i])
            span = next(((st, c) for st, c in runs.get(prefix, []) if seg.isdigit() and st == int(seg)), None)
            if span is None:
                paths = [f"{p}.{seg}" if p else seg for p in paths]
            else:
                paths = [f"{p}.{k}" if p else str(k) for p in paths for k in range(span[0], span[0] + span[1])]
            if len(paths) > 20000:
                break
        out[n.id] = paths
    return out


def _unregistered(ir: ArchIR) -> set[str]:
    by_id = {n.id: n for n in ir.nodes}
    bad: set[str] = set()
    for n in ir.nodes:
        if n.kind == "container" and n.class_ref is None and n.label.endswith("(unregistered)"):
            bad.add(n.id)
    for n in ir.nodes:
        cur = n.parent_group_id
        while cur:
            if cur in bad:
                bad.add(n.id)
                break
            cur = by_id[cur].parent_group_id if cur in by_id else None
    return bad


def expected_state(ir: ArchIR, exact: dict[str, list[int]] | None = None) -> tuple[dict[str, list[int] | None], str]:
    """Model state_dict key -> shape (None = unknown). Exact from Tier 2 when available."""
    if exact:
        return {k: list(v) for k, v in exact.items()}, "tier2"
    inst = _instances(ir)
    skip = _unregistered(ir)
    out: dict[str, list[int] | None] = {}
    for n in ir.nodes:
        if n.id in skip:
            continue
        if n.kind == "param":
            for p in inst.get(n.id, []):
                out[p] = None
        elif n.kind == "module":
            rel = static_param_shapes(n)
            for p in inst.get(n.id, []):
                for k, shape in rel.items():
                    out[f"{p}.{k}"] = shape
    return out, "static"


# ----------------------------------------------------------------------------- remap
@dataclass
class RemapEntry:
    ckpt_key: str | None
    model_key: str | None
    status: str  # exact | prefix_drift | shape_mismatch | missing | orphan
    ckpt_shape: list[int] | None = None
    model_shape: list[int] | None = None
    fix: str | None = None  # rename | inflate_in_channels | head_swap | drop | None


@dataclass
class Remap:
    transform: dict[str, str] = field(default_factory=dict)  # {"strip": "module."} / {"add": "model."}
    entries: list[RemapEntry] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    code: str = ""
    source: str = "static"  # where expected shapes came from: tier2 (exact) | static

    def as_json(self) -> dict[str, Any]:
        return {"transform": self.transform, "counts": self.counts, "code": self.code, "source": self.source,
                "entries": [e.__dict__ for e in self.entries]}


def _apply(key: str, tf: dict[str, str]) -> str:
    strip, add = tf.get("strip", ""), tf.get("add", "")
    if strip and key.startswith(strip):
        key = key[len(strip):]
    return add + key


def _candidates(ck: list[str], exp: set[str]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = [{}]
    prefixes = {p for p in COMMON_PREFIXES}
    for k in ck[:2000]:  # also learn "module.model." style multi-level prefixes
        m = re.match(r"^((?:[A-Za-z_]\w*\.){1,2})", k)
        if m:
            prefixes.add(m.group(1))
    for p in sorted(prefixes):
        out.append({"strip": p})
        out.append({"add": p})
        for q in COMMON_PREFIXES:
            if q != p:
                out.append({"strip": p, "add": q})
    return out


def _shape_fix(key: str, cs: list[int], ms: list[int]) -> str | None:
    if len(cs) == len(ms) == 4 and cs[0] == ms[0] and cs[2:] == ms[2:] and cs[1] != ms[1]:
        return "inflate_in_channels"
    leaf_mod = key.rsplit(".", 2)[-2] if key.count(".") else key
    if cs[1:] == ms[1:] and cs[0] != ms[0] and any(h in leaf_mod.lower() for h in HEAD_HINTS):
        return "head_swap"
    if len(cs) == 1 and len(ms) == 1 and any(h in key.lower() for h in HEAD_HINTS):
        return "head_swap"
    return None


def remap(ckpt: dict[str, list[int]], expected: dict[str, list[int] | None], source: str = "static",
          filename: str = "checkpoint") -> Remap:
    exp = set(expected)
    ck = list(ckpt)
    best: tuple[int, dict[str, str]] = (-1, {})
    for tf in _candidates(ck, exp):
        hits = sum(1 for k in ck if _apply(k, tf) in exp)
        if hits > best[0] or (hits == best[0] and len(tf) < len(best[1])):
            best = (hits, tf)
    tf = best[1]
    r = Remap(transform=tf, source=source)
    used: set[str] = set()
    orphans: list[str] = []
    for k in ck:
        mk = _apply(k, tf)
        if mk in exp:
            used.add(mk)
            cs, ms = ckpt[k], expected[mk]
            if ms is not None and list(cs) != list(ms):
                r.entries.append(RemapEntry(k, mk, "shape_mismatch", list(cs), list(ms), _shape_fix(mk, list(cs), list(ms))))
            else:
                r.entries.append(RemapEntry(k, mk, "exact" if mk == k else "prefix_drift", list(cs), ms))
        else:
            orphans.append(k)
    missing = [m for m in expected if m not in used]
    # unique same-shape suffix matches between orphans and missing keys -> renames
    by_tail: dict[tuple[str, tuple[int, ...] | None], list[str]] = defaultdict(list)
    for m in missing:
        tail = ".".join(m.split(".")[-2:])
        by_tail[(tail, tuple(expected[m]) if expected[m] is not None else None)].append(m)
    renamed: set[str] = set()
    for k in orphans:
        tail = ".".join(_apply(k, tf).split(".")[-2:])
        cand = by_tail.get((tail, tuple(ckpt[k])), [])
        cand = [c for c in cand if c not in renamed]
        if len(cand) == 1:
            renamed.add(cand[0])
            r.entries.append(RemapEntry(k, cand[0], "prefix_drift", list(ckpt[k]), expected[cand[0]], "rename"))
        else:
            r.entries.append(RemapEntry(k, None, "orphan", list(ckpt[k]), None, "drop"))
    for m in missing:
        if m not in renamed:
            r.entries.append(RemapEntry(None, m, "missing", None, expected[m]))
    r.counts = {s: sum(1 for e in r.entries if e.status == s) for s in STATUS_RANK}
    r.code = remap_code(r, filename)
    return r


def remap_code(r: Remap, filename: str) -> str:
    renames = {e.ckpt_key: e.model_key for e in r.entries if e.fix == "rename"}
    drops = sorted(e.ckpt_key for e in r.entries if e.fix == "drop" and e.ckpt_key)
    inflate = [e for e in r.entries if e.fix == "inflate_in_channels"]
    heads = [e for e in r.entries if e.fix == "head_swap"]
    other = [e for e in r.entries if e.status == "shape_mismatch" and e.fix is None]
    missing = [e.model_key for e in r.entries if e.status == "missing"]
    c = r.counts
    lines = [
        "import torch",
        "",
        "",
        "def remap_state_dict(sd: dict) -> dict:",
        f'    """Generated by ArchLens for {filename}.',
        "",
        f"    {c.get('exact', 0)} exact, {c.get('prefix_drift', 0)} renamed, {c.get('shape_mismatch', 0)} shape "
        f"mismatch(es), {c.get('missing', 0)} missing, {c.get('orphan', 0)} orphan key(s).",
        '    """',
    ]
    strip, add = r.transform.get("strip"), r.transform.get("add")
    if renames:
        lines.append("    renames = {")
        lines += [f"        {k!r}: {v!r}," for k, v in sorted(renames.items())]
        lines.append("    }")
    if drops:
        lines.append(f"    drop = {set(drops)!r}  # keys the model does not have" if len(drops) <= 12 else
                     f"    drop = set({drops[:200]!r})  # keys the model does not have")
    lines += ["    out = {}", "    for k, v in sd.items():"]
    if drops:
        lines += ["        if k in drop:", "            continue"]
    if renames:
        lines += ["        if k in renames:", "            out[renames[k]] = v", "            continue"]
    if strip:
        lines += [f"        if k.startswith({strip!r}):", f"            k = k[{len(strip)}:]"]
    if add:
        lines.append(f"        k = {add!r} + k")
    lines.append("        out[k] = v")
    for e in inflate:
        cs, ms = e.ckpt_shape or [], e.model_shape or []
        lines += [
            f"    # input-channel inflation: {e.model_key} {tuple(cs)} -> {tuple(ms)}",
            f"    w = out[{e.model_key!r}]",
            f"    reps = -(-{ms[1]} // w.shape[1])  # ceil",
            f"    out[{e.model_key!r}] = w.repeat(1, reps, 1, 1)[:, :{ms[1]}] * (w.shape[1] / {ms[1]})",
        ]
    for e in heads:
        lines += [f"    # head swap: {e.model_key} {tuple(e.ckpt_shape or [])} -> {tuple(e.model_shape or [])}; keep "
                  "the model's fresh init (fine-tune it)",
                  f"    out.pop({e.model_key!r}, None)"]
    for e in other:
        lines.append(f"    # shape mismatch, needs a manual decision: {e.model_key} {tuple(e.ckpt_shape or [])} "
                     f"vs model {tuple(e.model_shape or [])}")
    lines.append("    return out")
    lines.append("")
    tail = ", strict=False" if (missing or heads) else ""
    lines.append(f"# model.load_state_dict(remap_state_dict(sd){tail})")
    if missing:
        shown = ", ".join(missing[:5]) + (" ..." if len(missing) > 5 else "")
        lines.append(f"# {len(missing)} model key(s) are not in the checkpoint and keep their init: {shown}")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- merge
def _owner(ir: ArchIR, model_key: str, ids: set[str], runs: dict) -> str | None:
    path = model_key.rsplit(".", 1)[0] if "." in model_key else model_key
    while True:
        nid = map_path(path, ids, runs)[0]
        if nid is not None:
            return nid
        if "." not in path:
            return map_path(model_key, ids, runs)[0]
        path = path.rsplit(".", 1)[0]


def merge_tier3(ir: ArchIR, payload: dict[str, Any], rm: Remap) -> ArchIR:
    tensors: dict[str, dict[str, Any]] = payload.get("tensors", {})
    ids = {n.id for n in ir.nodes if n.kind in ("module", "container", "param")}
    runs = repeat_runs(ir)
    groups: dict[str, list[tuple[RemapEntry, dict[str, Any]]]] = defaultdict(list)
    for e in rm.entries:
        key = e.model_key or (e.ckpt_key and _apply(e.ckpt_key, rm.transform))
        if not key:
            continue
        nid = _owner(ir, key, ids, runs)
        if nid is not None:
            groups[nid].append((e, tensors.get(e.ckpt_key or "", {})))
    updates: dict[str, Tier3Weights] = {}
    diags: list[Diagnostic] = []
    for nid, items in groups.items():
        sts = [st for _, st in items if st]
        status = max((e.status for e, _ in items), key=lambda s: STATUS_RANK[s])
        nan = sum(st.get("nan", 0) for st in sts)
        inf = sum(st.get("inf", 0) for st in sts)
        zero = sum(st.get("zero", 0) for st in sts)
        numel = sum(st.get("numel", 0) for st in sts if "nan" in st)
        wts = [st for (e, st) in items if st and (e.model_key or "").endswith("weight") and "dead_unit_pct" in st]
        dead = max((st["dead_unit_pct"] for st in wts), default=None)
        spec = [st for st in wts if st.get("spectral_norm") is not None]
        d2 = sum((st.get("delta_l2") or 0.0) ** 2 for st in sts)
        b2 = sum((st.get("before_l2") or 0.0) ** 2 for st in sts)
        has_drift = any("delta_l2" in st for st in sts)
        cos = [st["cosine"] for st in sts if st.get("cosine") is not None]
        updates[nid] = Tier3Weights(
            match_status=status, nan_count=nan if sts else None, inf_count=inf if sts else None,
            zero_count=zero if sts else None, dead_unit_pct=dead,
            sparsity_pct=round(100.0 * zero / numel, 4) if numel else None,
            l2_norm=round(sum((st.get("l2") or 0.0) ** 2 for st in sts) ** 0.5, 6) if sts else None,
            outlier_ratio=max((st["outlier_ratio"] for st in sts if st.get("outlier_ratio")), default=None),
            spectral_norm=max((st["spectral_norm"] for st in spec), default=None),
            condition_number=max((st["condition_number"] for st in spec if st.get("condition_number")), default=None),
            effective_rank_ratio=min((st["effective_rank_ratio"] for st in spec), default=None),
            esd_alpha=max((st["esd_alpha"] for st in spec if st.get("esd_alpha")), default=None),
            checkpoint_drift_rel=round((d2 ** 0.5) / (b2 ** 0.5), 6) if has_drift and b2 > 0 else None,
            checkpoint_cosine=min(cos) if cos else None,
        )
        for e, st in items:
            k = e.ckpt_key or e.model_key
            if st.get("nan") or st.get("inf"):
                diags.append(Diagnostic(id="", severity="error", category="weights", code="WEIGHT_NONFINITE", node_id=nid,
                                        message=f"{k} has {st.get('nan', 0)} NaN and {st.get('inf', 0)} Inf value(s).",
                                        suggestion="Check the run that produced this checkpoint (LR spikes, fp16 "
                                                   "overflow, a bad resume); re-initialise or restore this tensor."))
            if st.get("dead_units"):
                idx = ", ".join(str(i) for i in st.get("dead_idx", [])[:8])
                diags.append(Diagnostic(id="", severity="warning", category="weights", code="DEAD_UNITS", node_id=nid,
                                        message=f"{k}: {st['dead_units']} of {st['shape'][0]} output unit(s) are all "
                                                f"zero (dead), index {idx}.",
                                        suggestion="Dead units waste capacity. Common causes: dying ReLU, too-high LR, "
                                                   "or pruning. Re-initialise them or lower the LR."))
            if st.get("esd_alpha") and st["esd_alpha"] > 6 and (st.get("numel") or 0) >= 4096:
                diags.append(Diagnostic(id="", severity="info", category="weights", code="SPECTRAL_UNDERTRAINED",
                                        node_id=nid, message=f"{k}: ESD power-law alpha {st['esd_alpha']} (> 6): this "
                                                             "layer looks under-trained (weights close to random)."))
    c = rm.counts
    if c.get("shape_mismatch") or c.get("missing") or c.get("orphan"):
        diags.append(Diagnostic(
            id="", severity="warning", category="weights", code="CHECKPOINT_MISMATCH",
            message=f"Checkpoint vs model: {c.get('exact', 0)} exact, {c.get('prefix_drift', 0)} renamed, "
                    f"{c.get('shape_mismatch', 0)} shape mismatch, {c.get('missing', 0)} missing, "
                    f"{c.get('orphan', 0)} orphan key(s).",
            suggestion="Open the Remap Workbench for a generated remap_state_dict() helper."))
    if rm.transform:
        diags.append(Diagnostic(id="", severity="info", category="weights", code="CHECKPOINT_PREFIX_DRIFT",
                                message=f"Checkpoint keys need a prefix fix: {rm.transform} (e.g. saved from "
                                        "DataParallel / torch.compile / a wrapper)."))
    recipe_frozen = set(ir.training_recipe.frozen_modules or [])
    for nid, w in updates.items():
        if w.checkpoint_drift_rel is not None and nid in recipe_frozen and w.checkpoint_drift_rel > 1e-7:
            diags.append(Diagnostic(id="", severity="warning", category="weights", code="FROZEN_LAYER_CHANGED",
                                    node_id=nid, message=f"{nid} is frozen in the training script but changed by "
                                                         f"{w.checkpoint_drift_rel:.2e} (relative) between checkpoints."))
    moving = [w.checkpoint_drift_rel for w in updates.values() if w.checkpoint_drift_rel]
    if moving:
        med = sorted(moving)[len(moving) // 2]
        for nid, w in updates.items():
            if w.checkpoint_drift_rel is not None and nid not in recipe_frozen and med > 0 and \
                    w.checkpoint_drift_rel < med * 1e-3:
                diags.append(Diagnostic(id="", severity="info", category="weights", code="STALLED_LAYER", node_id=nid,
                                        message=f"{nid} barely moved between checkpoints ({w.checkpoint_drift_rel:.1e} "
                                                f"vs median {med:.1e}): frozen by accident, or vanishing gradients?"))
    nodes = [n.model_copy(update={"tier3_weights": updates[n.id]}) if n.id in updates else n for n in ir.nodes]
    return _with(ir, nodes, diags, 3)


def _with(ir: ArchIR, nodes: list[Node], diags: list[Diagnostic], tier: int) -> ArchIR:
    keep = [d for d in ir.diagnostics if d.category != ("weights" if tier == 3 else "profile")]
    n0 = len(keep)
    numbered = [d.model_copy(update={"id": f"diag_{n0 + i + 1:03d}"}) for i, d in enumerate(diags)]
    tiers = sorted({*ir.active_tiers, tier})
    return ir.model_copy(update={"nodes": nodes, "diagnostics": [*keep, *numbered], "active_tiers": tiers})


# ----------------------------------------------------------------------------- torch-free path
def header_shapes(path: Path) -> dict[str, list[int]] | None:
    """Keys/shapes of a .safetensors file without torch (None for other formats)."""
    if path.suffix.lower() != ".safetensors":
        return None
    from archlens.analyzers.tier1_ast.safetensors_header import read_header

    tensors, _meta = read_header(path)
    return {k: list(t.shape) for k, t in tensors.items()}


def ckpt_shapes(payload: dict[str, Any]) -> dict[str, list[int]]:
    return {k: list(v.get("shape") or []) for k, v in payload.get("tensors", {}).items()}

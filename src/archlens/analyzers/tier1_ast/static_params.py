"""Static parameter-count estimates for known torch layers (Tier 1; Tier 2 gives exact counts)."""

from __future__ import annotations

import math
from typing import Any

from archlens.analyzers.tier1_ast.module_graph import Inst

_PARAM_FREE = {"Activation", "Dropout", "Identity", "Reshape", "Upsample", "Pool", "Softmax"}


def _get(p: dict[str, Any], key: str, default: Any = None) -> Any:
    v = p.get(key)
    if v is None:
        return default
    return v.value if v.known else None


def _prod(x: Any) -> int | None:
    if isinstance(x, bool):
        return None
    if isinstance(x, int):
        return x
    if isinstance(x, list | tuple) and all(isinstance(i, int) for i in x):
        return math.prod(x)
    return None


def leaf_params(inst: Inst) -> int | None:
    if inst.layer is None:
        return None
    name = inst.label
    p = inst.params
    op = inst.layer.op_type
    if op in _PARAM_FREE and name != "PReLU":
        return 0
    try:
        if name == "Linear":
            i, o, b = _get(p, "in_features"), _get(p, "out_features"), _get(p, "bias", True)
            return i * o + (o if b else 0)
        if name.startswith("Conv"):
            i, o = _get(p, "in_channels"), _get(p, "out_channels")
            k, g, b = _get(p, "kernel_size"), _get(p, "groups", 1), _get(p, "bias", True)
            dims = int(name[-2]) if name[-2].isdigit() else 2
            kp = k**dims if isinstance(k, int) else _prod(k)
            if name.startswith("ConvTranspose"):
                return i * (o // g) * kp + (o if b else 0)
            return o * (i // g) * kp + (o if b else 0)
        if name in ("LayerNorm",):
            n = _prod(_get(p, "normalized_shape"))
            aff, b = _get(p, "elementwise_affine", True), _get(p, "bias", True)
            return (n * (2 if b else 1)) if aff else 0
        if name == "RMSNorm":
            n = _prod(_get(p, "normalized_shape"))
            return n if _get(p, "elementwise_affine", True) else 0
        if name == "GroupNorm":
            c = _get(p, "num_channels")
            return 2 * c if _get(p, "affine", True) else 0
        if op == "BatchNorm" or name.startswith("InstanceNorm"):
            n = _get(p, "num_features")
            default_aff = not name.startswith("InstanceNorm")
            return 2 * n if _get(p, "affine", default_aff) else 0
        if name == "Embedding":
            return _get(p, "num_embeddings") * _get(p, "embedding_dim")
        if name == "MultiheadAttention":
            e = _get(p, "embed_dim")
            b = _get(p, "bias", True)
            kd, vd = _get(p, "kdim") or e, _get(p, "vdim") or e
            w = e * e + kd * e + vd * e + e * e
            return w + (4 * e if b else 0)
        if name in ("TransformerEncoderLayer", "TransformerDecoderLayer"):
            d, ff = _get(p, "d_model"), _get(p, "dim_feedforward", 2048)
            b = _get(p, "bias", True)
            attn = 4 * d * d + (4 * d if b else 0)
            n_attn, n_norm = (2, 3) if name == "TransformerDecoderLayer" else (1, 2)
            ffn = d * ff + ff + ff * d + d if b else 2 * d * ff
            return n_attn * attn + ffn + n_norm * 2 * d
        if name in ("LSTM", "GRU", "RNN"):
            if _get(p, "proj_size", 0):
                return None  # projected LSTMs: leave to Tier 2
            i, h = _get(p, "input_size"), _get(p, "hidden_size")
            layers, b = _get(p, "num_layers", 1), _get(p, "bias", True)
            dirs = 2 if _get(p, "bidirectional", False) else 1
            g = {"LSTM": 4, "GRU": 3, "RNN": 1}[name]
            total = 0
            for layer in range(layers):
                x = i if layer == 0 else h * dirs
                total += dirs * (g * h * (x + h) + (2 * g * h if b else 0))
            return total
        if name == "PReLU":
            return _get(p, "num_parameters", 1)
    except TypeError:
        return None
    return None


def annotate(root: Inst) -> dict[str, int | None]:
    """Return per-instance param counts (one instance, children included)."""
    out: dict[str, int | None] = {}

    def visit(inst: Inst) -> int | None:
        if inst.layer is not None and inst.kind == "module" and not inst.children:
            n = leaf_params(inst)
        elif inst.opaque:
            n = None
        else:
            n = 0
            for c in inst.children.values():
                cn = visit(c)
                mult = max(1, c.repeat_count // max(1, inst.repeat_count)) if c.collapsed else 1
                n = None if n is None or cn is None else n + cn * mult
            for cnt in inst.param_counts.values():
                n = None if n is None or cnt is None else n + cnt
        out[inst.id] = n
        return n

    visit(root)
    return out


def lower_bound(root: Inst) -> tuple[int, list[str]]:
    """Sum of every statically known count, plus the ids whose size needs Tier 2."""
    missing: list[str] = []

    def visit(inst: Inst) -> int:
        if inst.layer is not None and inst.kind == "module" and not inst.children:
            n = leaf_params(inst)
            if n is None:
                missing.append(inst.id)
            return n or 0
        if inst.opaque:
            missing.append(inst.id)
            return 0
        total = 0
        for c in inst.children.values():
            mult = max(1, c.repeat_count // max(1, inst.repeat_count)) if c.collapsed else 1
            total += visit(c) * mult
        for attr, cnt in inst.param_counts.items():
            if cnt is None:
                missing.append(inst.child_id(attr))
            total += cnt or 0
        return total

    return visit(root), missing

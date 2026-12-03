"""Static parameter-count estimates for known layers (Tier 1; Tier 2 gives exact counts).

PyTorch layers state their input size; Keras and Flax layers infer it, so their counts use the
input width found while tracing the forward pass (``Inst.in_width``). Each framework's own
convention is followed: Keras counts BatchNorm moving statistics (as ``model.count_params()``
does) and uses a single recurrent bias; Flax counts the ``params`` collection only.
"""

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
    if inst.framework != "torch":
        if inst.lazy_unused:
            return 0
        try:
            return _framework_leaf_params(inst)
        except TypeError:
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


_FREE = _PARAM_FREE | {"Pad", "Add", "Sub", "Mul", "Concat", "MatMul", "Container"}


def _kernel(k: Any, dims: int) -> int | None:
    if isinstance(k, int) and not isinstance(k, bool):
        return k**dims
    return _prod(k)


def _conv_dims(label: str, default: int = 2) -> int:
    for d in (1, 2, 3):
        if f"{d}D" in label:
            return d
    return default


def _framework_leaf_params(inst: Inst) -> int | None:
    name, p, op, fw = inst.label, inst.params, inst.layer.op_type, inst.framework  # type: ignore[union-attr]
    w = inst.in_width
    if op in _FREE and name not in ("PReLU",):
        return 0
    if op == "Function" or op == "External" or name in ("PReLU", "Normalization", "Bidirectional", "RNN"):
        return None
    if fw == "keras":
        bias = _get(p, "use_bias", True)
        if name in ("Dense",):
            u = _get(p, "units")
            return w * u + (u if bias else 0)
        if name == "Embedding":
            return _get(p, "input_dim") * _get(p, "output_dim")
        if name.startswith(("Conv", "Convolution")) and "Transpose" not in name:
            f, g = _get(p, "filters"), _get(p, "groups", 1)
            return _kernel(_get(p, "kernel_size"), _conv_dims(name)) * (w // g) * f + (f if bias else 0)
        if "Transpose" in name:
            f = _get(p, "filters")
            return _kernel(_get(p, "kernel_size"), _conv_dims(name)) * w * f + (f if bias else 0)
        if name.startswith("DepthwiseConv"):
            dm = _get(p, "depth_multiplier", 1)
            return _kernel(_get(p, "kernel_size"), _conv_dims(name)) * w * dm + (w * dm if bias else 0)
        if name.startswith("SeparableConv"):
            f, dm = _get(p, "filters"), _get(p, "depth_multiplier", 1)
            return _kernel(_get(p, "kernel_size"), _conv_dims(name)) * w * dm + w * dm * f + (f if bias else 0)
        if name in ("LayerNormalization", "GroupNormalization"):
            return w * ((1 if _get(p, "center", True) else 0) + (1 if _get(p, "scale", True) else 0))
        if name == "RMSNormalization":
            return w
        if name == "UnitNormalization":
            return 0
        if name == "BatchNormalization":
            return w * (2 + (1 if _get(p, "center", True) else 0) + (1 if _get(p, "scale", True) else 0))
        if name == "MultiHeadAttention":
            h, kd = _get(p, "num_heads"), _get(p, "key_dim")
            vd = _get(p, "value_dim") or kd
            out = _get(p, "output_shape") or w
            qk = 2 * (w * h * kd + (h * kd if bias else 0))
            return qk + w * h * vd + (h * vd if bias else 0) + h * vd * out + (out if bias else 0)
        if name in ("LSTM", "GRU", "SimpleRNN"):
            u = _get(p, "units")
            if name == "GRU":  # reset_after=True (the default) keeps two bias vectors
                return 3 * (w * u + u * u + 2 * u)
            g = 4 if name == "LSTM" else 1
            return g * (w * u + u * u + u)
        return None
    # ---- Flax (linen infers input sizes; nnx states them like torch)
    if fw == "nnx":
        w = _get(p, "in_features") or _get(p, "num_features") or w
    bias = _get(p, "use_bias", True)
    if name in ("Dense", "Linear"):
        o = _get(p, "features") if fw == "flax" else _get(p, "out_features")
        return w * o + (o if bias else 0)
    if name == "Embed":
        return _get(p, "num_embeddings") * _get(p, "features")
    if name in ("Conv", "ConvTranspose"):
        o = _get(p, "features") if fw == "flax" else _get(p, "out_features")
        g = _get(p, "feature_group_count", 1)
        k = _prod(_get(p, "kernel_size"))
        return k * (w // g) * o + (o if bias else 0)
    if name in ("LayerNorm", "GroupNorm", "BatchNorm"):
        return w * ((1 if _get(p, "use_bias", True) else 0) + (1 if _get(p, "use_scale", True) else 0))
    if name == "RMSNorm":
        return w if _get(p, "use_scale", True) else 0
    if name in ("MultiHeadDotProductAttention", "MultiHeadAttention", "SelfAttention"):
        qkv = _get(p, "qkv_features") or w
        out = _get(p, "out_features") or w
        return 3 * (w * qkv + (qkv if bias else 0)) + qkv * out + (out if bias else 0)
    if name in ("LSTMCell", "OptimizedLSTMCell", "GRUCell", "SimpleCell"):
        h = _get(p, "features") or _get(p, "hidden_features")
        if name == "GRUCell":
            return 3 * (w * h + h) + 3 * h * h + h
        g = 4 if "LSTM" in name else 1
        return g * (w * h + h * h + h)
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
            if inst.unresolved:
                n = None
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
        if inst.unresolved:
            missing.append(inst.id)
        return total

    return visit(root), missing

"""Edit-page component palette (single source of truth for the frontend).

* ``primitives``: built-in ``torch.nn`` layers that take one tensor and return one tensor.
* ``templates``: generated building blocks (``editor/blocks.py``): attention, transformer, CNN,
  recurrent, graph, MLP, positional... each spliced in as a managed class in your file.
* ``routing``: wiring helpers (residual add, flatten, reshape).
* ``repo``: your own ``nn.Module`` classes.

Every item has a ``group`` (palette section). Layers that do not fit the one-tensor contract
(``nn.LSTM`` returns a tuple, ``nn.MultiheadAttention`` needs q/k/v, GNN layers need a graph) are
offered as wrapped blocks instead.
"""

from __future__ import annotations

from typing import Any

from archlens.editor.managed_synth import TEMPLATE_PREFIX, TEMPLATES
from archlens.ir.schema import ArchIR


def _p(type_: str, group: str, params: dict[str, Any], dim_in: str | None = None, dim_out: str | None = None,
       layout: str = "last", label: str | None = None, hint: str = "") -> dict[str, Any]:
    return {"type": f"torch.nn.{type_}", "label": label or type_, "group": group, "params": params,
            "dim_in": dim_in, "dim_out": dim_out, "layout": layout, "hint": hint}


_CONV = {"in_channels": None, "out_channels": None, "kernel_size": 3, "padding": 1}
_CONVT = {"in_channels": None, "out_channels": None, "kernel_size": 2, "stride": 2}
LIN, CONV, NORM, ACT, POOL, REG, EMB, TRF = ("Linear", "Convolution", "Normalization", "Activation",
                                             "Pooling & reshape", "Regularization", "Embedding & position",
                                             "Transformer")

PRIMITIVES = [
    # linear
    _p("Linear", LIN, {"in_features": None, "out_features": None, "bias": True}, "in_features", "out_features"),
    _p("Identity", LIN, {}, hint="pass-through (placeholder)"),
    # convolution
    _p("Conv1d", CONV, dict(_CONV), "in_channels", "out_channels", "chan", hint="(B, C, L) sequences / audio"),
    _p("Conv2d", CONV, dict(_CONV), "in_channels", "out_channels", "chan", hint="(B, C, H, W) images"),
    _p("Conv3d", CONV, dict(_CONV), "in_channels", "out_channels", "chan", hint="(B, C, D, H, W) video / volumes"),
    _p("ConvTranspose1d", CONV, dict(_CONVT), "in_channels", "out_channels", "chan", hint="learned 1-D upsampling"),
    _p("ConvTranspose2d", CONV, dict(_CONVT), "in_channels", "out_channels", "chan", hint="learned 2-D upsampling"),
    _p("ConvTranspose3d", CONV, dict(_CONVT), "in_channels", "out_channels", "chan", hint="learned 3-D upsampling"),
    # normalisation
    _p("LayerNorm", NORM, {"normalized_shape": None}, "normalized_shape", "normalized_shape"),
    _p("RMSNorm", NORM, {"normalized_shape": None}, "normalized_shape", "normalized_shape"),
    _p("BatchNorm1d", NORM, {"num_features": None}, "num_features", "num_features", "chan"),
    _p("BatchNorm2d", NORM, {"num_features": None}, "num_features", "num_features", "chan"),
    _p("BatchNorm3d", NORM, {"num_features": None}, "num_features", "num_features", "chan"),
    _p("GroupNorm", NORM, {"num_groups": 8, "num_channels": None}, "num_channels", "num_channels", "chan"),
    _p("InstanceNorm1d", NORM, {"num_features": None, "affine": True}, "num_features", "num_features", "chan"),
    _p("InstanceNorm2d", NORM, {"num_features": None, "affine": True}, "num_features", "num_features", "chan",
       hint="style transfer / GAN generators"),
    # activations
    *[_p(a, ACT, {}) for a in ("ReLU", "GELU", "SiLU", "Tanh", "Sigmoid", "Mish", "ELU", "SELU", "Softplus",
                                "Hardswish", "ReLU6")],
    _p("LeakyReLU", ACT, {"negative_slope": 0.01}),
    _p("PReLU", ACT, {}, hint="learned negative slope"),
    _p("Softmax", ACT, {"dim": -1}, hint="probabilities over the last axis"),
    _p("LogSoftmax", ACT, {"dim": -1}),
    # pooling & reshape
    _p("MaxPool1d", POOL, {"kernel_size": 2}, layout="chan"),
    _p("MaxPool2d", POOL, {"kernel_size": 2}, layout="chan"),
    _p("AvgPool1d", POOL, {"kernel_size": 2}, layout="chan"),
    _p("AvgPool2d", POOL, {"kernel_size": 2}, layout="chan"),
    _p("AdaptiveAvgPool1d", POOL, {"output_size": 1}, layout="chan"),
    _p("AdaptiveAvgPool2d", POOL, {"output_size": 1}, layout="chan", hint="global average pool"),
    _p("AdaptiveMaxPool2d", POOL, {"output_size": 1}, layout="chan"),
    _p("Upsample", POOL, {"scale_factor": 2, "mode": "nearest"}, layout="chan", hint="fixed (non-learned) upsampling"),
    _p("PixelShuffle", POOL, {"upscale_factor": 2}, layout="chan", hint="(C·r², H, W) -> (C, H·r, W·r)"),
    _p("PixelUnshuffle", POOL, {"downscale_factor": 2}, layout="chan"),
    # regularisation
    _p("Dropout", REG, {"p": 0.1}),
    _p("Dropout2d", REG, {"p": 0.1}, layout="chan", hint="drops whole channels"),
    _p("AlphaDropout", REG, {"p": 0.1}, hint="for SELU networks"),
    # embedding
    _p("Embedding", EMB, {"num_embeddings": None, "embedding_dim": None}, None, "embedding_dim",
       hint="token ids (B, T) -> vectors (B, T, dim)"),
    # transformer (built-in)
    _p("TransformerEncoderLayer", TRF, {"d_model": None, "nhead": 8, "batch_first": True}, "d_model", "d_model",
       label="TransformerEncoderLayer", hint="PyTorch's built-in encoder layer (batch_first)"),
]

# palette entry -> (template, label, param overrides, hint); one template can back several entries
BLOCKS: list[tuple[str, str, dict[str, Any], str]] = [
    ("SelfAttention", "Single-head attention", {"num_heads": 1}, "one head: softmax(QKᵀ/√d)V"),
    ("SelfAttention", "Multi-head attention", {"num_heads": 8}, "self-attention with num_heads heads"),
    ("SelfAttention", "Masked (causal) attention", {"num_heads": 8, "causal": True},
     "each token only attends to earlier ones (GPT-style); forward(x, mask) also takes a custom mask"),
    ("LinearAttention", "Linear attention", {}, "O(T) memory: long sequences"),
    ("AttentionPool", "Attention pooling", {}, "(B, T, dim) -> (B, dim) with a learned query"),
    ("TransformerBlock", "Transformer encoder block", {}, "pre-norm: x + Attn(LN x); x + MLP(LN x)"),
    ("TransformerBlock", "Causal transformer block (GPT)", {"causal": True}, "decoder-only block with causal mask"),
    ("PreNormTransformer", "Transformer block (nn.MultiheadAttention)", {}, "pre-norm block built on PyTorch's MHA"),
    ("MLP", "MLP", {}, "Linear -> GELU -> Linear, same width"),
    ("ResidualBlock", "Residual MLP", {}, "x + MLP(LN x)"),
    ("SwiGLUMLP", "SwiGLU MLP", {}, "LLaMA-style gated feed-forward"),
    ("GEGLU", "GEGLU MLP", {}, "GELU-gated feed-forward"),
    ("MixtureOfExperts", "Mixture of Experts (top-k)", {}, "token router over num_experts MLPs"),
    ("ConvNormAct", "Conv-BN-Act", {}, "Conv2d -> BatchNorm2d -> SiLU (can change channels)"),
    ("ResNetBasicBlock", "ResNet basic block", {}, "two 3x3 convs + identity shortcut"),
    ("ResNetBottleneck", "ResNet bottleneck", {}, "1x1 -> 3x3 -> 1x1 + shortcut"),
    ("DepthwiseSeparableConv", "Depthwise-separable conv", {}, "MobileNet-style cheap conv"),
    ("MBConv", "MBConv (inverted residual)", {}, "MobileNetV2 / EfficientNet block"),
    ("ConvNeXtBlock", "ConvNeXt block", {}, "7x7 depthwise conv + LN + MLP"),
    ("SEBlock", "Squeeze-and-Excitation", {}, "channel attention gate"),
    ("LSTMBlock", "LSTM", {}, "(B, T, dim) -> (B, T, dim); set bidirectional / num_layers"),
    ("GRUBlock", "GRU", {}, "(B, T, dim) -> (B, T, dim)"),
    ("RNNBlock", "Vanilla RNN", {}, "(B, T, dim) -> (B, T, dim), tanh cell"),
    ("LSTMBlock", "Bidirectional LSTM", {"bidirectional": True}, "both directions, projected back to dim"),
    ("GCNLayer", "GCN layer", {}, "nodes (B, N, dim); forward(x, adj) or a k-NN graph from features"),
    ("GATLayer", "GAT layer", {}, "graph attention over neighbours"),
    ("GraphSAGELayer", "GraphSAGE layer", {}, "mean-aggregator message passing"),
    ("EdgeConv", "EdgeConv (DGCNN)", {}, "dynamic k-NN graph, point clouds"),
    ("SinusoidalPositionalEncoding", "Sinusoidal positions", {}, "x + fixed sin/cos code (no params)"),
    ("LearnedPositionalEmbedding", "Learned positions", {}, "x + trainable position table"),
    ("DropPath", "DropPath (stochastic depth)", {}, "drop a residual branch per sample"),
]

ROUTING = [
    {**_p("Flatten", POOL, {"start_dim": 1}), "routing": "flatten"},
    {**_p("Unflatten", POOL, {"dim": 1, "unflattened_size": None}, label="Reshape"), "routing": "reshape"},
    {"type": "residual", "label": "Residual Add", "group": "Wiring", "params": {}, "routing": "residual",
     "hint": "drop onto an edge together with a block: wraps it as x + f(x)"},
    {"type": "concat", "label": "Concat", "group": "Wiring", "params": {}, "routing": "concat", "disabled": True,
     "hint": "multi-input wiring needs managed-region graph synthesis (planned)"},
]


# input a block expects: (tensor rank, how to say it); None = any shape
_EXPECT_BY_GROUP = {"Attention": (3, "tokens (B, T, dim)"), "Transformer": (3, "tokens (B, T, dim)"),
                    "Recurrent": (3, "a sequence (B, T, dim)"), "Graph": (3, "node features (B, N, dim)"),
                    "Convolution": (4, "an image-like map (B, C, H, W)"),
                    "Embedding & position": (3, "tokens (B, T, dim)")}
_EXPECT_BY_SUFFIX = {"1d": (3, "(B, C, L)"), "2d": (4, "(B, C, H, W)"), "3d": (5, "(B, C, D, H, W)")}


def _expects(item: dict[str, Any]) -> dict[str, Any] | None:
    if item["type"].startswith(TEMPLATE_PREFIX):
        e = _EXPECT_BY_GROUP.get(item["group"])
    else:
        name = item["type"].rsplit(".", 1)[-1]
        e = _EXPECT_BY_SUFFIX.get(name[-2:].lower()) if item.get("layout") == "chan" else None
        if name == "TransformerEncoderLayer":
            e = (3, "tokens (B, T, d_model)")
    return {"rank": e[0], "desc": e[1]} if e else None


def _template_items() -> list[dict[str, Any]]:
    out = []
    for name, label, over, hint in BLOCKS:
        t = TEMPLATES[name]
        params = {**t.params, **over}  # every constructor argument, editable in the insert dialog
        out.append({"type": TEMPLATE_PREFIX + name, "label": label, "group": t.group, "params": params,
                    "dim_in": t.dim_in, "dim_out": t.dim_out, "layout": "chan" if t.layout == "channels" else "last",
                    "hint": hint or t.description})
    return out


def palette(ir: ArchIR | None) -> dict[str, Any]:
    repo = []
    if ir is not None:
        model_cls = ir.model_meta.class_name if ir.model_meta else None
        for rm in ir.repo_modules:
            if rm.name == model_cls:
                continue
            repo.append({"type": rm.class_ref, "label": rm.name, "group": rm.file, "params": {p: None for p in rm.init_params},
                         "dim_in": None, "dim_out": None, "layout": "last", "hint": f"{rm.file}:{rm.line_span[0]}"})
    prims = [{**it, "expects": _expects(it)} for it in PRIMITIVES]
    blocks = [{**it, "expects": _expects(it)} for it in _template_items()]
    return {"primitives": prims, "templates": blocks, "routing": ROUTING, "repo": repo}

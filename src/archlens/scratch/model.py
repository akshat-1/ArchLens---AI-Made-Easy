"""Start-from-scratch builder: a framework-neutral model design, its block catalog, and the
shape engine that checks a design and predicts every intermediate shape and parameter count.

A design is an input plus an ordered stack of blocks. Any block may be wrapped as a residual
(``x + f(x)``) or repeated ``×N``. Shapes are *logical* and layout-free:

=========  =================  ======================================================
kind       dims               PyTorch / TensorFlow + JAX tensor layout (batch first)
=========  =================  ======================================================
image      (c, h, w)          (B, C, H, W)  /  (B, H, W, C)
seq        (t, d)             (B, T, D)     /  (B, T, D)
tokens     (t,)               (B, T) int    /  (B, T) int
vec        (d,)               (B, D)        /  (B, D)
nodes      (n, d)             (B, N, D) + adjacency (B, N, N)
=========  =================  ======================================================

Code generators (``gen_torch``, ``gen_tf``, ``gen_jax``) turn a checked design into source code.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

Framework = Literal["pytorch", "tensorflow", "jax"]
FRAMEWORKS: dict[str, dict[str, Any]] = {
    "pytorch": {"label": "PyTorch", "file": "model.py", "analyzable": True,
                "note": "Full ArchLens support after saving: graph, Tier 2 shapes, profiling, Edit page."},
    "tensorflow": {"label": "TensorFlow / Keras", "file": "model.py", "analyzable": True,
                   "note": "Generates a keras.Model subclass. After saving: graph, lints and Tier 2 shapes "
                           "(profiling and the Edit page are PyTorch-only for now)."},
    "jax": {"label": "JAX / Flax", "file": "model.py", "analyzable": True,
            "note": "Generates a flax.linen Module. After saving: graph, lints and Tier 2 shapes "
                    "(profiling and the Edit page are PyTorch-only for now)."},
}
Kind = Literal["image", "seq", "tokens", "vec", "nodes"]
KIND_LABEL = {"image": "an image (channels × height × width)", "seq": "a sequence (T, D)", "tokens": "token ids (T)",
              "vec": "a vector (D)", "nodes": "node features (N, D)"}


# ----------------------------------------------------------------------------- design schema
class InputSpec(BaseModel):
    kind: Kind = "image"
    dims: list[int] = Field(default_factory=lambda: [3, 32, 32])  # logical dims, see module docstring
    vocab_size: int | None = None  # tokens only

    @field_validator("dims")
    @classmethod
    def _positive(cls, v: list[int]) -> list[int]:
        if not v or any(int(x) <= 0 for x in v):
            raise ValueError("input sizes must be positive integers")
        return [int(x) for x in v]


class LayerSpec(BaseModel):
    id: str
    type: str
    params: dict[str, Any] = Field(default_factory=dict)
    residual: bool = False
    repeat: int = Field(1, ge=1, le=256)
    name: str | None = None  # attribute name in the generated code (auto when empty)


class ModelSpec(BaseModel):
    format: Literal["archlens-scratch"] = "archlens-scratch"
    version: int = 1
    name: str = Field("MyModel", min_length=1, max_length=64)
    framework: Framework = "pytorch"
    input: InputSpec = Field(default_factory=InputSpec)
    layers: list[LayerSpec] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def _identifier(cls, v: str) -> str:
        v = re.sub(r"\W", "", v.strip().replace(" ", "_"))
        if not v or v[0].isdigit():
            v = "Model" + v
        return v[0].upper() + v[1:]


# ----------------------------------------------------------------------------- catalog
@dataclass(frozen=True)
class Param:
    name: str
    kind: str  # int | float | bool | choice
    default: Any
    choices: tuple[str, ...] = ()
    min: float | None = None
    help: str = ""


@dataclass(frozen=True)
class Block:
    type: str
    label: str
    group: str
    params: tuple[Param, ...]
    accepts: tuple[str, ...]  # input kinds
    help: str = ""
    frameworks: tuple[str, ...] = ("pytorch", "tensorflow", "jax")
    template: str | None = None  # PyTorch library block (archlens.editor.blocks / managed_synth)


def P(name: str, kind: str, default: Any, *choices: str, min: float | None = None, help: str = "") -> Param:  # noqa: A002
    return Param(name, kind, default, tuple(choices), min, help)


FLOAT_KINDS = ("image", "seq", "vec", "nodes")
_ACTS = ("relu", "gelu", "silu", "tanh", "sigmoid", "leaky_relu", "elu", "softmax")

BLOCKS: dict[str, Block] = {b.type: b for b in [
    # core
    Block("Dense", "Dense / Linear", "Core", (P("units", "int", 128, min=1), P("bias", "bool", True)),
          ("seq", "vec", "nodes"), "fully connected layer on the last axis"),
    Block("Activation", "Activation", "Core", (P("fn", "choice", "relu", *_ACTS),), FLOAT_KINDS),
    Block("Dropout", "Dropout", "Core", (P("rate", "float", 0.1, min=0.0),), FLOAT_KINDS),
    Block("Flatten", "Flatten", "Core", (), ("image", "seq"), "everything but the batch into one vector"),
    # normalisation
    Block("BatchNorm", "BatchNorm", "Normalization", (), ("image", "seq", "vec"), "normalizes channels / features"),
    Block("LayerNorm", "LayerNorm", "Normalization", (), ("seq", "vec", "nodes"), "normalizes the last axis"),
    # convolution
    Block("Conv2D", "Conv2D", "Convolution", (P("filters", "int", 32, min=1), P("kernel", "int", 3, min=1),
          P("stride", "int", 1, min=1), P("padding", "choice", "same", "same", "valid")), ("image",)),
    Block("Conv1D", "Conv1D", "Convolution", (P("filters", "int", 64, min=1), P("kernel", "int", 3, min=1),
          P("stride", "int", 1, min=1), P("padding", "choice", "same", "same", "valid")), ("seq",),
          "temporal convolution along T"),
    Block("ConvTranspose2D", "ConvTranspose2D", "Convolution", (P("filters", "int", 32, min=1),
          P("kernel", "int", 2, min=1), P("stride", "int", 2, min=1)), ("image",), "learned upsampling"),
    Block("MaxPool2D", "MaxPool2D", "Pooling", (P("pool", "int", 2, min=1),), ("image",)),
    Block("AvgPool2D", "AvgPool2D", "Pooling", (P("pool", "int", 2, min=1),), ("image",)),
    Block("MaxPool1D", "MaxPool1D", "Pooling", (P("pool", "int", 2, min=1),), ("seq",)),
    Block("GlobalAvgPool", "Global average pool", "Pooling", (), ("image", "seq", "nodes"),
          "average over space / time / nodes -> vector"),
    Block("GlobalMaxPool", "Global max pool", "Pooling", (), ("image", "seq", "nodes")),
    Block("Upsample2D", "Upsample2D", "Pooling", (P("scale", "int", 2, min=1),), ("image",), "nearest-neighbour"),
    # sequence
    Block("Embedding", "Embedding", "Sequence", (P("dim", "int", 128, min=1),), ("tokens",),
          "token ids -> vectors (vocabulary size comes from the input)"),
    Block("PositionalEmbedding", "Positional encoding", "Sequence",
          (P("mode", "choice", "learned", "learned", "sinusoidal"), P("max_len", "int", 512, min=1)), ("seq",)),
    Block("LSTM", "LSTM", "Recurrent", (P("units", "int", 128, min=1), P("bidirectional", "bool", False),
          P("return_sequences", "bool", True, help="off: keep only the last step")), ("seq",)),
    Block("GRU", "GRU", "Recurrent", (P("units", "int", 128, min=1), P("bidirectional", "bool", False),
          P("return_sequences", "bool", True)), ("seq",)),
    Block("SimpleRNN", "Simple RNN", "Recurrent", (P("units", "int", 128, min=1), P("bidirectional", "bool", False),
          P("return_sequences", "bool", True)), ("seq",)),
    Block("SelfAttention", "Self-attention", "Attention", (P("heads", "int", 8, min=1),
          P("causal", "bool", False, help="mask future positions (decoder / GPT)"), P("dropout", "float", 0.0, min=0.0)),
          ("seq",), "multi-head; heads=1 is single-head attention"),
    Block("TransformerBlock", "Transformer block", "Attention", (P("heads", "int", 8, min=1),
          P("mlp_ratio", "int", 4, min=1), P("causal", "bool", False), P("dropout", "float", 0.0, min=0.0)),
          ("seq",), "pre-norm: x + Attn(LN x); x + MLP(LN x)"),
    # graph
    Block("GraphConv", "Graph convolution (GCN)", "Graph", (P("units", "int", 64, min=1),), ("nodes",),
          "Kipf & Welling: D^-½(A+I)D^-½ X W, uses the adjacency input"),
    Block("GraphSAGE", "GraphSAGE", "Graph", (P("units", "int", 64, min=1),), ("nodes",),
          "self + mean of neighbours"),
]}

# PyTorch-only blocks re-used from the Edit page's tested library. All keep their input shape except
# AttentionPool (sequence -> vector) and ConvNormAct (new channel count, optional stride).
_LIB_SKIP = {"SelfAttention", "TransformerBlock", "SinusoidalPositionalEncoding", "LearnedPositionalEmbedding"}
_LIB_REQUIRED = {"hidden": 256, "out_channels": 64}
_LIB_HELP = {"hidden": "hidden width", "out_channels": "output channels", "k": "neighbours when no adjacency is given",
             "num_layers": "stacked layers", "reduction": "channel squeeze factor", "expand": "expansion ratio",
             "p": "drop probability for the whole residual branch"}


def _lib_accepts(group: str, layout: str, name: str) -> tuple[str, ...]:
    if layout == "channels":
        return ("image",)
    if group == "Graph":
        return ("nodes",)
    if group in ("Attention", "Transformer", "Recurrent"):
        return ("seq",)
    if name == "DropPath":
        return FLOAT_KINDS
    return ("seq", "vec", "nodes")


def _library() -> list[Block]:
    from archlens.editor.managed_synth import TEMPLATES

    out = []
    for name, t in TEMPLATES.items():
        if name in _LIB_SKIP:
            continue
        params = []
        for pname, default in t.params.items():
            if pname == t.dim_in:
                continue
            d = _LIB_REQUIRED.get(pname, default)
            kind = "bool" if isinstance(d, bool) else "float" if isinstance(d, float) else "int"
            params.append(P(pname, kind, d, min=0.0 if kind == "float" else (None if kind == "bool" else 1),
                            help=_LIB_HELP.get(pname, "")))
        out.append(Block(name, t.title, f"Blocks · {t.group}", tuple(params),
                         _lib_accepts(t.group, t.layout, name), t.description, ("pytorch",), name))
    return out


BLOCKS.update({b.type: b for b in _library()})


def _lib_args(block: Block, p: dict[str, Any], x: Shape) -> dict[str, Any]:
    from archlens.editor.managed_synth import TEMPLATES

    t = TEMPLATES[block.template or block.type]
    args = {t.dim_in: x.feat} if t.dim_in else {}
    return {**args, **p}


_LIB_PARAMS: dict[tuple[str, tuple[tuple[str, Any], ...]], int | None] = {}


def lib_param_count(name: str, args: dict[str, Any]) -> int | None:
    """Exact parameter count of a library block, read statically by ArchLens's own Tier 1 analyzer."""
    key = (name, tuple(sorted(args.items())))
    if key not in _LIB_PARAMS:
        import tempfile
        from pathlib import Path

        from archlens.analyzers.tier1_ast.analyze import analyze_tier1
        from archlens.editor.managed_synth import TEMPLATES, render_class

        call = ", ".join(f"{k}={v!r}" for k, v in args.items())
        src = ("import torch\nimport torch.nn as nn\n\n\n" + render_class(TEMPLATES[name], name, "nn")
               + f"\n\nclass Probe(nn.Module):\n    def __init__(self):\n        super().__init__()\n"
               f"        self.b = {name}({call})\n\n    def forward(self, x):\n        return self.b(x)\n")
        with tempfile.TemporaryDirectory(prefix="archlens-probe-") as d:
            (Path(d) / "probe.py").write_text(src, encoding="utf-8")
            meta = analyze_tier1(Path(d), "probe.py:Probe").ir.model_meta
        _LIB_PARAMS[key] = meta.total_params if meta else None
    return _LIB_PARAMS[key]


# ----------------------------------------------------------------------------- shapes
@dataclass(frozen=True)
class Shape:
    kind: str
    dims: tuple[int, ...]

    def show(self, framework: str = "pytorch") -> str:
        d = self.dims
        if self.kind == "image":
            c, h, w = d
            return f"({c}, {h}, {w})" if framework == "pytorch" else f"({h}, {w}, {c})"
        return "(" + ", ".join(str(x) for x in d) + (",)" if len(d) == 1 else ")")

    @property
    def feat(self) -> int:
        return self.dims[0] if self.kind == "image" else self.dims[-1]


class ShapeError(ValueError):
    pass


def _conv_len(n: int, k: int, s: int, padding: str) -> int:
    return math.ceil(n / s) if padding == "same" else (n - k) // s + 1


def params_of(spec_params: dict[str, Any], block: Block) -> dict[str, Any]:
    out = {p.name: spec_params.get(p.name, p.default) for p in block.params}
    for p in block.params:
        v = out[p.name]
        if p.kind == "int":
            try:
                v = int(v)
            except (TypeError, ValueError):
                raise ShapeError(f"{p.name} must be a whole number") from None
        elif p.kind == "float":
            try:
                v = float(v)
            except (TypeError, ValueError):
                raise ShapeError(f"{p.name} must be a number") from None
        elif p.kind == "bool":
            v = bool(v) if not isinstance(v, str) else v.lower() in ("1", "true", "yes")
        elif p.kind == "choice" and v not in p.choices:
            raise ShapeError(f"{p.name} must be one of {', '.join(p.choices)}")
        if p.min is not None and isinstance(v, int | float) and not isinstance(v, bool) and v < p.min:
            raise ShapeError(f"{p.name} must be ≥ {p.min:g}")
        out[p.name] = v
    return out


def apply(block: Block, p: dict[str, Any], x: Shape, inp: InputSpec) -> tuple[Shape, int]:
    """(output shape, parameter count) of one block application."""
    if x.kind not in block.accepts:
        need = " or ".join(KIND_LABEL[k] for k in block.accepts)
        raise ShapeError(f"{block.label} needs {need}; this point carries {KIND_LABEL[x.kind]}")
    t = block.type
    d = x.dims
    if t == "Dense":
        return Shape(x.kind, (*d[:-1], p["units"])), d[-1] * p["units"] + (p["units"] if p["bias"] else 0)
    if t in ("Activation", "Dropout"):
        if t == "Dropout" and p["rate"] >= 1:
            raise ShapeError("rate must be below 1")
        return x, 0
    if t == "Flatten":
        return Shape("vec", (math.prod(d),)), 0
    if t == "BatchNorm":
        return x, 2 * x.feat
    if t == "LayerNorm":
        return x, 2 * d[-1]
    if t in ("Conv2D", "Conv1D"):
        k, s, f = p["kernel"], p["stride"], p["filters"]
        if p["padding"] == "same" and k % 2 == 0:
            raise ShapeError("'same' padding needs an odd kernel size")
        if t == "Conv2D":
            c, h, w = d
            oh, ow = _conv_len(h, k, s, p["padding"]), _conv_len(w, k, s, p["padding"])
            if oh <= 0 or ow <= 0:
                raise ShapeError(f"the {h}×{w} map is smaller than the {k}×{k} kernel")
            return Shape("image", (f, oh, ow)), c * f * k * k + f
        tl, dd = d
        ot = _conv_len(tl, k, s, p["padding"])
        if ot <= 0:
            raise ShapeError(f"the sequence ({tl}) is shorter than the kernel ({k})")
        return Shape("seq", (ot, f)), dd * f * k + f
    if t == "ConvTranspose2D":
        c, h, w = d
        k, s, f = p["kernel"], p["stride"], p["filters"]
        return Shape("image", (f, (h - 1) * s + k, (w - 1) * s + k)), c * f * k * k + f
    if t in ("MaxPool2D", "AvgPool2D"):
        c, h, w = d
        q = p["pool"]
        if h < q or w < q:
            raise ShapeError(f"the {h}×{w} map is smaller than the {q}×{q} pool")
        return Shape("image", (c, h // q, w // q)), 0
    if t == "MaxPool1D":
        tl, dd = d
        if tl < p["pool"]:
            raise ShapeError(f"the sequence ({tl}) is shorter than the pool ({p['pool']})")
        return Shape("seq", (tl // p["pool"], dd)), 0
    if t in ("GlobalAvgPool", "GlobalMaxPool"):
        return Shape("vec", (x.feat,)), 0
    if t == "Upsample2D":
        c, h, w = d
        return Shape("image", (c, h * p["scale"], w * p["scale"])), 0
    if t == "Embedding":
        if not inp.vocab_size:
            raise ShapeError("set the vocabulary size on the input")
        return Shape("seq", (d[0], p["dim"])), inp.vocab_size * p["dim"]
    if t == "PositionalEmbedding":
        if d[0] > p["max_len"]:
            raise ShapeError(f"sequence length {d[0]} exceeds max_len {p['max_len']}")
        return x, (p["max_len"] * d[1] if p["mode"] == "learned" else 0)
    if t in ("LSTM", "GRU", "SimpleRNN"):
        u, dirs = p["units"], 2 if p["bidirectional"] else 1
        gates = {"LSTM": 4, "GRU": 3, "SimpleRNN": 1}[t]
        n = dirs * gates * (d[1] * u + u * u + 2 * u)  # PyTorch counts two bias vectors
        out = (d[0], u * dirs) if p["return_sequences"] else (u * dirs,)
        return Shape("seq" if p["return_sequences"] else "vec", out), n
    if t in ("SelfAttention", "TransformerBlock"):
        dm, h = d[1], p["heads"]
        if dm % h:
            raise ShapeError(f"width {dm} is not divisible by {h} heads")
        attn = 4 * dm * dm + 4 * dm
        if t == "SelfAttention":
            return x, attn
        hid = p["mlp_ratio"] * dm
        return x, attn + 4 * dm + (dm * hid + hid) + (hid * dm + dm)
    if t == "GraphConv":
        return Shape("nodes", (d[0], p["units"])), d[1] * p["units"] + p["units"]
    if t == "GraphSAGE":
        return Shape("nodes", (d[0], p["units"])), 2 * d[1] * p["units"] + p["units"]
    if block.template:
        args = _lib_args(block, p, x)
        n = lib_param_count(block.template, args) or 0
        if t == "AttentionPool":
            if d[1] % p["num_heads"]:
                raise ShapeError(f"width {d[1]} is not divisible by {p['num_heads']} heads")
            return Shape("vec", (d[1],)), n
        if t == "ConvNormAct":
            c, h, w = d
            if p["kernel_size"] % 2 == 0:
                raise ShapeError("kernel_size must be odd (the block pads by kernel_size // 2)")
            s = p["stride"]
            return Shape("image", (p["out_channels"], math.ceil(h / s), math.ceil(w / s))), n
        for key in ("num_heads",):
            if key in p and d[-1] % p[key]:
                raise ShapeError(f"width {d[-1]} is not divisible by {p[key]} heads")
        if "top_k" in p and p["top_k"] > p.get("num_experts", p["top_k"]):
            raise ShapeError("top_k cannot exceed num_experts")
        return x, n
    raise ShapeError(f"unknown block {t}")


@dataclass
class LayerReport:
    id: str
    type: str
    label: str
    out: str | None = None
    out_kind: str | None = None
    params: int | None = None
    error: str | None = None
    attr: str = ""


@dataclass
class CheckResult:
    input_shape: str
    layers: list[LayerReport] = field(default_factory=list)
    output: str | None = None
    total_params: int | None = None
    ok: bool = True
    errors: list[str] = field(default_factory=list)


def input_shape(inp: InputSpec) -> Shape:
    want = {"image": 3, "seq": 2, "tokens": 1, "vec": 1, "nodes": 2}[inp.kind]
    if len(inp.dims) != want:
        raise ShapeError(f"{KIND_LABEL[inp.kind]} needs {want} size(s)")
    if inp.kind == "tokens" and not inp.vocab_size:
        raise ShapeError("token inputs need a vocabulary size")
    return Shape(inp.kind, tuple(inp.dims))


SHORT = {"Dense": "fc", "Activation": "act", "Dropout": "drop", "Flatten": "flatten", "BatchNorm": "bn",
         "LayerNorm": "ln", "Conv2D": "conv", "Conv1D": "conv1d_", "ConvTranspose2D": "deconv", "MaxPool2D": "pool",
         "AvgPool2D": "avgpool", "MaxPool1D": "pool1d_", "GlobalAvgPool": "gap", "GlobalMaxPool": "gmp",
         "Upsample2D": "up", "Embedding": "embed", "PositionalEmbedding": "pos", "LSTM": "lstm", "GRU": "gru",
         "SimpleRNN": "rnn", "SelfAttention": "attn", "TransformerBlock": "block", "GraphConv": "gcn",
         "GraphSAGE": "sage",
         # library blocks
         "ResidualBlock": "res", "PreNormTransformer": "block", "SwiGLUMLP": "swiglu", "ConvNormAct": "conv_bn",
         "SEBlock": "se", "LinearAttention": "attn", "AttentionPool": "attn_pool", "MLP": "mlp", "GEGLU": "geglu",
         "MixtureOfExperts": "moe", "ResNetBasicBlock": "res_block", "ResNetBottleneck": "bottleneck",
         "DepthwiseSeparableConv": "dwconv", "MBConv": "mbconv", "ConvNeXtBlock": "convnext", "LSTMBlock": "lstm",
         "GRUBlock": "gru", "RNNBlock": "rnn", "GCNLayer": "gcn", "GATLayer": "gat", "GraphSAGELayer": "sage",
         "EdgeConv": "edgeconv", "DropPath": "drop_path"}


def attr_names(spec: ModelSpec) -> dict[str, str]:
    """Stable, collision-free attribute names: conv2d_1, dense_2, transformer_block_1, ..."""
    used: set[str] = set()
    counts: dict[str, int] = {}
    out: dict[str, str] = {}
    for layer in spec.layers:
        if layer.name and layer.name.isidentifier() and layer.name not in used:
            base = layer.name
        else:
            stem = SHORT.get(layer.type) or re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", layer.type).lower() + "_"
            if layer.repeat > 1:
                stem = {"block": "blocks", "attn": "attn_layers", "fc": "fc_layers", "res_block": "res_blocks",
                        "convnext": "convnext_blocks", "mbconv": "mbconv_blocks"}.get(stem, stem + "_stack")
            counts[stem] = counts.get(stem, 0) + 1
            base = f"{stem}{counts[stem]}"
            while base in used:
                counts[stem] += 1
                base = f"{stem}{counts[stem]}"
        used.add(base)
        out[layer.id] = base
    return out


def check(spec: ModelSpec) -> tuple[CheckResult, list[tuple[LayerSpec, Block, dict[str, Any], Shape, Shape]]]:
    """Validate the design; returns the report and the resolved plan (layer, block, params, in, out)."""
    plan: list[tuple[LayerSpec, Block, dict[str, Any], Shape, Shape]] = []
    try:
        x = input_shape(spec.input)
    except ShapeError as e:
        return CheckResult("?", ok=False, errors=[f"input: {e}"]), plan
    res = CheckResult(x.show(spec.framework))
    names = attr_names(spec)
    total = 0
    broken = False
    for layer in spec.layers:
        block = BLOCKS.get(layer.type)
        rep = LayerReport(layer.id, layer.type, block.label if block else layer.type, attr=names[layer.id])
        res.layers.append(rep)
        if broken:
            rep.error = "not checked (an earlier block has an error)"
            continue
        try:
            if block is None:
                raise ShapeError(f"unknown block type {layer.type!r}")
            if spec.framework not in block.frameworks:
                raise ShapeError(f"{block.label} is not available for {FRAMEWORKS[spec.framework]['label']}")
            p = params_of(layer.params, block)
            y, n = apply(block, p, x, spec.input)
            if layer.residual and y != x:
                raise ShapeError(f"residual needs the same shape in and out, but {x.show(spec.framework)} -> "
                                 f"{y.show(spec.framework)}")
            if layer.repeat > 1 and y != x:
                raise ShapeError(f"repeat ×{layer.repeat} needs a shape-preserving block, but "
                                 f"{x.show(spec.framework)} -> {y.show(spec.framework)}")
        except ShapeError as e:
            rep.error = str(e)
            res.errors.append(f"{rep.label} ({names[layer.id]}): {e}")
            broken = True
            continue
        rep.out, rep.out_kind, rep.params = y.show(spec.framework), y.kind, n * layer.repeat
        total += n * layer.repeat
        plan.append((layer, block, p, x, y))
        x = y
    if spec.input.kind == "tokens" and spec.layers and not broken and spec.layers[0].type != "Embedding":
        res.errors.append("token ids must go through an Embedding block first")
        res.layers[0].error = res.layers[0].error or "token ids need an Embedding first"
        broken = True
    res.ok = not broken and not res.errors
    if res.ok:
        res.output, res.total_params = x.show(spec.framework), total
    return res, plan


# ----------------------------------------------------------------------------- starters
def _L(i: int, t: str, **params: Any) -> dict[str, Any]:
    extra = {k: params.pop(k) for k in ("residual", "repeat") if k in params}
    return {"id": f"l{i}", "type": t, "params": params, **extra}


STARTERS: dict[str, dict[str, Any]] = {
    "blank": {"label": "Blank", "help": "an empty stack: add blocks yourself",
              "input": {"kind": "image", "dims": [3, 32, 32]}, "layers": []},
    "mlp": {"label": "MLP classifier", "help": "tabular / flattened features -> classes",
            "input": {"kind": "vec", "dims": [784]},
            "layers": [_L(1, "Dense", units=256), _L(2, "Activation", fn="relu"), _L(3, "Dropout", rate=0.2),
                       _L(4, "Dense", units=128), _L(5, "Activation", fn="relu"), _L(6, "Dense", units=10)]},
    "cnn": {"label": "CNN image classifier", "help": "conv stages + global pooling (CIFAR-size images)",
            "input": {"kind": "image", "dims": [3, 32, 32]},
            "layers": [_L(1, "Conv2D", filters=32), _L(2, "BatchNorm"), _L(3, "Activation", fn="relu"),
                       _L(4, "MaxPool2D", pool=2), _L(5, "Conv2D", filters=64), _L(6, "BatchNorm"),
                       _L(7, "Activation", fn="relu"), _L(8, "MaxPool2D", pool=2), _L(9, "GlobalAvgPool"),
                       _L(10, "Dense", units=10)]},
    "transformer": {"label": "Transformer text classifier", "help": "BERT-style encoder over token ids",
                    "input": {"kind": "tokens", "dims": [128], "vocab_size": 10000},
                    "layers": [_L(1, "Embedding", dim=256), _L(2, "PositionalEmbedding", mode="learned", max_len=128),
                               _L(3, "TransformerBlock", heads=8, repeat=4), _L(4, "LayerNorm"),
                               _L(5, "GlobalAvgPool"), _L(6, "Dense", units=2)]},
    "gpt": {"label": "GPT-style decoder", "help": "causal transformer predicting the next token",
            "input": {"kind": "tokens", "dims": [256], "vocab_size": 8000},
            "layers": [_L(1, "Embedding", dim=384), _L(2, "PositionalEmbedding", mode="learned", max_len=256),
                       _L(3, "TransformerBlock", heads=6, causal=True, repeat=6), _L(4, "LayerNorm"),
                       _L(5, "Dense", units=8000, bias=False)]},
    "lstm": {"label": "LSTM sequence classifier", "help": "stacked (bi)LSTM over feature sequences",
             "input": {"kind": "seq", "dims": [50, 16]},
             "layers": [_L(1, "LSTM", units=64, bidirectional=True), _L(2, "LSTM", units=64, return_sequences=False),
                        _L(3, "Dropout", rate=0.2), _L(4, "Dense", units=5)]},
    "gcn": {"label": "GCN node classifier", "help": "two graph convolutions over a graph with adjacency",
            "input": {"kind": "nodes", "dims": [100, 32]},
            "layers": [_L(1, "GraphConv", units=64), _L(2, "Activation", fn="relu"), _L(3, "Dropout", rate=0.5),
                       _L(4, "GraphConv", units=7)]},
}


def starter(key: str, name: str, framework: str) -> ModelSpec:
    s = STARTERS.get(key, STARTERS["blank"])
    return ModelSpec.model_validate({"name": name, "framework": framework, "input": s["input"], "layers": s["layers"]})


def catalog(framework: str) -> dict[str, Any]:
    return {
        "frameworks": [{"id": k, **v} for k, v in FRAMEWORKS.items()],
        "kinds": [{"id": k, "label": v} for k, v in KIND_LABEL.items()],
        "blocks": [
            {"type": b.type, "label": b.label, "group": b.group, "help": b.help, "accepts": list(b.accepts),
             "params": [{"name": p.name, "kind": p.kind, "default": p.default, "choices": list(p.choices),
                         "min": p.min, "help": p.help} for p in b.params]}
            for b in BLOCKS.values() if framework in b.frameworks
        ],
        "starters": [{"id": k, "label": v["label"], "help": v["help"], "input": v["input"]} for k, v in STARTERS.items()],
    }

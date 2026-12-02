"""TensorFlow / Keras code generator for builder designs (channels-last, ``keras.Model`` subclass)."""

from __future__ import annotations

import textwrap
from typing import Any

from archlens.scratch.model import Block, ModelSpec, Shape, attr_names, check
from archlens.version import __version__

HELPERS: dict[str, str] = {
    "SelfAttention": '''
        class SelfAttention(keras.layers.Layer):
            """Multi-head self-attention over (B, T, D); causal=True masks future positions."""

            def __init__(self, dim, num_heads, causal=False, dropout=0.0, **kwargs):
                super().__init__(**kwargs)
                self.causal = causal
                self.mha = keras.layers.MultiHeadAttention(num_heads, key_dim=dim // num_heads, dropout=dropout)

            def call(self, x, training=False):
                return self.mha(x, x, use_causal_mask=self.causal, training=training)
        ''',
    "TransformerBlock": '''
        class TransformerBlock(keras.layers.Layer):
            """Pre-norm transformer block: x + Attn(LN x); x + MLP(LN x)."""

            def __init__(self, dim, num_heads, mlp_ratio=4, causal=False, dropout=0.0, **kwargs):
                super().__init__(**kwargs)
                self.causal = causal
                self.norm1 = keras.layers.LayerNormalization(epsilon=1e-5)
                self.attn = keras.layers.MultiHeadAttention(num_heads, key_dim=dim // num_heads, dropout=dropout)
                self.norm2 = keras.layers.LayerNormalization(epsilon=1e-5)
                self.fc1 = keras.layers.Dense(mlp_ratio * dim, activation="gelu")
                self.drop = keras.layers.Dropout(dropout)
                self.fc2 = keras.layers.Dense(dim)

            def call(self, x, training=False):
                h = self.norm1(x)
                x = x + self.attn(h, h, use_causal_mask=self.causal, training=training)
                return x + self.fc2(self.drop(self.fc1(self.norm2(x)), training=training))
        ''',
    "LearnedPositions": '''
        class LearnedPositions(keras.layers.Layer):
            """Adds a trainable position embedding to (B, T, D)."""

            def __init__(self, dim, max_len, **kwargs):
                super().__init__(**kwargs)
                self.pos = keras.layers.Embedding(max_len, dim)

            def call(self, x):
                return x + self.pos(tf.range(tf.shape(x)[1]))
        ''',
    "SinusoidalPositions": '''
        class SinusoidalPositions(keras.layers.Layer):
            """Adds the fixed sin/cos position code of Vaswani et al. to (B, T, D)."""

            def __init__(self, dim, **kwargs):
                super().__init__(**kwargs)
                self.dim = dim

            def call(self, x):
                t = tf.shape(x)[1]
                pos = tf.cast(tf.range(t), x.dtype)[:, None]
                i = tf.cast(tf.range(self.dim), x.dtype)[None, :]
                angle = pos / tf.pow(tf.cast(10000.0, x.dtype), 2.0 * tf.floor(i / 2.0) / self.dim)
                even = tf.equal(tf.range(self.dim) % 2, 0)[None, :]
                return x + tf.where(even, tf.sin(angle), tf.cos(angle))
        ''',
    "GraphConv": '''
        class GraphConv(keras.layers.Layer):
            """Graph convolution (Kipf & Welling): D^-1/2 (A + I) D^-1/2 X W."""

            def __init__(self, units, **kwargs):
                super().__init__(**kwargs)
                self.lin = keras.layers.Dense(units)

            def call(self, x, adj):
                a = adj + tf.eye(tf.shape(adj)[-1], dtype=adj.dtype)
                deg = tf.math.rsqrt(tf.maximum(tf.reduce_sum(a, -1), 1.0))
                return self.lin(tf.matmul(deg[..., :, None] * a * deg[..., None, :], x))
        ''',
    "GraphSAGE": '''
        class GraphSAGE(keras.layers.Layer):
            """GraphSAGE (mean aggregator): W_self x + W_neigh mean(neighbours)."""

            def __init__(self, units, **kwargs):
                super().__init__(**kwargs)
                self.lin_self = keras.layers.Dense(units)
                self.lin_neigh = keras.layers.Dense(units, use_bias=False)

            def call(self, x, adj):
                mean = tf.matmul(adj, x) / tf.maximum(tf.reduce_sum(adj, -1, keepdims=True), 1.0)
                return self.lin_self(x) + self.lin_neigh(mean)
        ''',
}
TRAINING = {"BatchNorm", "Dropout", "SelfAttention", "TransformerBlock"}


def _layer(block: Block, p: dict[str, Any], x: Shape, vocab: int | None, helpers: set[str]) -> str:
    t, d = block.type, x.dims
    L = "keras.layers."
    if t == "Dense":
        return f"{L}Dense({p['units']}{'' if p['bias'] else ', use_bias=False'})"
    if t == "Activation":
        return f'{L}Activation("{p["fn"]}")'
    if t == "Dropout":
        return f"{L}Dropout({p['rate']})"
    if t == "Flatten":
        return f"{L}Flatten()"
    if t == "BatchNorm":
        return f"{L}BatchNormalization()"
    if t == "LayerNorm":
        return f"{L}LayerNormalization(epsilon=1e-5)"
    if t in ("Conv2D", "Conv1D"):
        return f'{L}{t}({p["filters"]}, {p["kernel"]}, strides={p["stride"]}, padding="{p["padding"]}")'
    if t == "ConvTranspose2D":
        return f'{L}Conv2DTranspose({p["filters"]}, {p["kernel"]}, strides={p["stride"]}, padding="valid")'
    if t == "MaxPool2D":
        return f"{L}MaxPooling2D({p['pool']})"
    if t == "AvgPool2D":
        return f"{L}AveragePooling2D({p['pool']})"
    if t == "MaxPool1D":
        return f"{L}MaxPooling1D({p['pool']})"
    if t in ("GlobalAvgPool", "GlobalMaxPool"):
        kind = "Average" if "Avg" in t else "Max"
        return f"{L}Global{kind}Pooling{'2D' if x.kind == 'image' else '1D'}()"
    if t == "Upsample2D":
        return f"{L}UpSampling2D({p['scale']})"
    if t == "Embedding":
        return f"{L}Embedding({vocab}, {p['dim']})"
    if t == "PositionalEmbedding":
        if p["mode"] == "learned":
            helpers.add("LearnedPositions")
            return f"LearnedPositions({d[1]}, {p['max_len']})"
        helpers.add("SinusoidalPositions")
        return f"SinusoidalPositions({d[1]})"
    if t in ("LSTM", "GRU", "SimpleRNN"):
        core = f"{L}{t}({p['units']}, return_sequences={p['return_sequences']})"
        return f"{L}Bidirectional({core})" if p["bidirectional"] else core
    if t == "SelfAttention":
        helpers.add("SelfAttention")
        return f"SelfAttention({d[1]}, {p['heads']}, causal={p['causal']}, dropout={p['dropout']})"
    if t == "TransformerBlock":
        helpers.add("TransformerBlock")
        return (f"TransformerBlock({d[1]}, {p['heads']}, mlp_ratio={p['mlp_ratio']}, causal={p['causal']}, "
                f"dropout={p['dropout']})")
    if t in ("GraphConv", "GraphSAGE"):
        helpers.add(t)
        return f"{t}({p['units']})"
    raise AssertionError(t)


def _tf_shape(spec: ModelSpec) -> tuple[int, ...]:
    d = spec.input.dims
    return (d[1], d[2], d[0]) if spec.input.kind == "image" else tuple(d)  # channels last


def generate(spec: ModelSpec) -> str:
    res, plan = check(spec)
    if not res.ok:
        raise ValueError("; ".join(res.errors) or "the design has errors")
    names = attr_names(spec)
    helpers: set[str] = set()
    init: list[str] = []
    call: list[str] = []
    graph = spec.input.kind == "nodes"
    for layer, block, p, x, y in plan:
        attr = names[layer.id]
        expr = _layer(block, p, x, spec.input.vocab_size, helpers)
        args = "x, adj" if block.type in ("GraphConv", "GraphSAGE") else "x"
        if block.type in TRAINING:
            args += ", training=training"
        if layer.repeat > 1:
            init.append(f"self.{attr} = [{expr} for _ in range({layer.repeat})]")
            body = f"x + blk({args})" if layer.residual else f"blk({args})"
            call += [f"for blk in self.{attr}:", f"    x = {body}"]
        else:
            init.append(f"self.{attr} = {expr}")
            call.append(f"x = x + self.{attr}({args})" if layer.residual else f"x = self.{attr}({args})")
        call[-1] += f"  # -> {y.show('tensorflow')}"
    shape = ", ".join(str(v) for v in (2, *_tf_shape(spec)))
    if spec.input.kind == "tokens":
        example = [f"x = tf.random.uniform(({shape}), maxval={spec.input.vocab_size}, dtype=tf.int32)"]
    else:
        example = [f"x = tf.random.normal(({shape}))"]
    if graph:
        n = spec.input.dims[0]
        example.append(f"adj = tf.cast(tf.random.uniform((2, {n}, {n})) < 0.1, tf.float32)  # replace with your graph")
    in_desc = {"image": "(B, H, W, C) float", "seq": "(B, T, D) float", "tokens": "(B, T) int token ids",
               "vec": "(B, D) float", "nodes": "(x (B, N, D), adj (B, N, N))"}[spec.input.kind]
    out = [
        f'"""{spec.name}: generated by the ArchLens builder ({__version__}) for TensorFlow / Keras.',
        "",
        f"Input {in_desc}, sizes {_tf_shape(spec)}; output {res.output} per sample.",
        '"""',
        "",
        "import tensorflow as tf",
        "from tensorflow import keras",
        "",
    ]
    for h in sorted(helpers):
        out += ["", textwrap.dedent(HELPERS[h]).strip("\n"), ""]
    sig = "inputs, training=False" if graph else "x, training=False"
    out += ["", f"class {spec.name}(keras.Model):", "    def __init__(self, **kwargs):",
            "        super().__init__(**kwargs)"]
    out += [f"        {ln}" for ln in init]
    out += ["", f"    def call(self, {sig}):"]
    if graph:
        out.append("        x, adj = inputs")
    out += [f"        {ln}" for ln in call]
    out += ["        return x", "", "", 'if __name__ == "__main__":', f"    model = {spec.name}()"]
    out += [f"    {ln}" for ln in example]
    out += [f"    y = model({'(x, adj)' if graph else 'x'})",
            '    print("output:", tuple(y.shape), "| parameters:", model.count_params())']
    return "\n".join(out).replace("\n\n\n\n", "\n\n\n") + "\n"

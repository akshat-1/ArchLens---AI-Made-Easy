"""JAX / Flax (``flax.linen``) code generator for builder designs (channels-last, ``@nn.compact``)."""

from __future__ import annotations

import textwrap
from typing import Any

from archlens.scratch.model import Block, ModelSpec, Shape, attr_names, check
from archlens.version import __version__

HELPERS: dict[str, str] = {
    "Recurrent": '''
        class Recurrent(nn.Module):
            """LSTM / GRU / simple RNN over (B, T, D); every step, or only the last one."""

            cell: str
            units: int
            bidirectional: bool = False
            return_sequences: bool = True

            @nn.compact
            def __call__(self, x):
                make = {"LSTM": nn.OptimizedLSTMCell, "GRU": nn.GRUCell, "SimpleRNN": nn.SimpleCell}[self.cell]
                if self.bidirectional:
                    y = nn.Bidirectional(nn.RNN(make(self.units)), nn.RNN(make(self.units)))(x)
                else:
                    y = nn.RNN(make(self.units))(x)
                return y if self.return_sequences else y[:, -1]
        ''',
    "SelfAttention": '''
        class SelfAttention(nn.Module):
            """Multi-head self-attention over (B, T, D); causal=True masks future positions."""

            num_heads: int
            causal: bool = False
            dropout: float = 0.0

            @nn.compact
            def __call__(self, x, train: bool = False):
                mask = nn.make_causal_mask(jnp.ones(x.shape[:2])) if self.causal else None
                attn = nn.MultiHeadDotProductAttention(num_heads=self.num_heads, dropout_rate=self.dropout)
                return attn(x, x, mask=mask, deterministic=not train)
        ''',
    "TransformerBlock": '''
        class TransformerBlock(nn.Module):
            """Pre-norm transformer block: x + Attn(LN x); x + MLP(LN x)."""

            num_heads: int
            mlp_ratio: int = 4
            causal: bool = False
            dropout: float = 0.0

            @nn.compact
            def __call__(self, x, train: bool = False):
                d = x.shape[-1]
                mask = nn.make_causal_mask(jnp.ones(x.shape[:2])) if self.causal else None
                h = nn.LayerNorm(epsilon=1e-5)(x)
                x = x + nn.MultiHeadDotProductAttention(num_heads=self.num_heads, dropout_rate=self.dropout)(
                    h, h, mask=mask, deterministic=not train)
                h = nn.gelu(nn.Dense(self.mlp_ratio * d)(nn.LayerNorm(epsilon=1e-5)(x)))
                h = nn.Dropout(self.dropout, deterministic=not train)(h)
                return x + nn.Dense(d)(h)
        ''',
    "LearnedPositions": '''
        class LearnedPositions(nn.Module):
            """Adds a trainable position embedding to (B, T, D)."""

            max_len: int

            @nn.compact
            def __call__(self, x):
                table = self.param("table", nn.initializers.normal(0.02), (self.max_len, x.shape[-1]))
                return x + table[: x.shape[1]]
        ''',
    "SinusoidalPositions": '''
        class SinusoidalPositions(nn.Module):
            """Adds the fixed sin/cos position code of Vaswani et al. to (B, T, D)."""

            @nn.compact
            def __call__(self, x):
                t, d = x.shape[1], x.shape[-1]
                pos = jnp.arange(t)[:, None]
                i = jnp.arange(d)[None, :]
                angle = pos / jnp.power(10000.0, 2.0 * (i // 2) / d)
                return x + jnp.where(i % 2 == 0, jnp.sin(angle), jnp.cos(angle)).astype(x.dtype)
        ''',
    "GraphConv": '''
        class GraphConv(nn.Module):
            """Graph convolution (Kipf & Welling): D^-1/2 (A + I) D^-1/2 X W."""

            units: int

            @nn.compact
            def __call__(self, x, adj):
                a = adj + jnp.eye(adj.shape[-1], dtype=adj.dtype)
                deg = jax.lax.rsqrt(jnp.maximum(a.sum(-1), 1.0))
                return nn.Dense(self.units)((deg[..., :, None] * a * deg[..., None, :]) @ x)
        ''',
    "GraphSAGE": '''
        class GraphSAGE(nn.Module):
            """GraphSAGE (mean aggregator): W_self x + W_neigh mean(neighbours)."""

            units: int

            @nn.compact
            def __call__(self, x, adj):
                mean = (adj @ x) / jnp.maximum(adj.sum(-1, keepdims=True), 1.0)
                return nn.Dense(self.units)(x) + nn.Dense(self.units, use_bias=False)(mean)
        ''',
}
ACT = {"relu": "nn.relu", "gelu": "nn.gelu", "silu": "nn.silu", "tanh": "jnp.tanh", "sigmoid": "nn.sigmoid",
       "leaky_relu": "nn.leaky_relu", "elu": "nn.elu"}


def _expr(block: Block, p: dict[str, Any], x: Shape, name: str, vocab: int | None, helpers: set[str],
          v: str = "x") -> str:
    """Expression applying the block to variable ``v`` (modules are named for stable params)."""
    t = block.type
    n = f'name="{name}"'
    if t == "Dense":
        return f"nn.Dense({p['units']}{'' if p['bias'] else ', use_bias=False'}, {n})({v})"
    if t == "Activation":
        if p["fn"] == "softmax":
            return f"nn.softmax({v}, axis=-1)"
        return f"{ACT[p['fn']]}({v})"
    if t == "Dropout":
        return f"nn.Dropout({p['rate']}, deterministic=not train, {n})({v})"
    if t == "Flatten":
        return f"{v}.reshape(({v}.shape[0], -1))"
    if t == "BatchNorm":
        return f"nn.BatchNorm(use_running_average=not train, {n})({v})"
    if t == "LayerNorm":
        return f"nn.LayerNorm(epsilon=1e-5, {n})({v})"
    if t == "Conv2D":
        k, s = p["kernel"], p["stride"]
        return f'nn.Conv({p["filters"]}, kernel_size=({k}, {k}), strides=({s}, {s}), padding="{p["padding"].upper()}", {n})({v})'
    if t == "Conv1D":
        k, s = p["kernel"], p["stride"]
        return f'nn.Conv({p["filters"]}, kernel_size=({k},), strides=({s},), padding="{p["padding"].upper()}", {n})({v})'
    if t == "ConvTranspose2D":
        k, s = p["kernel"], p["stride"]
        return f'nn.ConvTranspose({p["filters"]}, kernel_size=({k}, {k}), strides=({s}, {s}), padding="VALID", {n})({v})'
    if t in ("MaxPool2D", "AvgPool2D"):
        q = p["pool"]
        return f"nn.{'max' if t.startswith('Max') else 'avg'}_pool({v}, ({q}, {q}), strides=({q}, {q}))"
    if t == "MaxPool1D":
        q = p["pool"]
        return f"nn.max_pool({v}, ({q},), strides=({q},))"
    if t in ("GlobalAvgPool", "GlobalMaxPool"):
        axes = "(1, 2)" if x.kind == "image" else "1"
        return f"{v}.{'mean' if 'Avg' in t else 'max'}(axis={axes})"
    if t == "Upsample2D":
        s = p["scale"]
        return (f"jax.image.resize({v}, ({v}.shape[0], {v}.shape[1] * {s}, {v}.shape[2] * {s}, {v}.shape[3]), "
                f'method="nearest")')
    if t == "Embedding":
        return f"nn.Embed({vocab}, {p['dim']}, {n})({v})"
    if t == "PositionalEmbedding":
        if p["mode"] == "learned":
            helpers.add("LearnedPositions")
            return f"LearnedPositions({p['max_len']}, {n})({v})"
        helpers.add("SinusoidalPositions")
        return f"SinusoidalPositions({n})({v})"
    if t in ("LSTM", "GRU", "SimpleRNN"):
        helpers.add("Recurrent")
        return (f'Recurrent("{t}", {p["units"]}, bidirectional={p["bidirectional"]}, '
                f"return_sequences={p['return_sequences']}, {n})({v})")
    if t == "SelfAttention":
        helpers.add("SelfAttention")
        return f"SelfAttention({p['heads']}, causal={p['causal']}, dropout={p['dropout']}, {n})({v}, train)"
    if t == "TransformerBlock":
        helpers.add("TransformerBlock")
        return (f"TransformerBlock({p['heads']}, mlp_ratio={p['mlp_ratio']}, causal={p['causal']}, "
                f"dropout={p['dropout']}, {n})({v}, train)")
    if t in ("GraphConv", "GraphSAGE"):
        helpers.add(t)
        return f"{t}({p['units']}, {n})({v}, adj)"
    raise AssertionError(t)


def _jax_shape(spec: ModelSpec) -> tuple[int, ...]:
    d = spec.input.dims
    return (d[1], d[2], d[0]) if spec.input.kind == "image" else tuple(d)


def generate(spec: ModelSpec) -> str:
    res, plan = check(spec)
    if not res.ok:
        raise ValueError("; ".join(res.errors) or "the design has errors")
    names = attr_names(spec)
    helpers: set[str] = set()
    body: list[str] = []
    graph = spec.input.kind == "nodes"
    for layer, block, p, x, y in plan:
        attr = names[layer.id]
        if layer.repeat > 1:
            e = _expr(block, p, x, attr + '_{i}', spec.input.vocab_size, helpers).replace(
                f'name="{attr}_{{i}}"', f'name=f"{attr}_{{i}}"')
            body += [f"for i in range({layer.repeat}):", f"    x = x + {e}" if layer.residual else f"    x = {e}"]
        else:
            e = _expr(block, p, x, attr, spec.input.vocab_size, helpers)
            body.append(f"x = x + {e}" if layer.residual else f"x = {e}")
        body[-1] += f"  # -> {y.show('jax')}"
    shape = ", ".join(str(v) for v in (2, *_jax_shape(spec)))
    example = ([f"x = jnp.zeros(({shape}), dtype=jnp.int32)"] if spec.input.kind == "tokens"
               else [f"x = jax.random.normal(jax.random.PRNGKey(1), ({shape}))"])
    args = "x"
    if graph:
        n = spec.input.dims[0]
        example.append(f"adj = (jax.random.uniform(jax.random.PRNGKey(2), (2, {n}, {n})) < 0.1).astype(jnp.float32)")
        args = "x, adj"
    in_desc = {"image": "(B, H, W, C) float", "seq": "(B, T, D) float", "tokens": "(B, T) int token ids",
               "vec": "(B, D) float", "nodes": "x (B, N, D), adj (B, N, N)"}[spec.input.kind]
    out = [
        f'"""{spec.name}: generated by the ArchLens builder ({__version__}) for JAX / Flax (linen).',
        "",
        f"Input {in_desc}, sizes {_jax_shape(spec)}; output {res.output} per sample.",
        "Train with train=True and rngs={'dropout': key}, mutable=['batch_stats'] when BatchNorm is used.",
        '"""',
        "",
        "import flax.linen as nn",
        "import jax",
        "import jax.numpy as jnp",
        "",
    ]
    for h in sorted(helpers):
        out += ["", textwrap.dedent(HELPERS[h]).strip("\n"), ""]
    out += ["", f"class {spec.name}(nn.Module):", "    @nn.compact",
            f"    def __call__(self, {args}, train: bool = False):"]
    out += [f"        {ln}" for ln in body]
    out += ["        return x", "", "", 'if __name__ == "__main__":', f"    model = {spec.name}()"]
    out += [f"    {ln}" for ln in example]
    out += [f"    variables = model.init(jax.random.PRNGKey(0), {args})",
            f"    y = model.apply(variables, {args})",
            '    n_params = sum(p.size for p in jax.tree_util.tree_leaves(variables["params"]))',
            '    print("output:", tuple(y.shape), "| parameters:", n_params)']
    return "\n".join(out).replace("\n\n\n\n", "\n\n\n") + "\n"

"""PyTorch code generator for builder designs: one readable ``model.py`` with a smoke test."""

from __future__ import annotations

import textwrap
from typing import Any

from archlens.scratch.model import Block, ModelSpec, Shape, attr_names, check
from archlens.version import __version__

ACT = {"relu": "nn.ReLU()", "gelu": "nn.GELU()", "silu": "nn.SiLU()", "tanh": "nn.Tanh()", "sigmoid": "nn.Sigmoid()",
       "leaky_relu": "nn.LeakyReLU(0.01)", "elu": "nn.ELU()"}

HELPERS: dict[str, str] = {
    "SeqConv1d": '''
        class SeqConv1d(nn.Module):
            """Conv1d over time for (B, T, D) sequences (PyTorch's Conv1d wants channels first)."""

            def __init__(self, in_dim: int, filters: int, kernel: int, stride: int, padding: int):
                super().__init__()
                self.conv = nn.Conv1d(in_dim, filters, kernel, stride, padding)

            def forward(self, x):
                return self.conv(x.transpose(1, 2)).transpose(1, 2)
        ''',
    "SeqMaxPool1d": '''
        class SeqMaxPool1d(nn.Module):
            """Max-pool over time for (B, T, D) sequences."""

            def __init__(self, pool: int):
                super().__init__()
                self.pool = nn.MaxPool1d(pool)

            def forward(self, x):
                return self.pool(x.transpose(1, 2)).transpose(1, 2)
        ''',
    "SeqBatchNorm": '''
        class SeqBatchNorm(nn.Module):
            """BatchNorm over the feature axis of (B, T, D) sequences."""

            def __init__(self, dim: int):
                super().__init__()
                self.bn = nn.BatchNorm1d(dim)

            def forward(self, x):
                return self.bn(x.transpose(1, 2)).transpose(1, 2)
        ''',
    "Recurrent": '''
        class Recurrent(nn.Module):
            """LSTM / GRU / RNN over (B, T, D); returns every step, or only the last one."""

            def __init__(self, cell: str, in_dim: int, units: int, bidirectional: bool, return_sequences: bool):
                super().__init__()
                if cell == "LSTM":
                    self.rnn = nn.LSTM(in_dim, units, batch_first=True, bidirectional=bidirectional)
                elif cell == "GRU":
                    self.rnn = nn.GRU(in_dim, units, batch_first=True, bidirectional=bidirectional)
                else:
                    self.rnn = nn.RNN(in_dim, units, batch_first=True, bidirectional=bidirectional)
                self.return_sequences = return_sequences

            def forward(self, x):
                y, _ = self.rnn(x)
                return y if self.return_sequences else y[:, -1]
        ''',
    "GraphConv": '''
        class GraphConv(nn.Module):
            """Graph convolution (Kipf & Welling): D^-1/2 (A + I) D^-1/2 X W on (B, N, D), adj (B, N, N)."""

            def __init__(self, in_dim: int, units: int):
                super().__init__()
                self.lin = nn.Linear(in_dim, units)

            def forward(self, x, adj):
                a = adj + torch.eye(adj.shape[-1], device=adj.device, dtype=adj.dtype)
                deg = a.sum(-1).clamp_min(1.0).rsqrt()
                return self.lin((deg.unsqueeze(-1) * a * deg.unsqueeze(-2)) @ x)
        ''',
    "GraphSAGE": '''
        class GraphSAGE(nn.Module):
            """GraphSAGE (mean aggregator) on (B, N, D) with adjacency (B, N, N)."""

            def __init__(self, in_dim: int, units: int):
                super().__init__()
                self.lin_self = nn.Linear(in_dim, units)
                self.lin_neigh = nn.Linear(in_dim, units, bias=False)

            def forward(self, x, adj):
                mean = (adj @ x) / adj.sum(-1, keepdim=True).clamp_min(1.0)
                return self.lin_self(x) + self.lin_neigh(mean)
        ''',
    "GlobalPool": '''
        class GlobalPool(nn.Module):
            """Global average / max pooling: (B, C, H, W) -> (B, C), or (B, T, D) / (B, N, D) -> (B, D)."""

            def __init__(self, mode: str, image: bool):
                super().__init__()
                if image:
                    self.pool = nn.AdaptiveAvgPool2d(1) if mode == "avg" else nn.AdaptiveMaxPool2d(1)
                else:
                    self.pool = nn.AdaptiveAvgPool1d(1) if mode == "avg" else nn.AdaptiveMaxPool1d(1)
                self.image = image

            def forward(self, x):
                return self.pool(x if self.image else x.transpose(1, 2)).flatten(1)
        ''',
}


def _template(name: str) -> str:
    """Re-use the tested Edit-palette blocks (attention, transformer, positions)."""
    from archlens.editor.managed_synth import TEMPLATES, render_class

    return render_class(TEMPLATES[name], name, "nn")


def _module(block: Block, p: dict[str, Any], x: Shape, helpers: set[str], templates: set[str]) -> str:
    t, d = block.type, x.dims
    if t == "Dense":
        return f"nn.Linear({d[-1]}, {p['units']}{'' if p['bias'] else ', bias=False'})"
    if t == "Activation":
        if p["fn"] == "softmax":
            return f"nn.Softmax(dim={1 if x.kind == 'image' else -1})"
        return ACT[p["fn"]]
    if t == "Dropout":
        return f"nn.Dropout({p['rate']})"
    if t == "Flatten":
        return "nn.Flatten()"
    if t == "BatchNorm":
        if x.kind == "image":
            return f"nn.BatchNorm2d({d[0]})"
        if x.kind == "seq":
            helpers.add("SeqBatchNorm")
            return f"SeqBatchNorm({d[1]})"
        return f"nn.BatchNorm1d({d[0]})"
    if t == "LayerNorm":
        return f"nn.LayerNorm({d[-1]})"
    if t == "Conv2D":
        pad = p["kernel"] // 2 if p["padding"] == "same" else 0
        return f"nn.Conv2d({d[0]}, {p['filters']}, {p['kernel']}, stride={p['stride']}, padding={pad})"
    if t == "Conv1D":
        helpers.add("SeqConv1d")
        pad = p["kernel"] // 2 if p["padding"] == "same" else 0
        return f"SeqConv1d({d[1]}, {p['filters']}, {p['kernel']}, {p['stride']}, {pad})"
    if t == "ConvTranspose2D":
        return f"nn.ConvTranspose2d({d[0]}, {p['filters']}, {p['kernel']}, stride={p['stride']})"
    if t in ("MaxPool2D", "AvgPool2D"):
        return f"nn.{t[:3]}Pool2d({p['pool']})"
    if t == "MaxPool1D":
        helpers.add("SeqMaxPool1d")
        return f"SeqMaxPool1d({p['pool']})"
    if t in ("GlobalAvgPool", "GlobalMaxPool"):
        helpers.add("GlobalPool")
        return f"GlobalPool(\"{'avg' if 'Avg' in t else 'max'}\", image={x.kind == 'image'})"
    if t == "Upsample2D":
        return f"nn.Upsample(scale_factor={p['scale']}, mode=\"nearest\")"
    if t == "Embedding":
        raise AssertionError("handled by the caller")  # vocab size comes from the input
    if t == "PositionalEmbedding":
        if p["mode"] == "learned":
            templates.add("LearnedPositionalEmbedding")
            return f"LearnedPositionalEmbedding({d[1]}, max_len={p['max_len']})"
        templates.add("SinusoidalPositionalEncoding")
        return f"SinusoidalPositionalEncoding({d[1]})"
    if t in ("LSTM", "GRU", "SimpleRNN"):
        helpers.add("Recurrent")
        return f"Recurrent(\"{t}\", {d[1]}, {p['units']}, {p['bidirectional']}, {p['return_sequences']})"
    if t == "SelfAttention":
        templates.add("SelfAttention")
        return f"SelfAttention({d[1]}, num_heads={p['heads']}, causal={p['causal']}, dropout={p['dropout']})"
    if t == "TransformerBlock":
        templates.add("TransformerBlock")
        return (f"TransformerBlock({d[1]}, num_heads={p['heads']}, mlp_ratio={float(p['mlp_ratio'])}, "
                f"causal={p['causal']}, dropout={p['dropout']})")
    if t in ("GraphConv", "GraphSAGE"):
        helpers.add(t)
        return f"{t}({d[1]}, {p['units']})"
    if block.template:
        from archlens.scratch.model import _lib_args

        templates.add(block.template)
        return f"{block.template}({', '.join(f'{k}={v!r}' for k, v in _lib_args(block, p, x).items())})"
    raise AssertionError(t)


def _example_input(spec: ModelSpec) -> list[str]:
    inp = spec.input
    shape = ", ".join(str(x) for x in (2, *inp.dims))
    if inp.kind == "tokens":
        return [f"x = torch.randint(0, {inp.vocab_size}, ({shape}))"]
    lines = [f"x = torch.randn({shape})"]
    if inp.kind == "nodes":
        n = inp.dims[0]
        lines.append(f"adj = (torch.rand(2, {n}, {n}) < 0.1).float()  # replace with your graph")
    return lines


def generate(spec: ModelSpec) -> str:
    res, plan = check(spec)
    if not res.ok:
        raise ValueError("; ".join(res.errors) or "the design has errors")
    names = attr_names(spec)
    helpers: set[str] = set()
    templates: set[str] = set()
    init: list[str] = []
    fwd: list[str] = []
    graph = spec.input.kind == "nodes"
    for layer, block, p, x, y in plan:
        attr = names[layer.id]
        expr = (f"nn.Embedding({spec.input.vocab_size}, {p['dim']})" if block.type == "Embedding"
                else _module(block, p, x, helpers, templates))
        graph_layer = block.type in ("GraphConv", "GraphSAGE") or (block.group.startswith("Graph") and block.template)
        args = "x, adj" if graph_layer else "x"

        def call(m: str, args: str = args) -> str:
            return f"{m}({args})"
        if layer.repeat > 1:
            init.append(f"self.{attr} = nn.ModuleList([{expr} for _ in range({layer.repeat})])")
            body = f"x + {call('blk')}" if layer.residual else call("blk")
            fwd += [f"for blk in self.{attr}:", f"    x = {body}"]
        else:
            init.append(f"self.{attr} = {expr}")
            fwd.append(f"x = x + {call('self.' + attr)}" if layer.residual else f"x = {call('self.' + attr)}")
        fwd[-1] += f"  # -> {y.show('pytorch')}"
    sig = "x, adj" if graph else "x"
    ex = _example_input(spec)
    in_desc = {"image": "(B, C, H, W) float", "seq": "(B, T, D) float", "tokens": "(B, T) int64 token ids",
               "vec": "(B, D) float", "nodes": "(B, N, D) float node features, adj (B, N, N)"}[spec.input.kind]
    out = [
        f'"""{spec.name}: generated by the ArchLens builder ({__version__}).',
        "",
        f"Input {in_desc}, sizes {tuple(spec.input.dims)}; output {res.output} per sample;",
        f"{res.total_params:,} parameters. Edit freely: ArchLens reads this file like any other model.",
        '"""',
        "",
        "import torch",
        "import torch.nn as nn",
        "",
    ]
    for h in sorted(helpers):
        out += ["", textwrap.dedent(HELPERS[h]).strip("\n"), ""]
    for tname in sorted(templates):
        out += ["", _template(tname).rstrip(), ""]
    out += ["", f"class {spec.name}(nn.Module):", "    def __init__(self):", "        super().__init__()"]
    out += [f"        {ln}" for ln in init] or ["        pass"]
    out += ["", f"    def forward(self, {sig}):"]
    out += [f"        {ln}" for ln in fwd]
    out += ["        return x", "", "", 'if __name__ == "__main__":', f"    model = {spec.name}()"]
    out += [f"    {ln}" for ln in ex]
    out += [f"    y = model({sig})",
            '    print("output:", tuple(y.shape), "| parameters:", sum(p.numel() for p in model.parameters()))']
    return "\n".join(out).replace("\n\n\n\n", "\n\n\n") + "\n"


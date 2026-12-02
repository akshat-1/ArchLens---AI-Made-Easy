"""Block library for the Edit palette: self-contained, shape-preserving ``nn.Module`` templates.

Every block takes ONE tensor and returns ONE tensor, so it can be spliced onto any wire of the
graph. Blocks whose natural PyTorch form does not fit that contract are wrapped:

* recurrent layers (``nn.LSTM`` returns ``(output, (h, c))``) return the per-step output,
  projected back to the input width;
* graph layers take node features ``(B, N, dim)`` and an optional dense adjacency ``adj``
  ``(B, N, N)``; without one they build a k-nearest-neighbour graph from the features;
* attention takes an optional ``mask`` and a ``causal`` switch.

Templates are ``str.format`` strings (``{nn}`` = the file's ``torch.nn`` alias, ``{cls}`` = the
class name), so the bodies contain no other braces, and they need no imports beyond ``nn``:
tensor methods and ``nn.functional`` cover everything. They also trace on the meta device
(Tier 2), so inserted blocks get exact shapes and FLOPs.
"""

from __future__ import annotations

from typing import Any

# name -> (title, description, group, params, dim_in, dim_out, layout, body)
_B: dict[str, tuple[str, str, str, dict[str, Any], str | None, str | None, str, str]] = {}


def _add(name: str, title: str, desc: str, group: str, params: dict[str, Any], body: str,
         dim: str | None = "dim", layout: str = "last") -> None:
    _B[name] = (title, desc, group, params, dim, dim, layout, body)


# ----------------------------------------------------------------------------- attention
_add("SelfAttention", "Self-attention", "softmax(QKᵀ/√d)V over tokens (B, T, dim)", "Attention",
     {"dim": None, "num_heads": 8, "causal": False, "dropout": 0.0}, '''\
    class {cls}({nn}.Module):
        """Self-attention over tokens (B, T, dim).

        num_heads=1 is single-head attention; causal=True masks future positions (GPT-style);
        forward(x, mask) also accepts an explicit boolean/additive mask (B or 1, heads or 1, T, T).
        """

        def __init__(self, dim: int, num_heads: int = 8, causal: bool = False, dropout: float = 0.0):
            super().__init__()
            assert dim % num_heads == 0, "dim must be divisible by num_heads"
            self.num_heads = num_heads
            self.causal = causal
            self.dropout = dropout
            self.qkv = {nn}.Linear(dim, 3 * dim)
            self.proj = {nn}.Linear(dim, dim)

        def forward(self, x, mask=None):
            b, t, d = x.shape
            q, k, v = self.qkv(x).view(b, t, 3, self.num_heads, d // self.num_heads).permute(2, 0, 3, 1, 4)
            y = {nn}.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0,
                is_causal=self.causal and mask is None,
            )
            return self.proj(y.transpose(1, 2).reshape(b, t, d))
    ''')

_add("LinearAttention", "Linear attention", "O(T) kernelised attention, φ(x) = elu(x) + 1", "Attention",
     {"dim": None, "num_heads": 8}, '''\
    class {cls}({nn}.Module):
        """Linear (kernelised) attention, Katharopoulos et al. 2020: cost grows linearly with T."""

        def __init__(self, dim: int, num_heads: int = 8):
            super().__init__()
            assert dim % num_heads == 0, "dim must be divisible by num_heads"
            self.num_heads = num_heads
            self.qkv = {nn}.Linear(dim, 3 * dim)
            self.proj = {nn}.Linear(dim, dim)

        def forward(self, x):
            b, t, d = x.shape
            q, k, v = self.qkv(x).view(b, t, 3, self.num_heads, d // self.num_heads).permute(2, 0, 3, 1, 4)
            q = {nn}.functional.elu(q) + 1.0
            k = {nn}.functional.elu(k) + 1.0
            kv = k.transpose(-2, -1) @ v
            z = 1.0 / (q @ k.sum(dim=2, keepdim=True).transpose(-2, -1) + 1e-6)
            y = (q @ kv) * z
            return self.proj(y.transpose(1, 2).reshape(b, t, d))
    ''')

_add("AttentionPool", "Attention pooling", "learned query attends over tokens: (B, T, dim) -> (B, dim)",
     "Attention", {"dim": None, "num_heads": 8}, '''\
    class {cls}({nn}.Module):
        """Pool a token sequence (B, T, dim) into one vector (B, dim) with a learned query."""

        def __init__(self, dim: int, num_heads: int = 8):
            super().__init__()
            self.query = {nn}.Embedding(1, dim)
            self.attn = {nn}.MultiheadAttention(dim, num_heads, batch_first=True)

        def forward(self, x):
            q = self.query.weight.unsqueeze(0).expand(x.shape[0], -1, -1)
            return self.attn(q, x, x, need_weights=False)[0].squeeze(1)
    ''')

# ----------------------------------------------------------------------------- transformer
_add("TransformerBlock", "Transformer block", "x + Attn(LN(x)); x + MLP(LN(x))", "Transformer",
     {"dim": None, "num_heads": 8, "mlp_ratio": 4.0, "causal": False, "dropout": 0.0}, '''\
    class {cls}({nn}.Module):
        """Pre-norm transformer block on tokens (B, T, dim); causal=True gives a GPT-style decoder block."""

        def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 4.0, causal: bool = False,
                     dropout: float = 0.0):
            super().__init__()
            assert dim % num_heads == 0, "dim must be divisible by num_heads"
            self.num_heads = num_heads
            self.causal = causal
            self.dropout = dropout
            self.norm1 = {nn}.LayerNorm(dim)
            self.qkv = {nn}.Linear(dim, 3 * dim)
            self.proj = {nn}.Linear(dim, dim)
            self.norm2 = {nn}.LayerNorm(dim)
            hidden = int(dim * mlp_ratio)
            self.mlp = {nn}.Sequential(
                {nn}.Linear(dim, hidden),
                {nn}.GELU(),
                {nn}.Dropout(dropout),
                {nn}.Linear(hidden, dim),
            )

        def forward(self, x, mask=None):
            b, t, d = x.shape
            h = self.norm1(x)
            q, k, v = self.qkv(h).view(b, t, 3, self.num_heads, d // self.num_heads).permute(2, 0, 3, 1, 4)
            a = {nn}.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0,
                is_causal=self.causal and mask is None,
            )
            x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
            return x + self.mlp(self.norm2(x))
    ''')

# ----------------------------------------------------------------------------- MLP
_add("MLP", "MLP", "Linear -> GELU -> Dropout -> Linear (same width)", "MLP",
     {"dim": None, "mult": 4, "dropout": 0.0}, '''\
    class {cls}({nn}.Module):
        """Two-layer feed-forward network, width dim -> mult * dim -> dim."""

        def __init__(self, dim: int, mult: int = 4, dropout: float = 0.0):
            super().__init__()
            self.net = {nn}.Sequential(
                {nn}.Linear(dim, mult * dim),
                {nn}.GELU(),
                {nn}.Dropout(dropout),
                {nn}.Linear(mult * dim, dim),
            )

        def forward(self, x):
            return self.net(x)
    ''')

_add("GEGLU", "GEGLU MLP", "w2(gelu(w1 x) * w3 x)", "MLP", {"dim": None, "mult": 4}, '''\
    class {cls}({nn}.Module):
        """GELU-gated feed-forward (Shazeer 2020)."""

        def __init__(self, dim: int, mult: int = 4):
            super().__init__()
            hidden = mult * dim
            self.w1 = {nn}.Linear(dim, hidden)
            self.w3 = {nn}.Linear(dim, hidden)
            self.w2 = {nn}.Linear(hidden, dim)

        def forward(self, x):
            return self.w2({nn}.functional.gelu(self.w1(x)) * self.w3(x))
    ''')

_add("MixtureOfExperts", "Mixture of Experts (top-k)", "router picks top_k of num_experts MLPs per token",
     "MLP", {"dim": None, "num_experts": 4, "top_k": 2, "mult": 4}, '''\
    class {cls}({nn}.Module):
        """Top-k Mixture-of-Experts feed-forward.

        Dense reference implementation: every expert runs and the router zeroes all but the
        top_k gates per token. Simple and traceable; use a sparse dispatch kernel at scale.
        """

        def __init__(self, dim: int, num_experts: int = 4, top_k: int = 2, mult: int = 4):
            super().__init__()
            self.top_k = top_k
            self.router = {nn}.Linear(dim, num_experts, bias=False)
            self.experts = {nn}.ModuleList(
                [{nn}.Sequential({nn}.Linear(dim, mult * dim), {nn}.GELU(), {nn}.Linear(mult * dim, dim))
                 for _ in range(num_experts)]
            )

        def forward(self, x):
            logits = self.router(x)
            w, idx = logits.topk(self.top_k, dim=-1)
            gates = logits.new_zeros(logits.shape).scatter(-1, idx, w.softmax(dim=-1))
            out = 0
            for e, expert in enumerate(self.experts):
                out = out + gates[..., e:e + 1] * expert(x)
            return out
    ''')

# ----------------------------------------------------------------------------- convolution (B, C, H, W)
_add("ResNetBasicBlock", "ResNet basic block", "relu(x + BN(conv3x3(relu(BN(conv3x3 x)))))", "Convolution",
     {"channels": None}, '''\
    class {cls}({nn}.Module):
        """ResNet basic block (He et al. 2016) with an identity shortcut."""

        def __init__(self, channels: int):
            super().__init__()
            self.conv1 = {nn}.Conv2d(channels, channels, 3, padding=1, bias=False)
            self.bn1 = {nn}.BatchNorm2d(channels)
            self.conv2 = {nn}.Conv2d(channels, channels, 3, padding=1, bias=False)
            self.bn2 = {nn}.BatchNorm2d(channels)
            self.act = {nn}.ReLU()

        def forward(self, x):
            h = self.act(self.bn1(self.conv1(x)))
            return self.act(x + self.bn2(self.conv2(h)))
    ''', dim="channels", layout="channels")

_add("ResNetBottleneck", "ResNet bottleneck", "1x1 reduce -> 3x3 -> 1x1 expand, identity shortcut",
     "Convolution", {"channels": None, "reduction": 4}, '''\
    class {cls}({nn}.Module):
        """ResNet bottleneck block: 1x1 -> 3x3 -> 1x1 convolutions around an identity shortcut."""

        def __init__(self, channels: int, reduction: int = 4):
            super().__init__()
            mid = max(1, channels // reduction)
            self.reduce = {nn}.Sequential(
                {nn}.Conv2d(channels, mid, 1, bias=False), {nn}.BatchNorm2d(mid), {nn}.ReLU()
            )
            self.conv = {nn}.Sequential(
                {nn}.Conv2d(mid, mid, 3, padding=1, bias=False), {nn}.BatchNorm2d(mid), {nn}.ReLU()
            )
            self.expand = {nn}.Sequential({nn}.Conv2d(mid, channels, 1, bias=False), {nn}.BatchNorm2d(channels))
            self.act = {nn}.ReLU()

        def forward(self, x):
            return self.act(x + self.expand(self.conv(self.reduce(x))))
    ''', dim="channels", layout="channels")

_add("DepthwiseSeparableConv", "Depthwise-separable conv", "depthwise kxk -> pointwise 1x1 -> BN -> SiLU",
     "Convolution", {"channels": None, "kernel_size": 3}, '''\
    class {cls}({nn}.Module):
        """Depthwise-separable convolution (MobileNet): per-channel kxk, then a 1x1 channel mix."""

        def __init__(self, channels: int, kernel_size: int = 3):
            super().__init__()
            self.depthwise = {nn}.Conv2d(channels, channels, kernel_size, padding=kernel_size // 2,
                                         groups=channels, bias=False)
            self.pointwise = {nn}.Conv2d(channels, channels, 1, bias=False)
            self.norm = {nn}.BatchNorm2d(channels)
            self.act = {nn}.SiLU()

        def forward(self, x):
            return self.act(self.norm(self.pointwise(self.depthwise(x))))
    ''', dim="channels", layout="channels")

_add("MBConv", "MBConv (inverted residual)", "1x1 expand -> depthwise 3x3 -> 1x1 project, shortcut",
     "Convolution", {"channels": None, "expand": 4}, '''\
    class {cls}({nn}.Module):
        """MobileNetV2 / EfficientNet inverted residual block."""

        def __init__(self, channels: int, expand: int = 4):
            super().__init__()
            hidden = channels * expand
            self.block = {nn}.Sequential(
                {nn}.Conv2d(channels, hidden, 1, bias=False), {nn}.BatchNorm2d(hidden), {nn}.SiLU(),
                {nn}.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False), {nn}.BatchNorm2d(hidden),
                {nn}.SiLU(),
                {nn}.Conv2d(hidden, channels, 1, bias=False), {nn}.BatchNorm2d(channels),
            )

        def forward(self, x):
            return x + self.block(x)
    ''', dim="channels", layout="channels")

_add("ConvNeXtBlock", "ConvNeXt block", "depthwise 7x7 -> LN -> MLP (4x) -> shortcut", "Convolution",
     {"channels": None}, '''\
    class {cls}({nn}.Module):
        """ConvNeXt block (Liu et al. 2022) on (B, C, H, W)."""

        def __init__(self, channels: int):
            super().__init__()
            self.dwconv = {nn}.Conv2d(channels, channels, 7, padding=3, groups=channels)
            self.norm = {nn}.LayerNorm(channels)
            self.fc1 = {nn}.Linear(channels, 4 * channels)
            self.act = {nn}.GELU()
            self.fc2 = {nn}.Linear(4 * channels, channels)

        def forward(self, x):
            h = self.dwconv(x).permute(0, 2, 3, 1)
            h = self.fc2(self.act(self.fc1(self.norm(h))))
            return x + h.permute(0, 3, 1, 2)
    ''', dim="channels", layout="channels")

# ----------------------------------------------------------------------------- recurrent (B, T, dim)
_RNN = '''\
    class {cls}({nn}.Module):
        """{kind} over a sequence (B, T, dim), returning every step projected back to dim."""

        def __init__(self, dim: int, hidden: int = 0, num_layers: int = 1, bidirectional: bool = False,
                     dropout: float = 0.0):
            super().__init__()
            hidden = hidden or dim
            self.rnn = {nn}.{kind}(dim, hidden, num_layers, batch_first=True, bidirectional=bidirectional,
                                  dropout=dropout if num_layers > 1 else 0.0)
            out = hidden * (2 if bidirectional else 1)
            self.proj = {nn}.Linear(out, dim) if out != dim else {nn}.Identity()

        def forward(self, x):
            y, _ = self.rnn(x)
            return self.proj(y)
    '''
for _kind, _title in (("LSTM", "LSTM"), ("GRU", "GRU"), ("RNN", "Vanilla RNN")):
    _add(f"{_kind}Block", _title, f"{_kind} (batch_first) returning per-step outputs, same width", "Recurrent",
         {"dim": None, "num_layers": 1, "bidirectional": False},
         _RNN.replace("{kind}", _kind))

# ----------------------------------------------------------------------------- graph (B, N, dim)
_ADJ = '''
        def adjacency(self, x, adj=None):
            """Dense (B, N, N) adjacency: the given one, or a k-NN graph on feature similarity."""
            if adj is not None:
                return adj
            sim = x @ x.transpose(1, 2)
            idx = sim.topk(min(self.k, x.shape[1]), dim=-1).indices
            return sim.new_zeros(sim.shape).scatter(-1, idx, 1.0)
'''

_add("GCNLayer", "GCN layer", "x + act(W · D^-½(A+I)D^-½ x)  (Kipf & Welling)", "Graph",
     {"dim": None, "k": 8}, '''\
    class {cls}({nn}.Module):
        """Graph convolution on node features (B, N, dim); forward(x, adj) or a k-NN graph."""

        def __init__(self, dim: int, k: int = 8):
            super().__init__()
            self.k = k
            self.lin = {nn}.Linear(dim, dim)
            self.act = {nn}.GELU()
''' + _ADJ + '''
        def forward(self, x, adj=None):
            a = self.adjacency(x, adj).clone()
            a.diagonal(dim1=1, dim2=2).fill_(1.0)
            deg = a.sum(-1).clamp_min(1.0).rsqrt()
            a = deg.unsqueeze(-1) * a * deg.unsqueeze(-2)
            return x + self.act(self.lin(a @ x))
    ''')

_add("GATLayer", "GAT layer", "multi-head attention restricted to graph neighbours", "Graph",
     {"dim": None, "num_heads": 4, "k": 8}, '''\
    class {cls}({nn}.Module):
        """Graph attention (Veličković et al.) on node features (B, N, dim)."""

        def __init__(self, dim: int, num_heads: int = 4, k: int = 8):
            super().__init__()
            assert dim % num_heads == 0, "dim must be divisible by num_heads"
            self.k = k
            self.num_heads = num_heads
            self.qkv = {nn}.Linear(dim, 3 * dim)
            self.proj = {nn}.Linear(dim, dim)
''' + _ADJ + '''
        def forward(self, x, adj=None):
            b, n, d = x.shape
            a = self.adjacency(x, adj).clone()
            a.diagonal(dim1=1, dim2=2).fill_(1.0)
            q, k, v = self.qkv(x).view(b, n, 3, self.num_heads, d // self.num_heads).permute(2, 0, 3, 1, 4)
            y = {nn}.functional.scaled_dot_product_attention(q, k, v, attn_mask=(a > 0).unsqueeze(1))
            return x + self.proj(y.transpose(1, 2).reshape(b, n, d))
    ''')

_add("GraphSAGELayer", "GraphSAGE layer", "act(W_self x + W_neigh · mean(neighbours))", "Graph",
     {"dim": None, "k": 8}, '''\
    class {cls}({nn}.Module):
        """GraphSAGE with a mean aggregator (Hamilton et al. 2017) on node features (B, N, dim)."""

        def __init__(self, dim: int, k: int = 8):
            super().__init__()
            self.k = k
            self.lin_self = {nn}.Linear(dim, dim)
            self.lin_neigh = {nn}.Linear(dim, dim, bias=False)
            self.act = {nn}.GELU()
''' + _ADJ + '''
        def forward(self, x, adj=None):
            a = self.adjacency(x, adj)
            mean = (a @ x) / a.sum(-1, keepdim=True).clamp_min(1.0)
            return self.act(self.lin_self(x) + self.lin_neigh(mean))
    ''')

_add("EdgeConv", "EdgeConv (DGCNN)", "max over k-NN of MLP(x_i, x_j - x_i)", "Graph",
     {"dim": None, "k": 8}, '''\
    class {cls}({nn}.Module):
        """Dynamic graph EdgeConv (Wang et al. 2019) on point / node features (B, N, dim)."""

        def __init__(self, dim: int, k: int = 8):
            super().__init__()
            self.k = k
            self.w_center = {nn}.Linear(dim, dim)
            self.w_edge = {nn}.Linear(dim, dim, bias=False)
            self.act = {nn}.GELU()

        def forward(self, x, adj=None):
            b, n, d = x.shape
            k = min(self.k, n)
            score = adj if adj is not None else x @ x.transpose(1, 2)
            idx = score.topk(k, dim=-1).indices
            neigh = x.unsqueeze(1).expand(b, n, n, d).gather(2, idx.unsqueeze(-1).expand(b, n, k, d))
            center = x.unsqueeze(2)
            e = self.act(self.w_center(center) + self.w_edge(neigh - center))
            return e.max(dim=2).values
    ''')

# ----------------------------------------------------------------------------- position / regularisation
_add("SinusoidalPositionalEncoding", "Sinusoidal positions", "x + fixed sin/cos position code", "Embedding & position",
     {"dim": None}, '''\
    class {cls}({nn}.Module):
        """Adds the fixed sinusoidal position encoding of Vaswani et al. to tokens (B, T, dim)."""

        def __init__(self, dim: int):
            super().__init__()
            self.dim = dim

        def forward(self, x):
            t, d = x.shape[-2], x.shape[-1]
            pos = (x.new_ones(t).cumsum(0) - 1).unsqueeze(1)
            idx = x.new_ones((d + 1) // 2).cumsum(0) - 1
            ang = pos * (idx * (-9.210340371976184 * 2.0 / d)).exp()
            pe = x.new_zeros(t, d)
            pe[:, 0::2] = ang.sin()
            pe[:, 1::2] = ang[:, : d // 2].cos()
            return x + pe
    ''')

_add("LearnedPositionalEmbedding", "Learned positions", "x + trainable position table", "Embedding & position",
     {"dim": None, "max_len": 1024}, '''\
    class {cls}({nn}.Module):
        """Adds a learned position embedding to tokens (B, T, dim), T <= max_len."""

        def __init__(self, dim: int, max_len: int = 1024):
            super().__init__()
            self.pos = {nn}.Embedding(max_len, dim)

        def forward(self, x):
            return x + self.pos.weight[: x.shape[-2]]
    ''')

_add("DropPath", "DropPath (stochastic depth)", "randomly drops the whole sample's path in training",
     "Regularization", {"p": 0.1}, '''\
    class {cls}({nn}.Module):
        """Stochastic depth (Huang et al. 2016): zero a sample's residual branch with probability p."""

        def __init__(self, p: float = 0.1):
            super().__init__()
            self.p = p

        def forward(self, x):
            if not self.training or self.p == 0.0:
                return x
            keep = x.new_empty((x.shape[0],) + (1,) * (x.dim() - 1)).bernoulli_(1.0 - self.p)
            return x * keep / (1.0 - self.p)
    ''', dim=None)


def library() -> dict[str, tuple[str, str, str, dict[str, Any], str | None, str | None, str, str]]:
    return dict(_B)

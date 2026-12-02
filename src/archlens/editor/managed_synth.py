"""Managed-region synthesis: palette macro templates become clean PEP 8 ``nn.Module`` classes
written between ``# archlens:managed:start <Name>`` / ``# archlens:managed:end <Name>`` markers.

ArchLens owns everything inside a managed region and may regenerate it. Code outside the
markers is never touched by this module.
"""

from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass, field

from archlens.editor import EditError

TEMPLATE_PREFIX = "archlens.templates."


@dataclass(frozen=True)
class Template:
    name: str
    title: str
    description: str
    params: dict[str, object]  # name -> default (None = required)
    dim_in: str | None  # constructor param that receives the upstream feature dim
    dim_out: str | None
    body: str  # uses {nn} for the torch.nn alias and {cls} for the class name
    layout: str = "last"  # "last" (B, ..., C) or "channels" (B, C, H, W)
    tags: list[str] = field(default_factory=list)
    group: str = "Other"  # palette section


TEMPLATES: dict[str, Template] = {
    "ResidualBlock": Template(
        "ResidualBlock", "Residual Block", "x + MLP(LayerNorm(x))", {"dim": None, "hidden": None}, "dim", "dim",
        '''\
        class {cls}({nn}.Module):
            """Pre-norm residual MLP: x + fc2(act(fc1(norm(x))))."""

            def __init__(self, dim: int, hidden: int | None = None):
                super().__init__()
                hidden = hidden or 4 * dim
                self.norm = {nn}.LayerNorm(dim)
                self.fc1 = {nn}.Linear(dim, hidden)
                self.act = {nn}.GELU()
                self.fc2 = {nn}.Linear(hidden, dim)

            def forward(self, x):
                return x + self.fc2(self.act(self.fc1(self.norm(x))))
        '''),
    "PreNormTransformer": Template(
        "PreNormTransformer", "Pre-Norm Transformer", "x + Attn(LN(x)); x + MLP(LN(x))",
        {"dim": None, "num_heads": 4, "mlp_ratio": 4.0}, "dim", "dim",
        '''\
        class {cls}({nn}.Module):
            """Pre-norm transformer block (batch_first tokens: B, T, dim)."""

            def __init__(self, dim: int, num_heads: int = 4, mlp_ratio: float = 4.0):
                super().__init__()
                hidden = int(dim * mlp_ratio)
                self.norm1 = {nn}.LayerNorm(dim)
                self.attn = {nn}.MultiheadAttention(dim, num_heads, batch_first=True)
                self.norm2 = {nn}.LayerNorm(dim)
                self.mlp = {nn}.Sequential(
                    {nn}.Linear(dim, hidden),
                    {nn}.GELU(),
                    {nn}.Linear(hidden, dim),
                )

            def forward(self, x):
                h = self.norm1(x)
                x = x + self.attn(h, h, h, need_weights=False)[0]
                return x + self.mlp(self.norm2(x))
        ''', tags=["attention"]),
    "SwiGLUMLP": Template(
        "SwiGLUMLP", "SwiGLU MLP", "w2(silu(w1 x) * w3 x)", {"dim": None, "hidden": None}, "dim", "dim",
        '''\
        class {cls}({nn}.Module):
            """SwiGLU feed-forward: w2(silu(w1(x)) * w3(x))."""

            def __init__(self, dim: int, hidden: int | None = None):
                super().__init__()
                hidden = hidden or int(8 * dim / 3)
                self.w1 = {nn}.Linear(dim, hidden, bias=False)
                self.w3 = {nn}.Linear(dim, hidden, bias=False)
                self.w2 = {nn}.Linear(hidden, dim, bias=False)

            def forward(self, x):
                return self.w2({nn}.functional.silu(self.w1(x)) * self.w3(x))
        '''),
    "ConvNormAct": Template(
        "ConvNormAct", "Conv-Norm-Act", "Conv2d -> BatchNorm2d -> SiLU",
        {"in_channels": None, "out_channels": None, "kernel_size": 3, "stride": 1}, "in_channels", "out_channels",
        '''\
        class {cls}({nn}.Module):
            """Conv2d -> BatchNorm2d -> SiLU with 'same' padding."""

            def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1):
                super().__init__()
                self.conv = {nn}.Conv2d(
                    in_channels, out_channels, kernel_size, stride, padding=kernel_size // 2, bias=False
                )
                self.norm = {nn}.BatchNorm2d(out_channels)
                self.act = {nn}.SiLU()

            def forward(self, x):
                return self.act(self.norm(self.conv(x)))
        ''', layout="channels"),
    "SEBlock": Template(
        "SEBlock", "SE Block", "Squeeze-and-Excitation channel gate", {"channels": None, "reduction": 16},
        "channels", "channels",
        '''\
        class {cls}({nn}.Module):
            """Squeeze-and-Excitation: x * sigmoid(fc2(relu(fc1(avgpool(x)))))."""

            def __init__(self, channels: int, reduction: int = 16):
                super().__init__()
                hidden = max(1, channels // reduction)
                self.pool = {nn}.AdaptiveAvgPool2d(1)
                self.fc1 = {nn}.Conv2d(channels, hidden, 1)
                self.act = {nn}.ReLU()
                self.fc2 = {nn}.Conv2d(hidden, channels, 1)
                self.gate = {nn}.Sigmoid()

            def forward(self, x):
                return x * self.gate(self.fc2(self.act(self.fc1(self.pool(x)))))
        ''', layout="channels"),
}


_GROUPS = {"ResidualBlock": "MLP", "PreNormTransformer": "Transformer", "SwiGLUMLP": "MLP",
           "ConvNormAct": "Convolution", "SEBlock": "Convolution"}
TEMPLATES = {k: Template(**{**t.__dict__, "group": _GROUPS.get(k, t.group)}) for k, t in TEMPLATES.items()}


def _load_library() -> None:
    from archlens.editor.blocks import library

    for name, (title, desc, group, params, dim_in, dim_out, layout, body) in library().items():
        TEMPLATES[name] = Template(name, title, desc, params, dim_in, dim_out, body,
                                   "channels" if layout == "channels" else "last", group=group)


_load_library()


def template_for(block_type: str) -> Template | None:
    if block_type.startswith(TEMPLATE_PREFIX):
        return TEMPLATES.get(block_type[len(TEMPLATE_PREFIX):])
    return None


def render_class(t: Template, cls_name: str, nn_alias: str) -> str:
    return textwrap.dedent(t.body).format(nn=nn_alias, cls=cls_name).rstrip() + "\n"


_REGION = re.compile(r"^# archlens:managed:start (\w+)\s*$")


def managed_classes(text: str) -> dict[str, tuple[int, int]]:
    """Class name -> (start, end) line indexes (0-based, inclusive) of existing managed regions."""
    out: dict[str, tuple[int, int]] = {}
    lines = text.splitlines()
    start, name = None, None
    for i, ln in enumerate(lines):
        m = _REGION.match(ln.strip())
        if m:
            start, name = i, m.group(1)
        elif ln.strip().startswith("# archlens:managed:end") and start is not None and name:
            out[name] = (start, i)
            start, name = None, None
    return out


def ensure_template_class(text: str, t: Template, nn_alias: str, taken: set[str]) -> tuple[str, str]:
    """Return (new text, class name). Re-uses an identical managed class when present."""
    existing = managed_classes(text)
    lines = text.splitlines(keepends=True)
    for name, (a, b) in existing.items():
        body = "".join(lines[a + 1:b])
        base = re.sub(r"\d+$", "", name)
        if base == t.name and body.strip() == render_class(t, name, nn_alias).strip():
            return text, name
    name, k = t.name, 2
    while name in taken or name in existing:
        name, k = f"{t.name}{k}", k + 1
    nl = "\r\n" if "\r\n" in text else "\n"
    block = (
        f"# archlens:managed:start {name}{nl}"
        + render_class(t, name, nn_alias).replace("\n", nl)
        + f"# archlens:managed:end {name}{nl}"
    )
    stripped = text.rstrip("\r\n")
    if not stripped:
        raise EditError("cannot add a managed region to an empty file")
    # Keep a trailing `if __name__ == "__main__":` block last.
    m = re.search(r"^if __name__ == ['\"]__main__['\"]\s*:", text, flags=re.M)
    if m:
        head = text[:m.start()].rstrip("\r\n")
        return head + nl + nl + nl + block + nl + nl + text[m.start():], name
    return stripped + nl + nl + nl + block, name

"""Journal presets: neurips_pastel, okabe_ito (colorblind-safe), grayscale (print + hatching)."""

from __future__ import annotations

from dataclasses import dataclass, field

CATEGORY = {
    "Attention": "attention", "TransformerLayer": "attention", "TransformerStack": "attention",
    "Linear": "linear", "MatMul": "linear",
    "Conv": "conv", "ConvTranspose": "conv",
    "Norm": "norm", "BatchNorm": "norm",
    "Activation": "act", "Softmax": "act",
    "Embedding": "embed", "Parameter": "embed", "Buffer": "embed",
    "Pool": "pool", "Upsample": "pool", "Reshape": "pool", "Pad": "pool", "Concat": "merge",
    "Add": "merge", "Mul": "merge", "Sub": "merge", "Div": "merge",
    "Dropout": "reg", "Identity": "reg",
    "Input": "io", "Output": "io",
    "RNN": "attention",
}
CATEGORIES = ("attention", "linear", "conv", "norm", "act", "embed", "pool", "block", "reg", "merge", "io")


def category(op_type: str) -> str:
    return CATEGORY.get(op_type, "block")


def _tint(hex_color: str, amount: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    r, g, b = (round(c + (255 - c) * amount) for c in (r, g, b))
    return f"#{r:02X}{g:02X}{b:02X}"


@dataclass(frozen=True)
class Theme:
    name: str
    fills: dict[str, str]
    hatches: dict[str, str] = field(default_factory=dict)  # category -> diag|back|cross|horiz|vert
    stroke: str = "#3C3C3C"
    text: str = "#1A1A1A"
    edge: str = "#3C3C3C"
    skip: str = "#3C3C3C"
    frame: str = "#6E6E6E"
    callout: str = "#8A8A8A"
    stroke_width: float = 0.8
    edge_width: float = 0.8

    def fill(self, cat: str) -> str:
        return self.fills.get(cat, self.fills["block"])


NEURIPS_PASTEL = Theme(
    "neurips_pastel",
    fills={
        "attention": "#F7CFC9", "linear": "#CFE0F3", "conv": "#D3EBCB", "norm": "#FBE8BC",
        "act": "#E6DCF3", "embed": "#F8DAE9", "pool": "#D6EEF0", "block": "#EDE9E2",
        "reg": "#F0F0F0", "merge": "#FFFFFF", "io": "#FFFFFF",
    },
    skip="#5B5B5B",
)
_OI = {"orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
       "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7"}
OKABE_ITO = Theme(
    "okabe_ito",
    fills={
        "attention": _tint(_OI["vermillion"], 0.6), "linear": _tint(_OI["blue"], 0.65),
        "conv": _tint(_OI["green"], 0.6), "norm": _tint(_OI["yellow"], 0.45),
        "act": _tint(_OI["purple"], 0.55), "embed": _tint(_OI["orange"], 0.55),
        "pool": _tint(_OI["sky"], 0.55), "block": "#E4E4E4", "reg": "#F2F2F2",
        "merge": "#FFFFFF", "io": "#FFFFFF",
    },
    skip=_OI["blue"],
)
GRAYSCALE = Theme(
    "grayscale",
    fills={
        "attention": "#FFFFFF", "linear": "#FFFFFF", "conv": "#FFFFFF", "norm": "#E6E6E6",
        "act": "#F4F4F4", "embed": "#FFFFFF", "pool": "#FFFFFF", "block": "#D9D9D9",
        "reg": "#F7F7F7", "merge": "#FFFFFF", "io": "#FFFFFF",
    },
    hatches={"attention": "diag", "linear": "horiz", "conv": "cross", "embed": "back", "pool": "vert"},
    stroke="#000000", text="#000000", edge="#000000", skip="#000000", frame="#555555",
)
THEMES = {t.name: t for t in (NEURIPS_PASTEL, OKABE_ITO, GRAYSCALE)}


def get_theme(name: str) -> Theme:
    try:
        return THEMES[name]
    except KeyError:
        raise ValueError(f"unknown theme {name!r}; choose from {', '.join(THEMES)}") from None

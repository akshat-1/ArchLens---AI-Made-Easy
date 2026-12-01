"""Edit-page component palette (single source of truth for the frontend)."""

from __future__ import annotations

from typing import Any

from archlens.editor.managed_synth import TEMPLATE_PREFIX, TEMPLATES
from archlens.ir.schema import ArchIR


def _p(type_: str, params: dict[str, Any], dim_in: str | None = None, dim_out: str | None = None,
       layout: str = "last", label: str | None = None, hint: str = "") -> dict[str, Any]:
    return {"type": f"torch.nn.{type_}", "label": label or type_, "params": params, "dim_in": dim_in,
            "dim_out": dim_out, "layout": layout, "hint": hint}


PRIMITIVES = [
    _p("Linear", {"in_features": None, "out_features": None, "bias": True}, "in_features", "out_features"),
    _p("Conv1d", {"in_channels": None, "out_channels": None, "kernel_size": 3, "padding": 1}, "in_channels", "out_channels", "chan"),
    _p("Conv2d", {"in_channels": None, "out_channels": None, "kernel_size": 3, "padding": 1}, "in_channels", "out_channels", "chan"),
    _p("LayerNorm", {"normalized_shape": None}, "normalized_shape", "normalized_shape"),
    _p("RMSNorm", {"normalized_shape": None}, "normalized_shape", "normalized_shape"),
    _p("BatchNorm2d", {"num_features": None}, "num_features", "num_features", "chan"),
    _p("GroupNorm", {"num_groups": 8, "num_channels": None}, "num_channels", "num_channels", "chan"),
    _p("MultiheadAttention", {"embed_dim": None, "num_heads": 4, "batch_first": True}, "embed_dim", "embed_dim",
       hint="needs (q, k, v): insert via a Pre-Norm Transformer template for a single-input block"),
    _p("Dropout", {"p": 0.1}),
    _p("Embedding", {"num_embeddings": None, "embedding_dim": None}, None, "embedding_dim"),
    _p("MaxPool2d", {"kernel_size": 2}, layout="chan"),
    _p("AvgPool2d", {"kernel_size": 2}, layout="chan"),
    _p("AdaptiveAvgPool2d", {"output_size": 1}, layout="chan"),
    _p("ReLU", {}), _p("GELU", {}), _p("SiLU", {}), _p("Tanh", {}), _p("Sigmoid", {}),
    _p("Identity", {}),
]

ROUTING = [
    {**_p("Flatten", {"start_dim": 1}), "routing": "flatten"},
    {**_p("Unflatten", {"dim": 1, "unflattened_size": None}, label="Reshape"), "routing": "reshape"},
    {"type": "residual", "label": "Residual Add", "params": {}, "routing": "residual",
     "hint": "drop onto an edge together with a block: wraps it as x + f(x)"},
    {"type": "concat", "label": "Concat", "params": {}, "routing": "concat", "disabled": True,
     "hint": "multi-input wiring needs managed-region graph synthesis (planned)"},
]


def palette(ir: ArchIR | None) -> dict[str, Any]:
    templates = [
        {"type": TEMPLATE_PREFIX + t.name, "label": t.title, "params": dict(t.params), "dim_in": t.dim_in,
         "dim_out": t.dim_out, "layout": "chan" if t.layout == "channels" else "last", "hint": t.description}
        for t in TEMPLATES.values()
    ]
    repo = []
    if ir is not None:
        model_cls = ir.model_meta.class_name if ir.model_meta else None
        for rm in ir.repo_modules:
            if rm.name == model_cls:
                continue
            repo.append({"type": rm.class_ref, "label": rm.name, "params": {p: None for p in rm.init_params},
                         "dim_in": None, "dim_out": None, "layout": "last", "hint": f"{rm.file}:{rm.line_span[0]}"})
    return {"primitives": PRIMITIVES, "templates": templates, "routing": ROUTING, "repo": repo}

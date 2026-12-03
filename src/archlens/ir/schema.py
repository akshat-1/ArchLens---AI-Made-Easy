"""Frozen Unified Architecture IR (spec §5A).

Every analyzer, frontend view, exporter and CI diff tool is built against these models.
Bump ``IR_VERSION`` (and regenerate frontend types) on any change.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

IR_VERSION = "1.2.0"

Editability = Literal["editable", "params_only", "managed"]
NodeKind = Literal["module", "container", "op", "input", "output", "param"]
EdgeKind = Literal["data", "skip", "opaque"]
Provenance = Literal[
    "literal",  # a literal in source code (ref points at it)
    "config",  # a YAML/TOML/JSON config key (ref = file:line)
    "default_arg",  # a default value of a constructor argument
    "dataclass",  # a dataclass field default
    "argparse",  # an argparse default
    "expression",  # derived arithmetic over other values
    "unresolved",  # not statically traceable
]
Severity = Literal["error", "warning", "info"]
DiagCategory = Literal["ml_lint", "drift", "export", "structure", "env", "config", "weights", "profile"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SourceLoc(_Frozen):
    file: str
    line: int
    col: int = 0


class ParamValue(_Frozen):
    value: Any = None
    provenance: Provenance = "unresolved"
    ref: str | None = None
    expr: str | None = None  # source text of the expression that produced the value
    config_key: str | None = None  # dotted key path when provenance == "config"


class Tier2Metrics(_Frozen):
    param_count: int | None = None
    trainable: bool | None = None
    flops: int | None = None
    activation_bytes_fp16: int | None = None
    receptive_field: int | None = None
    input_shapes: list[list[int | str]] | None = None
    output_shapes: list[list[int | str]] | None = None
    bound: Literal["compute", "memory"] | None = None


class Tier3Weights(_Frozen):
    match_status: Literal["exact", "prefix_drift", "shape_mismatch", "missing", "orphan"] | None = None
    nan_count: int | None = None
    inf_count: int | None = None
    zero_count: int | None = None
    dead_unit_pct: float | None = None
    sparsity_pct: float | None = None
    l2_norm: float | None = None
    outlier_ratio: float | None = None
    spectral_norm: float | None = None
    condition_number: float | None = None
    effective_rank_ratio: float | None = None
    esd_alpha: float | None = None
    checkpoint_drift_rel: float | None = None
    checkpoint_cosine: float | None = None


class Tier4Profile(_Frozen):
    device: str | None = None
    fwd_ms: float | None = None
    bwd_ms: float | None = None
    peak_vram_bytes: int | None = None
    grad_l2_norm: float | None = None
    dead_activation_pct: float | None = None
    attention_entropy: float | None = None
    fp16_cosine_vs_fp32: float | None = None
    quant_int8_mse: float | None = None
    compile_graph_breaks: list[str] = Field(default_factory=list)
    onnx_max_abs_diff: float | None = None


class Node(_Frozen):
    id: str
    label: str
    op_type: str
    kind: NodeKind = "module"
    class_ref: str | None = None  # e.g. "torch.nn.Conv2d" or "model.Block"
    parent_group_id: str | None = None
    repeat_count: int = 1
    editability: Editability = "params_only"
    source_init: SourceLoc | None = None
    source_forward: SourceLoc | None = None
    params_spec: dict[str, ParamValue] = Field(default_factory=dict)
    static_param_count: int | None = None  # Tier 1 estimate for one instance (incl. children)
    tier2_metrics: Tier2Metrics | None = None
    tier3_weights: Tier3Weights | None = None
    tier4_profile: Tier4Profile | None = None


class Edge(_Frozen):
    id: str
    source: str
    target: str
    kind: EdgeKind = "data"
    tensor_shape: list[int | str] | None = None
    dtype: str | None = None


class ModelMeta(_Frozen):
    class_name: str
    file_path: str
    line_span: tuple[int, int]
    framework: Literal["pytorch", "tensorflow", "jax"] = "pytorch"
    total_params: int | None = None
    trainable_params: int | None = None
    total_flops: int | None = None


class ParamGroupSpec(_Frozen):
    params_expr: str
    filter_expr: str | None = None
    overrides: dict[str, ParamValue] = Field(default_factory=dict)


class OptimizerSpec(_Frozen):
    name: str  # e.g. "AdamW"
    class_ref: str
    var: str | None = None
    file: str
    line: int
    args: dict[str, ParamValue] = Field(default_factory=dict)
    param_groups: list[ParamGroupSpec] = Field(default_factory=list)


class SchedulerSpec(_Frozen):
    name: str
    class_ref: str
    var: str | None = None
    optimizer_var: str | None = None
    file: str
    line: int
    args: dict[str, ParamValue] = Field(default_factory=dict)
    curve: list[tuple[int, float]] | None = None  # analytical (step, lr) samples
    curve_note: str | None = None


class LossTerm(_Frozen):
    weight: ParamValue | None = None
    term: str


class LossSpec(_Frozen):
    name: str
    class_ref: str | None = None
    var: str | None = None
    file: str
    line: int
    args: dict[str, ParamValue] = Field(default_factory=dict)
    terms: list[LossTerm] = Field(default_factory=list)  # for composite losses


class AmpConfig(_Frozen):
    enabled: bool = False
    dtype: str | None = None
    device_type: str | None = None
    grad_scaler: bool = False
    file: str | None = None
    line: int | None = None


class GradClip(_Frozen):
    kind: Literal["norm", "value"]
    value: ParamValue
    file: str
    line: int


class FrozenModule(_Frozen):
    target: str  # attribute path (or "<all>")
    file: str
    line: int


class TrainingRecipe(_Frozen):
    optimizers: list[OptimizerSpec] = Field(default_factory=list)
    schedulers: list[SchedulerSpec] = Field(default_factory=list)
    losses: list[LossSpec] = Field(default_factory=list)
    amp_config: AmpConfig = Field(default_factory=AmpConfig)
    grad_clip: GradClip | None = None
    frozen_modules: list[FrozenModule] = Field(default_factory=list)


class Diagnostic(_Frozen):
    id: str
    severity: Severity
    category: DiagCategory
    code: str
    node_id: str | None = None
    file: str | None = None
    line: int | None = None
    message: str
    suggestion: str | None = None


class RepoModule(_Frozen):
    """An ``nn.Module`` subclass discovered in the repo (Edit palette: repo blocks)."""

    class_ref: str
    name: str
    file: str
    line_span: tuple[int, int]
    init_params: list[str] = Field(default_factory=list)
    has_forward: bool = True


class ArchIR(_Frozen):
    ir_version: str = IR_VERSION
    repo_hash: str
    active_tiers: list[int] = Field(default_factory=lambda: [1])
    model_meta: ModelMeta | None = None
    nodes: list[Node] = Field(default_factory=list)
    edges: list[Edge] = Field(default_factory=list)
    training_recipe: TrainingRecipe = Field(default_factory=TrainingRecipe)
    diagnostics: list[Diagnostic] = Field(default_factory=list)
    repo_modules: list[RepoModule] = Field(default_factory=list)

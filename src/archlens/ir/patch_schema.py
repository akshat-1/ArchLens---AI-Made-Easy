"""Frozen declarative Edit Patch & Verification schemas (spec §5B).

The frontend never synthesizes Python: it submits an ordered transaction of operations.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

PATCH_VERSION = "1.0.0"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class UpdateParamOp(_Frozen):
    op: Literal["UPDATE_PARAM"] = "UPDATE_PARAM"
    node_id: str
    param: str
    value: Any
    # config_global: edit the shared config key; detach_literal: hardcode at the call site;
    # literal: value already lives in a literal (default).
    scope: Literal["config_global", "detach_literal", "literal"] = "literal"


class InsertBlockOnEdgeOp(_Frozen):
    op: Literal["INSERT_BLOCK_ON_EDGE"] = "INSERT_BLOCK_ON_EDGE"
    edge_id: str
    block_type: str  # fully qualified, e.g. "torch.nn.LayerNorm" or "model.MyBlock"
    attr_name: str | None = None  # auto-generated collision-free if None
    params: dict[str, Any] = Field(default_factory=dict)
    wrap_residual: bool = False


class DeleteBlockOp(_Frozen):
    op: Literal["DELETE_BLOCK"] = "DELETE_BLOCK"
    node_id: str
    rewire_bypass: bool = True


class ReorderContainerOp(_Frozen):
    op: Literal["REORDER_CONTAINER"] = "REORDER_CONTAINER"
    container_node_id: str
    child_order: list[str]


EditOperation = Annotated[
    UpdateParamOp | InsertBlockOnEdgeOp | DeleteBlockOp | ReorderContainerOp,
    Field(discriminator="op"),
]


class EditPatch(_Frozen):
    base_repo_hash: str
    operations: list[EditOperation] = Field(min_length=1)
    run_empirical_benchmark: bool = False


StageName = Literal["rules", "static_patch", "shape_check", "empirical_benchmark", "diff_preview"]


class StageResult(_Frozen):
    stage: int = Field(ge=1, le=5)
    name: StageName
    status: Literal["passed", "failed", "skipped", "warning"]
    messages: list[str] = Field(default_factory=list)


class FileDiff(_Frozen):
    file: str
    unified_diff: str
    before_sha256: str
    after_sha256: str


class VerificationDeltas(_Frozen):
    params_before: int | None = None
    params_after: int | None = None
    vram_bytes_before: int | None = None
    vram_bytes_after: int | None = None
    lints_added: list[str] = Field(default_factory=list)
    lints_resolved: list[str] = Field(default_factory=list)


class VerificationReport(_Frozen):
    ok: bool
    base_repo_hash: str
    new_repo_hash: str | None = None
    stages: list[StageResult] = Field(default_factory=list)
    diffs: list[FileDiff] = Field(default_factory=list)
    deltas: VerificationDeltas = Field(default_factory=VerificationDeltas)
    dirty_files: list[str] = Field(default_factory=list)  # git-dirty warning

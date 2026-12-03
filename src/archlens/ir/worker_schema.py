"""Host-side validation of subprocess worker responses (the worker itself is stdlib-only)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class _Loose(BaseModel):
    # Forward compatible: newer workers may add fields.
    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class WorkerError(_Loose):
    type: str = "Error"
    message: str = ""
    missing_module: str | None = None
    traceback: str | None = None
    module: str | None = None


class WorkerResponse(_Loose):
    protocol: int = 1
    status: Literal["ok", "partial", "error"]
    warnings: list[str] = Field(default_factory=list)
    payload: dict[str, Any] = Field(default_factory=dict)
    timing_ms: float = 0.0
    error: WorkerError | None = None


# ----------------------------------------------------------------------------- Tier 2 payload
class CallRecord(_Loose):
    in_: list[list[int]] = Field(default_factory=list, alias="in")
    out: list[list[int]] = Field(default_factory=list)
    dtype: str | None = None
    flops: int = 0
    act_bytes_fp16: int = 0
    rf: int | None = None


class ModuleRecord(_Loose):
    type: str
    class_ref: str
    params: int = 0
    trainable: int = 0
    leaf: bool = False
    calls: list[CallRecord] = Field(default_factory=list)
    n_calls: int = 0


class Construction(_Loose):
    device: str = "meta"
    all_params_meta: bool = False
    param_tensors: int = 0
    real_storage_bytes: int = 0
    cuda_memory_allocated: int = 0


class InputSpec(_Loose):
    name: str
    shape: list[int] | None = None
    dtype: str | None = None
    source: str = "inferred"
    fields: dict[str, Any] | None = None


class SweepEntry(_Loose):
    size: int
    ok: bool
    error: str | None = None
    module: str | None = None


class Tier2Payload(_Loose):
    worker_version: str
    torch_version: str = ""  # PyTorch worker; the TF / JAX workers fill framework_version instead
    framework: Literal["pytorch", "tensorflow", "jax"] = "pytorch"
    framework_version: str = ""
    construction: Construction
    modules: dict[str, ModuleRecord]
    total_params: int
    trainable_params: int
    total_flops: int | None = None
    inputs: list[InputSpec] = Field(default_factory=list)
    outputs: list[list[int]] = Field(default_factory=list)
    sweep: list[SweepEntry] = Field(default_factory=list)
    forward_ok: bool = False
    state_shapes: dict[str, list[int]] = Field(default_factory=dict)  # model.state_dict() key -> shape
    partial_forward: bool = False  # stopped at data-dependent routing; calls recorded up to there
    forward_error: WorkerError | None = None

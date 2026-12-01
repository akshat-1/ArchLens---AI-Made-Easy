"""DeviceBackend with a mocked torch.cuda (no GPU, no torch needed) + backend selection."""

from __future__ import annotations

import types

import pytest

from archlens._wire.device_backend import CudaBackend, DeviceBackend, get_backend

pytestmark = pytest.mark.notorch


class _Event:
    clock = 0.0

    def __init__(self, enable_timing: bool = False):
        self.t = None

    def record(self) -> None:
        _Event.clock += 2.5
        self.t = _Event.clock

    def synchronize(self) -> None:
        pass

    def elapsed_time(self, other: _Event) -> float:
        return other.t - self.t


def fake_torch(cuda: bool = True, mps: bool = False):
    stats = {"alloc": 1000, "peak": 1000, "reset": 0, "sync": 0, "empty": 0}

    class OOM(RuntimeError):
        pass

    def max_alloc(i=0):
        return stats["peak"]

    def reset(i=0):
        stats["reset"] += 1
        stats["peak"] = stats["alloc"]

    cuda_mod = types.SimpleNamespace(
        is_available=lambda: cuda, Event=_Event, synchronize=lambda i=0: stats.__setitem__("sync", stats["sync"] + 1),
        reset_peak_memory_stats=reset, max_memory_allocated=max_alloc, memory_allocated=lambda i=0: stats["alloc"],
        get_device_properties=lambda i: types.SimpleNamespace(name="Fake GPU", total_memory=8 << 30),
        empty_cache=lambda: stats.__setitem__("empty", stats["empty"] + 1), OutOfMemoryError=OOM,
        is_bf16_supported=lambda: False, memory=types.SimpleNamespace(),
    )
    t = types.SimpleNamespace(cuda=cuda_mod, device=lambda name: f"dev({name})", bfloat16="bf16", float16="fp16",
                              backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps)))
    return t, stats, OOM


def test_auto_picks_cuda_and_events_time_kernels():
    t, stats, _ = fake_torch()
    be = get_backend("auto", torch=t)
    assert isinstance(be, CudaBackend) and be.name == "cuda:0"
    assert be.describe() == {"kind": "cuda", "name": "cuda:0", "label": "Fake GPU", "total_bytes": 8 << 30}
    with be.timer() as tm:
        pass
    assert tm.ms == pytest.approx(2.5)  # end.record - start.record on CUDA events
    assert stats["sync"] >= 1


def test_cuda_peak_is_relative_to_what_was_allocated_before():
    t, stats, _ = fake_torch()
    be = get_backend("cuda:0", torch=t)

    def work():
        stats["peak"] = 5000  # a transient 4000-byte spike during the call
        return "ok"

    res, peak = be.measure_peak(work)
    assert res == "ok" and peak == 4000 and stats["reset"] == 1
    assert be.total_bytes() == 8 << 30


def test_oom_detection_and_autocast_dtype():
    t, _, OOM = fake_torch()
    be = get_backend("cuda", torch=t)
    assert be.is_oom(OOM("boom")) and be.is_oom(RuntimeError("CUDA out of memory. Tried to allocate"))
    assert not be.is_oom(ValueError("shape mismatch"))
    assert be.autocast_dtype() == "fp16"  # no bf16 on this (fake) GPU


def test_cpu_fallbacks():
    t, _, _ = fake_torch(cuda=False)
    be = get_backend("cuda", torch=t)  # asked for CUDA, none available -> CPU, never a crash
    assert type(be) is DeviceBackend and be.name == "cpu" and be.allocated_bytes() == 0
    assert get_backend("auto", torch=t).kind == "cpu"
    assert get_backend("cpu", torch=fake_torch(cuda=True)[0]).kind == "cpu"
    with be.timer() as tm:
        sum(range(10000))
    assert tm.ms > 0

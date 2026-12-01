"""Device abstraction for Tier 3/4 workers (STDLIB + torch only: runs in the user's interpreter).

Every CUDA-specific call (events, memory statistics, allocator history, OOM detection) lives here,
behind one small interface, so workers run unchanged on CPU (CI, laptops) and on GPUs, and the
CUDA paths can be unit-tested with a mocked ``torch.cuda``.

    be = get_backend("auto")          # cuda > mps > cpu
    with be.timer() as t:             # CUDA events on GPU, perf_counter + sync elsewhere
        model(x)
    t.ms
    be.reset_peak(); ...; be.peak_bytes()
"""

from __future__ import annotations

import time
import tracemalloc
from typing import Any


class Timer:
    def __init__(self, backend: DeviceBackend):
        self.backend = backend
        self.ms = 0.0
        self._start: Any = None
        self._end: Any = None
        self._t0 = 0.0

    def __enter__(self) -> Timer:
        self.backend.synchronize()
        self._start, self._end = self.backend.event_pair()
        if self._start is not None:
            self._start.record()
        else:
            self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._end is not None:
            self._end.record()
            self._end.synchronize()
            self.ms = float(self._start.elapsed_time(self._end))
        else:
            self.backend.synchronize()
            self.ms = (time.perf_counter() - self._t0) * 1000.0


class DeviceBackend:
    """CPU behaviour; subclasses override the device-specific bits."""

    kind = "cpu"

    def __init__(self, torch: Any, index: int = 0):
        self.torch = torch
        self.index = index
        self._cpu_peak = 0
        self._tracing = False

    # ---- identity
    @property
    def device(self) -> Any:
        return self.torch.device(self.name)

    @property
    def name(self) -> str:
        return "cpu"

    def describe(self) -> dict[str, Any]:
        return {"kind": self.kind, "name": self.name, "label": "CPU", "total_bytes": None}

    # ---- timing
    def synchronize(self) -> None:
        pass

    def event_pair(self) -> tuple[Any, Any]:
        return None, None

    def timer(self) -> Timer:
        return Timer(self)

    # ---- memory
    def reset_peak(self) -> None:
        """Start a peak measurement.

        Linux: the kernel's resident-set high-water mark, reset via ``/proc/self/clear_refs``
        (a real measurement of torch's CPU allocator). Elsewhere: tracemalloc for Python-side
        allocations plus the tensor bytes callers report through :meth:`note_bytes`."""
        self._cpu_peak = 0
        self._rss_base = _rss_reset()
        if self._rss_base is None:
            if not tracemalloc.is_tracing():
                tracemalloc.start()
                self._tracing = True
            tracemalloc.reset_peak()

    def note_bytes(self, n: int) -> None:
        self._cpu_peak = max(self._cpu_peak, int(n))

    def peak_bytes(self) -> int:
        if getattr(self, "_rss_base", None) is not None:
            hwm = _proc_status("VmHWM")
            if hwm is not None:
                return max(0, hwm - self._rss_base)
        py_peak = tracemalloc.get_traced_memory()[1] if tracemalloc.is_tracing() else 0
        if self._tracing:
            tracemalloc.stop()
            self._tracing = False
        return int(self._cpu_peak + py_peak)

    @property
    def measures_memory(self) -> bool:
        return True

    def measure_peak(self, fn: Any) -> tuple[Any, int]:
        """Run ``fn()``; return (its result, peak bytes *allocated during the call* by torch).

        CPU: torch's profiler allocation events (exact per tensor, immune to the C allocator
        keeping freed pages mapped, which makes RSS-based numbers drift)."""
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CPU], profile_memory=True, record_shapes=False) as prof:
            res = fn()
        try:
            evs = [e for e in prof.profiler.kineto_results.events() if e.name() == "[memory]"]
            cpu = self.torch.autograd.DeviceType.CPU
            cur = peak = 0
            for e in sorted(evs, key=lambda e: e.start_ns()):
                if e.device_type() == cpu:
                    cur += e.nbytes()
                    peak = max(peak, cur)
        except Exception:  # noqa: BLE001 - older torch: fall back to per-op self usage
            cur = peak = 0
            for e in sorted(prof.events(), key=lambda e: e.time_range.start):
                cur += e.self_cpu_memory_usage
                peak = max(peak, cur)
        return res, int(peak)

    def resident_bytes(self, model: Any) -> int:
        """Bytes held before a step starts (parameters + buffers)."""
        return int(sum(t.numel() * t.element_size() for t in [*model.parameters(), *model.buffers()]))

    def allocated_bytes(self) -> int:
        return 0

    def total_bytes(self) -> int | None:
        return None

    def empty_cache(self) -> None:
        import gc

        gc.collect()

    def start_history(self) -> bool:
        return False

    def stop_history(self) -> list[dict[str, Any]]:
        return []

    # ---- failures
    def is_oom(self, exc: BaseException) -> bool:
        return isinstance(exc, MemoryError) or "out of memory" in str(exc).lower()

    def autocast_dtype(self) -> Any:
        return self.torch.bfloat16


def _proc_status(field: str) -> int | None:
    try:
        with open("/proc/self/status", encoding="ascii") as f:
            for line in f:
                if line.startswith(field + ":"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def _rss_reset() -> int | None:
    """Reset the peak-RSS counter (Linux >= 4.0); returns the current RSS as the baseline."""
    try:
        with open("/proc/self/clear_refs", "w", encoding="ascii") as f:
            f.write("5")
    except OSError:
        return None
    return _proc_status("VmRSS")


class CudaBackend(DeviceBackend):
    kind = "cuda"

    @property
    def name(self) -> str:
        return f"cuda:{self.index}"

    def describe(self) -> dict[str, Any]:
        props = self.torch.cuda.get_device_properties(self.index)
        return {"kind": "cuda", "name": self.name, "label": getattr(props, "name", "CUDA"),
                "total_bytes": int(getattr(props, "total_memory", 0)) or None}

    def synchronize(self) -> None:
        self.torch.cuda.synchronize(self.index)

    def event_pair(self) -> tuple[Any, Any]:
        ev = self.torch.cuda.Event
        return ev(enable_timing=True), ev(enable_timing=True)

    def reset_peak(self) -> None:
        self.torch.cuda.reset_peak_memory_stats(self.index)

    def note_bytes(self, n: int) -> None:  # the allocator already sees every tensor
        pass

    @property
    def measures_memory(self) -> bool:
        return True

    def measure_peak(self, fn: Any) -> tuple[Any, int]:
        self.synchronize()
        base = self.allocated_bytes()
        self.reset_peak()
        res = fn()
        self.synchronize()
        return res, max(0, self.peak_bytes() - base)

    def resident_bytes(self, model: Any) -> int:
        return self.allocated_bytes()

    def peak_bytes(self) -> int:
        return int(self.torch.cuda.max_memory_allocated(self.index))

    def allocated_bytes(self) -> int:
        return int(self.torch.cuda.memory_allocated(self.index))

    def total_bytes(self) -> int | None:
        return int(self.torch.cuda.get_device_properties(self.index).total_memory)

    def empty_cache(self) -> None:
        import gc

        gc.collect()
        self.torch.cuda.empty_cache()

    def start_history(self) -> bool:
        rec = getattr(self.torch.cuda.memory, "_record_memory_history", None)
        if rec is None:
            return False
        try:
            rec(max_entries=20000)
            return True
        except Exception:  # noqa: BLE001 - optional diagnostics only
            return False

    def stop_history(self) -> list[dict[str, Any]]:
        """Compact (time-ordered) allocated-bytes trace from the allocator history."""
        mem = self.torch.cuda.memory
        try:
            snap = mem._snapshot()
            mem._record_memory_history(enabled=None)
        except Exception:  # noqa: BLE001
            return []
        out, cur = [], 0
        for trace in snap.get("device_traces", [])[self.index:self.index + 1]:
            for ev in trace:
                if ev.get("action") == "alloc":
                    cur += int(ev.get("size", 0))
                elif ev.get("action") == "free_completed":
                    cur -= int(ev.get("size", 0))
                else:
                    continue
                out.append({"bytes": cur})
        step = max(1, len(out) // 400)
        return out[::step]

    def is_oom(self, exc: BaseException) -> bool:
        oom = getattr(self.torch.cuda, "OutOfMemoryError", None)
        return (oom is not None and isinstance(exc, oom)) or "out of memory" in str(exc).lower()

    def autocast_dtype(self) -> Any:
        bf16 = getattr(self.torch.cuda, "is_bf16_supported", lambda: False)()
        return self.torch.bfloat16 if bf16 else self.torch.float16


class MpsBackend(DeviceBackend):
    kind = "mps"

    @property
    def name(self) -> str:
        return "mps"

    def describe(self) -> dict[str, Any]:
        return {"kind": "mps", "name": "mps", "label": "Apple MPS", "total_bytes": None}

    def synchronize(self) -> None:
        self.torch.mps.synchronize()

    def allocated_bytes(self) -> int:
        return int(self.torch.mps.current_allocated_memory())

    def reset_peak(self) -> None:
        self._cpu_peak = self.allocated_bytes()

    def note_bytes(self, n: int) -> None:
        self._cpu_peak = max(self._cpu_peak, self.allocated_bytes())

    def peak_bytes(self) -> int:
        return int(max(self._cpu_peak, self.allocated_bytes()))

    def empty_cache(self) -> None:
        self.torch.mps.empty_cache()

    def measure_peak(self, fn: Any) -> tuple[Any, int]:  # MPS has no peak counter: end-of-call delta
        self.synchronize()
        base = self.allocated_bytes()
        res = fn()
        self.synchronize()
        return res, max(0, self.allocated_bytes() - base)

    def resident_bytes(self, model: Any) -> int:
        return self.allocated_bytes()

    def autocast_dtype(self) -> Any:
        return self.torch.float16


def get_backend(want: str = "auto", torch: Any = None) -> DeviceBackend:
    """``auto`` | ``cpu`` | ``cuda`` | ``cuda:N`` | ``mps`` -> backend (falls back to CPU)."""
    if torch is None:
        import torch as _torch

        torch = _torch
    want = (want or "auto").lower()
    cuda_ok = bool(getattr(torch, "cuda", None)) and torch.cuda.is_available()
    if want.startswith("cuda") or (want == "auto" and cuda_ok):
        if cuda_ok:
            idx = int(want.split(":", 1)[1]) if ":" in want else 0
            return CudaBackend(torch, idx)
        return DeviceBackend(torch)
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    mps_ok = bool(mps) and mps.is_available()
    if want in ("mps", "auto") and mps_ok:
        return MpsBackend(torch)
    return DeviceBackend(torch)

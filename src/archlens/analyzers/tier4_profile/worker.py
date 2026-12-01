"""Tier 4 worker: real execution on the user's device (CPU fallback for everything).

    python -m archlens.analyzers.tier4_profile.worker --request req.json --response res.json

STDLIB + torch only (``onnx`` / ``onnxruntime`` are used when installed). All device-specific
calls go through :mod:`archlens._wire.device_backend`.

Tasks (``request["tasks"]``), each independent; one failing never sinks the others:

* ``profile``  warmed-up forward/backward timing per module, peak memory, CUDA allocator timeline
* ``batch``    max batch size search (real OOM on GPU; measured-memory extrapolation on CPU) and
               activation-checkpointing candidates (measured step time vs memory)
* ``stress``   1-5 real training steps: per-module gradient norms, dead activations, attention
               entropy, plus FP32 vs BF16/FP16 per-module divergence
* ``quant``    per-layer INT8 / INT4 / FP8 fake-quant output drift -> mixed-precision keep-list
* ``compile``  ``torch._dynamo.explain`` graph breaks + ONNX export with onnxruntime check
* ``erf``      effective receptive field (gradient of the centre output pixel w.r.t. the input)
"""

from __future__ import annotations

import math
import os
import statistics
import tempfile
import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Any

from archlens._wire.protocol import Ctx, run_worker

WORKER_VERSION = "4.0"
ACT_NAMES = ("ReLU", "ReLU6", "LeakyReLU", "GELU", "SiLU", "Mish", "ELU", "SELU", "Hardswish", "Softplus", "PReLU")
ALL_TASKS = ("profile", "batch", "stress", "quant", "compile", "erf")


# ----------------------------------------------------------------------------- setup
def _seed(torch: Any, s: int = 0) -> None:
    torch.manual_seed(s)


def make_inputs(torch: Any, specs: list[dict[str, Any]], dev: Any, batch: int | None = None,
                int_high: int = 2) -> dict[str, Any]:
    """Real tensors (random floats, small ints) from the Tier 2 input specs."""

    def one(shape: list[int], dt: str) -> Any:
        shape = list(shape)
        if batch is not None and shape:
            shape[0] = batch
        dtype = getattr(torch, dt or "float32")
        if dtype == torch.float32 and torch.get_default_dtype() != torch.float32:
            dtype = torch.get_default_dtype()
        if dtype.is_floating_point:
            return torch.randn(shape, dtype=dtype, device=dev)
        if dtype == torch.bool:
            return torch.ones(shape, dtype=dtype, device=dev)
        return torch.randint(0, max(1, int_high), shape, dtype=dtype, device=dev)

    out: dict[str, Any] = {}
    for s in specs:
        if s.get("fields"):
            out[s["name"]] = {k: one(v["shape"], v["dtype"]) for k, v in s["fields"].items()}
        else:
            out[s["name"]] = one(s["shape"], s["dtype"])
    return out


def build_model(ctx: Ctx, dev: Any) -> Any:
    import torch

    from archlens.analyzers.tier2_meta.worker import decode, import_entry

    req = ctx.request
    dd = req.get("default_dtype")
    if dd and isinstance(getattr(torch, dd, None), torch.dtype):
        torch.set_default_dtype(getattr(torch, dd))
    os.chdir(req["repo_root"])
    cls = import_entry(req["repo_root"], req["entry"]["module"], req["entry"]["class"])
    args = decode(req.get("init_args") or [])
    kwargs = decode(req.get("init_kwargs") or {})
    _seed(torch, 0)
    with torch.device(dev):
        model = cls(*args, **kwargs)
    return model.to(dev)


def load_weights(ctx: Ctx, model: Any) -> dict[str, Any] | None:
    req = ctx.request
    if not req.get("weights"):
        return None
    from archlens.analyzers.tier3_weights.worker import load_checkpoint

    _, keys, _, get = load_checkpoint(req["weights"], bool(req.get("allow_unsafe_pickle")))
    tf = req.get("weights_transform") or {}
    sd = {}
    for k in keys:
        mk = k
        if tf.get("strip") and mk.startswith(tf["strip"]):
            mk = mk[len(tf["strip"]):]
        sd[tf.get("add", "") + mk] = get(k)
    res = model.load_state_dict(sd, strict=False)
    return {"path": req["weights"], "missing": len(res.missing_keys), "unexpected": len(res.unexpected_keys)}


def scalar_loss(torch: Any, out: Any) -> Any:
    """A differentiable scalar from any output structure (mean of every float tensor)."""
    parts: list[Any] = []

    def walk(o: Any, depth: int = 0) -> None:
        if depth > 4:
            return
        if isinstance(o, torch.Tensor):
            if o.is_floating_point() and o.requires_grad:
                parts.append(o.float().pow(2).mean())
        elif isinstance(o, list | tuple):
            for x in o:
                walk(x, depth + 1)
        elif isinstance(o, dict):
            for x in o.values():
                walk(x, depth + 1)
        elif hasattr(o, "__dataclass_fields__"):
            for f in o.__dataclass_fields__:
                walk(getattr(o, f, None), depth + 1)
    walk(out)
    if not parts:
        raise RuntimeError("forward() returned no differentiable float tensor")
    return sum(parts)


def first_tensor(torch: Any, out: Any) -> Any:
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, list | tuple):
        for x in out:
            t = first_tensor(torch, x)
            if t is not None:
                return t
    if isinstance(out, dict):
        for x in out.values():
            t = first_tensor(torch, x)
            if t is not None:
                return t
    if hasattr(out, "__dataclass_fields__"):
        for f in out.__dataclass_fields__:
            t = first_tensor(torch, getattr(out, f, None))
            if t is not None:
                return t
    return None


def _tensors(torch: Any, o: Any) -> list[Any]:
    if isinstance(o, torch.Tensor):
        return [o]
    if isinstance(o, list | tuple):
        return [t for x in o for t in _tensors(torch, x)]
    if isinstance(o, dict):
        return [t for x in o.values() for t in _tensors(torch, x)]
    return []


def _nbytes(torch: Any, o: Any) -> int:
    return sum(t.numel() * t.element_size() for t in _tensors(torch, o))


class Hooks:
    """Forward pre/post hooks on every module with a name stack (for attribution)."""

    def __init__(self, model: Any, pre: Any = None, post: Any = None):
        self.names = {id(m): n for n, m in model.named_modules()}
        self.stack: list[str] = []
        self._pre, self._post = pre, post
        self.handles = []
        for m in model.modules():
            self.handles.append(m.register_forward_pre_hook(self._on_pre))
            self.handles.append(m.register_forward_hook(self._on_post))

    def _on_pre(self, m: Any, args: Any) -> None:
        name = self.names.get(id(m), "?")
        self.stack.append(name)
        if self._pre:
            self._pre(name, m, args)

    def _on_post(self, m: Any, args: Any, out: Any) -> None:
        name = self.names.get(id(m), "?")
        if self.stack:
            self.stack.pop()
        if self._post:
            self._post(name, m, args, out)

    def current(self) -> str:
        return self.stack[-1] if self.stack else ""

    def remove(self) -> None:
        for h in self.handles:
            h.remove()


@contextmanager
def _budget(seconds: float):
    yield time.monotonic() + seconds


# ----------------------------------------------------------------------------- profile
def task_profile(torch: Any, model: Any, kw: dict[str, Any], be: Any, req: dict[str, Any], ctx: Ctx) -> dict[str, Any]:
    warmup, iters = int(req.get("warmup", 2)), int(req.get("iters", 5))
    model.eval()
    params = [p for p in model.parameters()]
    param_bytes = sum(p.numel() * p.element_size() for p in params)
    with torch.no_grad():
        for _ in range(warmup):
            model(**kw)
    fwd = []
    with torch.no_grad():
        for _ in range(iters):
            with be.timer() as t:
                model(**kw)
            fwd.append(t.ms)
    # forward + backward (grad enabled, eval-mode numerics so dropout does not add noise)
    bwd, step = [], []
    can_backward = any(p.requires_grad for p in params)
    if can_backward:
        for _ in range(warmup):  # first backward pays kernel selection / autograd setup
            scalar_loss(torch, model(**kw)).backward()
            model.zero_grad(set_to_none=True)
        for _ in range(max(1, iters // 2)):
            model.zero_grad(set_to_none=True)
            with be.timer() as t_all:
                out = model(**kw)
                loss = scalar_loss(torch, out)
                with be.timer() as t_b:
                    loss.backward()
            bwd.append(t_b.ms)
            step.append(t_all.ms)
    # per-module inclusive forward time + retained-activation bytes (one hooked pass)
    rows: dict[str, dict[str, Any]] = defaultdict(lambda: {"fwd_ms": 0.0, "calls": 0, "mem_bytes": 0})
    starts: dict[str, list[Any]] = defaultdict(list)
    pending: list[tuple[str, Any, Any]] = []

    def pre(name: str, m: Any, args: Any) -> None:
        if be.kind == "cuda":
            a, b = be.event_pair()
            a.record()
            starts[name].append((a, b, be.allocated_bytes()))
        else:
            starts[name].append((time.perf_counter(), None, 0))

    def post(name: str, m: Any, args: Any, out: Any) -> None:
        if not starts[name]:
            return
        a, b, alloc0 = starts[name].pop()
        r = rows[name]
        r["calls"] += 1
        if be.kind == "cuda":
            b.record()
            pending.append((name, a, b))
            r["mem_bytes"] += max(0, be.allocated_bytes() - alloc0)
        else:
            r["fwd_ms"] += (time.perf_counter() - a) * 1000.0
            r["mem_bytes"] += _nbytes(torch, out)

    model.zero_grad(set_to_none=True)
    resident = be.resident_bytes(model)
    passes: list[dict[str, float]] = []
    hooks = Hooks(model, pre, post)
    try:
        with torch.no_grad():
            for _ in range(3):  # median of 3 hooked passes: one-off stalls don't make a layer "slow"
                for r in rows.values():
                    r["fwd_ms"], r["calls"], r["mem_bytes"] = 0.0, 0, 0
                pending.clear()
                model(**kw)
                be.synchronize()
                for name, a, b in pending:
                    rows[name]["fwd_ms"] += float(a.elapsed_time(b))
                passes.append({n: r["fwd_ms"] / max(1, r["calls"]) for n, r in rows.items()})
    finally:
        hooks.remove()
    for n, r in rows.items():
        r["fwd_ms"] = statistics.median(p.get(n, 0.0) for p in passes) * max(1, r["calls"])
    history = be.start_history() if req.get("memory_timeline", True) else False

    def fwd_bwd() -> None:
        o = model(**kw)
        if can_backward:
            scalar_loss(torch, o).backward()

    _, extra = be.measure_peak(fwd_bwd)
    timeline = be.stop_history() if history else []
    peak = resident + extra
    model.zero_grad(set_to_none=True)
    modules = {n: {"fwd_ms": round(r["fwd_ms"] / max(1, r["calls"]), 4), "calls": r["calls"],
                   "mem_bytes": int(r["mem_bytes"] / max(1, r["calls"]))} for n, r in rows.items()}
    med = statistics.median
    return {
        "fwd_ms": round(med(fwd), 4), "fwd_ms_all": [round(x, 4) for x in fwd],
        "bwd_ms": round(med(bwd), 4) if bwd else None, "step_ms": round(med(step), 4) if step else None,
        "peak_bytes": int(peak), "resident_bytes": int(resident), "activation_bytes": int(extra),
        "param_bytes": int(param_bytes), "memory_measured": be.measures_memory,
        "modules": modules, "timeline": timeline, "hooked_note": "per-module times include hook overhead",
    }


# ----------------------------------------------------------------------------- batch solver
def _step(torch: Any, model: Any, kw: dict[str, Any], be: Any) -> tuple[float, int]:
    """(step ms, peak bytes incl. resident weights) of one forward+backward training step."""

    def run() -> None:
        scalar_loss(torch, model(**kw)).backward()

    model.zero_grad(set_to_none=True)
    be.empty_cache()
    resident = be.resident_bytes(model)
    if be.kind == "cuda":  # the allocator's peak counter is free: one run measures both
        with be.timer() as t:
            _, extra = be.measure_peak(run)
    else:  # the CPU memory profiler slows the run down: time a clean run separately
        with be.timer() as t:
            run()
        model.zero_grad(set_to_none=True)
        _, extra = be.measure_peak(run)
    model.zero_grad(set_to_none=True)
    return t.ms, resident + extra


def _phys_bytes() -> int | None:
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        return None


def task_batch(torch: Any, model: Any, specs: list[dict[str, Any]], be: Any, req: dict[str, Any],
               ctx: Ctx) -> dict[str, Any]:
    model.train()
    b0 = int(next((s["shape"][0] for s in specs if s.get("shape")), 1) or 1)
    cap = int(req.get("max_batch", 4096))
    deadline = time.monotonic() + float(req.get("time_budget_s", 60))
    hi_int = int(req.get("int_high", 2))
    points: list[dict[str, Any]] = []

    def run(b: int) -> dict[str, Any] | None:
        kw = make_inputs(torch, specs, be.device, batch=b, int_high=hi_int)
        try:
            ms, peak = _step(torch, model, kw, be)
            p = {"batch": b, "step_ms": round(ms, 3), "peak_bytes": int(peak), "ok": True}
        except Exception as e:  # noqa: BLE001
            if not be.is_oom(e):
                raise
            be.empty_cache()
            p = {"batch": b, "ok": False, "oom": True}
        points.append(p)
        return p if p["ok"] else None

    run(b0)  # warm-up
    points.clear()
    budget = be.total_bytes() if be.kind == "cuda" else int(req.get("budget_mb") or 0) * 2**20 or (
        int((_phys_bytes() or 8 * 2**30) * 0.5))
    method = "measured" if be.kind == "cuda" else "extrapolated"
    if be.kind == "cuda":
        ok, bad, b = b0, None, b0
        while b <= cap and time.monotonic() < deadline:
            if run(b) is None:
                bad = b
                break
            ok, b = b, b * 2
        while bad is not None and bad - ok > max(1, ok // 16) and time.monotonic() < deadline:
            mid = (ok + bad) // 2
            if run(mid) is None:
                bad = mid
            else:
                ok = mid
        max_batch = ok if bad is not None else None  # None: no OOM up to the cap
        no_oom_up_to = None if bad is not None else ok
    else:
        no_oom_up_to = None
        a, b2 = run(b0), run(b0 * 2)
        if a is None or b2 is None:
            raise RuntimeError("could not run a training step at the base batch size")
        per = max(1, (b2["peak_bytes"] - a["peak_bytes"]) / b0)
        fixed = max(0, a["peak_bytes"] - per * b0)
        resident = sum(p.numel() * p.element_size() for p in model.parameters()) * 4  # params+grads+Adam
        max_batch = int(max(b0, (budget - resident - fixed) // per))
        max_batch = min(max_batch, cap)
        probe = min(max_batch, b0 * 8)
        if probe > b0 * 2 and time.monotonic() < deadline:
            run(probe)
    # activation checkpointing candidates: repeated children of containers
    cands = []
    for name, mod in model.named_modules():
        kids = list(mod.named_children())
        if len(kids) >= 2 and len({type(k) for _, k in kids}) == 1 and any(True for _ in kids[0][1].parameters()):
            nparams = sum(p.numel() for p in mod.parameters())
            cands.append((nparams, name, mod, kids))
    cands.sort(key=lambda c: -c[0])
    ckpt: list[dict[str, Any]] = []
    if cands and time.monotonic() < deadline:
        import torch.utils.checkpoint as cp

        # compare at a larger batch than the trace batch so activation memory dominates weights
        cb = max(b0, min(int(max_batch or cap), b0 * 8))
        kw = make_inputs(torch, specs, be.device, batch=cb, int_high=hi_int)
        _step(torch, model, kw, be)
        base_ms, base_peak = _step(torch, model, kw, be)
        for _, name, _mod, kids in cands[:3]:
            saved = {}
            for kn, k in kids:
                saved[kn] = k.forward
                k.forward = (lambda f: (lambda *a, **kk: cp.checkpoint(f, *a, use_reentrant=False, **kk)))(k.forward)
            try:
                _step(torch, model, kw, be)  # warm-up: first checkpointed call pays one-off setup
                ms, peak = _step(torch, model, kw, be)
                ckpt.append({"container": name, "blocks": len(kids), "batch": cb, "step_ms": round(ms, 3),
                             "peak_bytes": int(peak), "base_step_ms": round(base_ms, 3), "base_peak_bytes": int(base_peak),
                             "time_overhead_pct": round(100 * (ms - base_ms) / base_ms, 1) if base_ms else None,
                             "memory_saved_bytes": int(base_peak - peak)})
            except Exception as e:  # noqa: BLE001
                ckpt.append({"container": name, "error": f"{type(e).__name__}: {str(e)[:200]}"})
            finally:
                for kn, k in kids:
                    k.forward = saved[kn]
    return {"base_batch": b0, "max_batch": max_batch, "no_oom_up_to": no_oom_up_to, "cap": cap, "method": method,
            "budget_bytes": budget,
            "points": points, "checkpointing": ckpt}


# ----------------------------------------------------------------------------- stress
def _entropy_mode(torch: Any, hooks: Hooks, sink: dict[str, list[float]]) -> Any:
    from torch.overrides import TorchFunctionMode

    softmaxes = {torch.softmax, torch.nn.functional.softmax, torch.Tensor.softmax}

    class Mode(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):  # noqa: ANN001
            out = func(*args, **(kwargs or {}))
            if func in softmaxes and isinstance(out, torch.Tensor) and out.dim() >= 2 and out.shape[-1] > 1:
                with torch.no_grad():
                    p = out.detach().float().clamp_min(1e-12)
                    h = -(p * p.log()).sum(-1).mean() / math.log(out.shape[-1])
                sink[hooks.current()].append(float(h))
            return out

    return Mode()


RELU_LIKE = ("ReLU", "ReLU6", "Hardswish", "Hardtanh")


def _dead_pct(torch: Any, out: Any, kind: str) -> float | None:
    """% of units (channels / features) that output exactly zero for the whole batch.

    ReLU-family: exact zeros (no gradient flows). Smooth activations (GELU, SiLU, ...) still pass
    gradient for negative inputs, so only a unit that is ~0 everywhere counts as dead."""
    if not isinstance(out, torch.Tensor) or not out.is_floating_point() or out.dim() < 2:
        return None
    o = out.detach()
    feat = 1 if o.dim() >= 4 else o.dim() - 1  # NCHW -> channels; (B, T, D) / (B, D) -> D
    dims = [d for d in range(o.dim()) if d != feat]
    zero = (o == 0) if kind in RELU_LIKE else (o.abs() < 1e-6)
    dead = zero.all(dim=dims) if dims else zero
    return round(100.0 * float(dead.float().mean()), 3)


def task_stress(torch: Any, model: Any, kw: dict[str, Any], be: Any, req: dict[str, Any], ctx: Ctx) -> dict[str, Any]:
    steps = max(1, min(5, int(req.get("steps", 3))))
    model.train()
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=float(req.get("lr", 1e-4)))
    dead: dict[str, list[float]] = defaultdict(list)
    ent: dict[str, list[float]] = defaultdict(list)

    def post(name: str, m: Any, args: Any, out: Any) -> None:
        if type(m).__name__ in ACT_NAMES:
            d = _dead_pct(torch, out, type(m).__name__)
            if d is not None:
                dead[name].append(d)

    hooks = Hooks(model, None, post)
    losses, nonfinite = [], set()
    nonfinite_loss = 0
    grads: dict[str, float] = {}
    try:
        with _entropy_mode(torch, hooks, ent):
            for _ in range(steps):
                opt.zero_grad(set_to_none=True)
                loss = scalar_loss(torch, model(**kw))
                loss.backward()
                losses.append(float(loss))
                if not math.isfinite(losses[-1]):
                    nonfinite_loss += 1
                sq: dict[str, float] = defaultdict(float)
                for pn, p in model.named_parameters():
                    if p.grad is None:
                        continue
                    g = p.grad.detach().float()
                    if not torch.isfinite(g).all():
                        nonfinite.add(pn)
                        continue
                    v = float(g.pow(2).sum())
                    parts = pn.split(".")[:-1]
                    for i in range(len(parts) + 1):
                        sq[".".join(parts[:i])] += v
                grads = {k: round(v ** 0.5, 8) for k, v in sq.items()}
                opt.step()
    finally:
        hooks.remove()
    # mixed precision divergence, per module (eval, no grad)
    amp: dict[str, dict[str, float]] = {}
    model.eval()
    ref: dict[str, Any] = {}

    def cap(store: dict[str, Any]):
        def post2(name: str, m: Any, args: Any, out: Any) -> None:
            if isinstance(out, torch.Tensor) and out.is_floating_point() and name not in store:
                store[name] = out.detach().float().reshape(-1)[:1_000_000].clone()
        return post2

    amp_dtype = be.autocast_dtype()
    dev_type = "cuda" if be.kind == "cuda" else "cpu"
    try:
        with torch.no_grad():
            h = Hooks(model, None, cap(ref))
            try:
                model(**kw)
            finally:
                h.remove()
            low: dict[str, Any] = {}
            h = Hooks(model, None, cap(low))
            try:
                with torch.autocast(device_type=dev_type, dtype=amp_dtype):
                    model(**kw)
            finally:
                h.remove()
        for name, a in ref.items():
            b = low.get(name)
            if b is None or b.shape != a.shape:
                continue
            na, nb = float(a.norm()), float(b.norm())
            cos = float(torch.dot(a, b) / (na * nb)) if na > 0 and nb > 0 else None
            amp[name] = {"cosine": round(cos, 6) if cos is not None else None,
                         "max_abs": round(float((a - b).abs().max()), 6) if a.numel() else 0.0}
        amp_err = None
    except Exception as e:  # noqa: BLE001
        amp_err = f"{type(e).__name__}: {str(e)[:200]}"
    names = set(grads) | set(dead) | set(ent) | set(amp)
    modules = {n: {"grad_l2": grads.get(n),
                   "dead_activation_pct": round(statistics.mean(dead[n]), 3) if dead.get(n) else None,
                   "attention_entropy": round(statistics.mean(ent[n]), 4) if ent.get(n) else None,
                   "amp_cosine": (amp.get(n) or {}).get("cosine"), "amp_max_abs": (amp.get(n) or {}).get("max_abs")}
               for n in names}
    return {"steps": steps, "losses": losses, "nonfinite_loss_steps": nonfinite_loss, "nonfinite_grads": sorted(nonfinite)[:50],
            "amp_dtype": str(amp_dtype).replace("torch.", ""), "amp_error": amp_err, "modules": modules}


# ----------------------------------------------------------------------------- quant
def _fake_quant(torch: Any, w: Any, fmt: str) -> Any:
    wf = w.detach().float()
    if fmt == "fp8":
        f8 = getattr(torch, "float8_e4m3fn", None)
        if f8 is None:
            raise RuntimeError("no float8 dtype in this torch")
        scale = wf.abs().amax().clamp_min(1e-12) / 448.0
        return ((wf / scale).to(f8).float() * scale).to(w.dtype)
    qmax = 127 if fmt == "int8" else 7
    flat = wf.reshape(wf.shape[0], -1)
    scale = (flat.abs().amax(dim=1).clamp_min(1e-12) / qmax).float()
    zp = torch.zeros(wf.shape[0], dtype=torch.int32, device=w.device)
    q = torch.fake_quantize_per_channel_affine(wf, scale, zp, 0, -qmax - 1, qmax)
    return q.to(w.dtype)


def task_quant(torch: Any, model: Any, kw: dict[str, Any], be: Any, req: dict[str, Any], ctx: Ctx) -> dict[str, Any]:
    from torch import nn

    model.eval()
    thr = float(req.get("quant_threshold", 1e-3))
    deadline = time.monotonic() + float(req.get("time_budget_s", 60))
    with torch.no_grad():
        base = first_tensor(torch, model(**kw)).detach().float()
    if not bool(torch.isfinite(base).all()):
        raise RuntimeError("the model's output is already NaN/Inf (check the loaded weights): quantization "
                           "drift cannot be measured")
    denom = float(base.pow(2).mean()) or 1.0
    names = {id(m): n for n, m in model.named_modules()}
    layers = [(names[id(m)], m) for m in model.modules()
              if isinstance(m, nn.Linear | nn.Conv1d | nn.Conv2d | nn.Conv3d) and getattr(m, "weight", None) is not None
              and m.weight.dim() >= 2]
    layers.sort(key=lambda x: -x[1].weight.numel())
    layers = layers[: int(req.get("max_quant_layers", 128))]
    has_fp8 = getattr(torch, "float8_e4m3fn", None) is not None
    rows: dict[str, dict[str, Any]] = {}

    def drift(out: Any) -> tuple[float, float | None]:
        o = first_tensor(torch, out).detach().float()
        mse = float((o - base).pow(2).mean()) / denom
        kl = None
        if o.dim() >= 2 and o.shape[-1] > 1:
            lp, lq = torch.log_softmax(base, -1), torch.log_softmax(o, -1)
            kl = float((lp.exp() * (lp - lq)).sum(-1).mean())
        return mse, kl

    with torch.no_grad():
        for i, (name, m) in enumerate(layers):
            if time.monotonic() > deadline:
                ctx.warn(f"quant sweep stopped after {i} of {len(layers)} layers (time budget)")
                break
            if i % 8 == 0:
                ctx.progress(min(95, 10 + 85 * i / max(1, len(layers))), f"quant {name}")
            orig = m.weight.data.clone()
            r: dict[str, Any] = {"params": int(orig.numel())}
            for fmt in ("int8", "int4", *(("fp8",) if has_fp8 else ())):
                try:
                    m.weight.data = _fake_quant(torch, orig, fmt)
                    mse, kl = drift(model(**kw))
                    r[f"{fmt}_mse"] = mse
                    if fmt == "int8":
                        r["int8_kl"] = kl
                except Exception as e:  # noqa: BLE001
                    r[f"{fmt}_error"] = f"{type(e).__name__}: {str(e)[:120]}"
                finally:
                    m.weight.data = orig
            rows[name] = r
        int8 = [n for n, r in rows.items() if r.get("int8_mse") is not None and r["int8_mse"] < thr]
        int4 = [n for n in int8 if rows[n].get("int4_mse") is not None and rows[n]["int4_mse"] < thr]
        keep = [n for n in rows if n not in int8]
        combined = None
        if int8:
            saved = {}
            mods = dict(layers)
            for n in int8:
                saved[n] = mods[n].weight.data.clone()
                mods[n].weight.data = _fake_quant(torch, saved[n], "int8")
            try:
                combined = drift(model(**kw))[0]
            finally:
                for n, w in saved.items():
                    mods[n].weight.data = w
    return {"threshold": thr, "layers": rows, "combined_int8_mse": combined,
            "keep_list": {"int4": int4, "int8": [n for n in int8 if n not in int4], "keep_high_precision": keep}}


# ----------------------------------------------------------------------------- compile / export
def task_compile(torch: Any, model: Any, kw: dict[str, Any], be: Any, req: dict[str, Any], ctx: Ctx) -> dict[str, Any]:
    model.eval()
    res: dict[str, Any] = {}
    try:
        import torch._dynamo as dynamo

        dynamo.reset()
        ex = dynamo.explain(model)(**kw)
        breaks = []
        for r in ex.break_reasons:
            frames = [{"file": f.filename, "line": f.lineno, "name": f.name} for f in (r.user_stack or [])][-4:]
            breaks.append({"reason": str(r.reason)[:400], "frames": frames})
        res.update(graph_count=ex.graph_count, graph_break_count=ex.graph_break_count, breaks=breaks[:100],
                   ops=getattr(ex, "op_count", None))
    except Exception as e:  # noqa: BLE001
        res["explain_error"] = f"{type(e).__name__}: {str(e)[:400]}"
    res["onnx"] = _onnx(torch, model, kw, req)
    return res


def _onnx(torch: Any, model: Any, kw: dict[str, Any], req: dict[str, Any]) -> dict[str, Any]:
    flat = list(kw.values())
    if not all(isinstance(v, torch.Tensor) for v in flat):
        return {"ok": False, "error": "nested (dict) inputs are not exported"}
    out: dict[str, Any] = {"ok": False}
    with tempfile.TemporaryDirectory(prefix="archlens-onnx-") as td:
        path = os.path.join(td, "model.onnx")
        cpu_model = model
        args = tuple(v for v in flat)
        errors = []
        mha = getattr(getattr(torch.backends, "mha", None), "set_fastpath_enabled", None)
        if mha is not None:
            mha(False)  # the fused native MHA kernel has no ONNX symbolic
        with torch.no_grad():
            ref = first_tensor(torch, model(**kw))
            for dynamo in (False, True):
                try:
                    kwargs: dict[str, Any] = {"opset_version": int(req.get("opset", 17)),
                                              "input_names": list(kw), "dynamo": dynamo}
                    torch.onnx.export(cpu_model, args, path, **kwargs)
                    out.update(ok=True, exporter="dynamo" if dynamo else "torchscript", bytes=os.path.getsize(path))
                    break
                except TypeError as e:
                    if "dynamo" in str(e):
                        try:
                            torch.onnx.export(cpu_model, args, path, opset_version=int(req.get("opset", 17)),
                                              input_names=list(kw))
                            out.update(ok=True, exporter="torchscript", bytes=os.path.getsize(path))
                            break
                        except Exception as e2:  # noqa: BLE001
                            errors.append(f"{type(e2).__name__}: {str(e2)[:300]}")
                    else:
                        errors.append(f"{type(e).__name__}: {str(e)[:300]}")
                except Exception as e:  # noqa: BLE001
                    errors.append(f"{type(e).__name__}: {str(e)[:300]}")
            if not out["ok"]:
                out["error"] = " | ".join(errors) if errors else "export failed"
                return out
            try:
                import onnx

                m = onnx.load(path)
                out["nodes"] = len(m.graph.node)
                out["opset"] = max((o.version for o in m.opset_import if o.domain in ("", "ai.onnx")), default=None)
            except Exception:  # noqa: BLE001 - onnx is optional
                pass
            try:
                import onnxruntime as ort

                sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
                feeds = {}
                for i, inp in enumerate(sess.get_inputs()):
                    v = kw.get(inp.name, flat[i] if i < len(flat) else None)
                    if v is not None:
                        feeds[inp.name] = v.detach().cpu().float().numpy() if v.is_floating_point() and \
                            v.dtype != torch.float32 else v.detach().cpu().numpy()
                got = sess.run(None, feeds)[0]
                diff = float((torch.from_numpy(got).float() - ref.detach().cpu().float()).abs().max())
                out.update(ort=True, max_abs_diff=diff)
            except ImportError:
                out["ort"] = False
            except Exception as e:  # noqa: BLE001
                out.update(ort=True, ort_error=f"{type(e).__name__}: {str(e)[:300]}")
    return out


# ----------------------------------------------------------------------------- ERF
def task_erf(torch: Any, model: Any, specs: list[dict[str, Any]], be: Any, req: dict[str, Any], ctx: Ctx) -> dict[str, Any]:
    spatial = [s for s in specs if s.get("shape") and len(s["shape"]) == 4 and str(s.get("dtype", "")).startswith("float")]
    if not spatial:
        return {"skipped": "no image-like [B, C, H, W] input"}
    model.eval()
    kw = make_inputs(torch, specs, be.device, int_high=int(req.get("int_high", 2)))
    name = spatial[0]["name"]
    x = kw[name].detach().requires_grad_(True)
    kw[name] = x
    feats: list[tuple[str, Any]] = []

    def post(n: str, m: Any, args: Any, out: Any) -> None:
        if isinstance(out, torch.Tensor) and out.dim() == 4 and out.shape[-1] > 1 and out.shape[-2] > 1:
            feats.append((n, out))

    hooks = Hooks(model, None, post)
    try:
        model(**kw)
    finally:
        hooks.remove()
    if not feats:
        return {"skipped": "no spatial feature map in forward()"}
    # the deepest feature map whose centre actually depends on the input (dead maps carry no gradient)
    fname, f, m, mx = "", None, None, 0.0
    for cand_name, cand in reversed(feats):
        if not cand.requires_grad:
            continue
        h, w = cand.shape[-2], cand.shape[-1]
        (g,) = torch.autograd.grad(cand[:, :, h // 2, w // 2].sum(), x, retain_graph=True, allow_unused=True)
        if g is None:
            continue
        fname, f = cand_name, cand
        m = g.detach().abs().float().sum(dim=(0, 1))
        mx = float(m.max())
        if mx > 0 or not math.isfinite(mx):
            break
    if m is not None and not math.isfinite(mx):
        return {"skipped": "the input gradient is NaN/Inf (check the loaded weights)"}
    if m is None or mx == 0:
        return {"skipped": "no spatial feature map carries gradient back to the input"}
    h, w = f.shape[-2], f.shape[-1]
    norm = m / mx
    area = int((norm >= 0.01).sum())
    ys, xs = (norm >= 0.01).nonzero(as_tuple=True)
    box = [int(ys.min()), int(xs.min()), int(ys.max()), int(xs.max())] if area else None
    small = torch.nn.functional.adaptive_avg_pool2d(norm[None, None], (min(32, norm.shape[0]), min(32, norm.shape[1])))[0, 0]
    return {"input": name, "feature_module": fname, "feature_size": [int(h), int(w)],
            "input_size": [int(x.shape[-2]), int(x.shape[-1])], "area_px": area,
            "area_frac": round(area / norm.numel(), 4), "bbox": box,
            "extent": [box[2] - box[0] + 1, box[3] - box[1] + 1] if box else None,
            "heatmap": [[round(float(v), 3) for v in row] for row in small.tolist()]}


# ----------------------------------------------------------------------------- main
def profile(ctx: Ctx) -> dict[str, Any]:
    import logging

    import torch

    from archlens._wire.device_backend import get_backend

    for lg in ("torch._dynamo", "torch._inductor", "torch.onnx", "torch.export"):
        logging.getLogger(lg).setLevel(logging.ERROR)
    req = ctx.request
    tasks = [t for t in (req.get("tasks") or ["profile"]) if t in ALL_TASKS]
    be = get_backend(req.get("device") or "auto")
    dev = be.device
    specs = req.get("inputs") or []
    if not specs:
        raise RuntimeError("no input specification: run Tier 2 first (it infers forward() inputs) or set "
                           "[model] input_shapes in .archlens.toml")
    ctx.progress(3, f"building the model on {be.name}")
    model = build_model(ctx, dev)
    loaded = load_weights(ctx, model)
    n_params = sum(p.numel() for p in model.parameters())
    hi = int(req.get("int_high", 2))
    payload: dict[str, Any] = {"worker_version": WORKER_VERSION, "torch_version": torch.__version__,
                               "device": be.describe(), "params": int(n_params), "weights": loaded,
                               "batch": next((s["shape"][0] for s in specs if s.get("shape")), None),
                               "inputs": specs, "tasks": {}}
    share = 90 / max(1, len(tasks))
    for i, task in enumerate(tasks):
        ctx.progress(5 + share * i, f"{task} on {be.name}")
        t0 = time.perf_counter()
        _seed(torch, 0)
        try:
            kw = make_inputs(torch, specs, dev, int_high=hi)
            if task == "profile":
                res = task_profile(torch, model, kw, be, req, ctx)
            elif task == "batch":
                res = task_batch(torch, model, specs, be, req, ctx)
            elif task == "stress":
                res = task_stress(torch, model, kw, be, req, ctx)
            elif task == "quant":
                res = task_quant(torch, model, kw, be, req, ctx)
            elif task == "compile":
                res = task_compile(torch, model, kw, be, req, ctx)
            else:
                res = task_erf(torch, model, specs, be, req, ctx)
        except Exception as e:  # noqa: BLE001 - one task failing never sinks the others
            from archlens._wire.protocol import error_info

            res = {"error": error_info(e)}
            if be.is_oom(e):
                res["oom"] = True
            ctx.warn(f"{task}: {type(e).__name__}: {str(e)[:200]}")
        res["seconds"] = round(time.perf_counter() - t0, 3)
        payload["tasks"][task] = res
        model.zero_grad(set_to_none=True)
        be.empty_cache()
    ctx.progress(100, "done")
    return payload


def main() -> int:
    return run_worker(profile)


if __name__ == "__main__":
    raise SystemExit(main())

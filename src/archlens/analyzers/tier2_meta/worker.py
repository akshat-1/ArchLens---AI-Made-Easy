"""Tier 2 worker: zero-compute tracing (meta-device construction + FakeTensor forward).

STDLIB + TORCH ONLY. Runs inside the user's interpreter:

    python -m archlens.analyzers.tier2_meta.worker --request req.json --response res.json

Steps:

1. Import the entry class from the repo, with the repo root on ``sys.path``.
2. Build it under ``torch.device("meta")``. No parameter storage is ever allocated.
3. Swap every parameter and buffer for a ``FakeTensor`` and run ``forward`` inside
   ``FakeTensorMode`` + ``FlopCounterMode``. Hooks record per-call input/output shapes and FLOPs.
4. Inputs come from ``[model] input_shapes`` or are inferred from the first consuming layer,
   trying a few candidate shapes until one works.
5. Optionally re-run with other spatial sizes (skip/size alignment sweep).
"""

from __future__ import annotations

import dataclasses
import importlib
import itertools
import os
import sys
from typing import Any

from archlens._wire.protocol import Ctx, PartialResult, error_info, run_worker

WORKER_VERSION = "2.0"
BATCH = 2
SEQ = 16
SPATIAL_DEFAULTS = (32, 64, 224, 16, 28, 128, 256)
TIME_NAMES = {"t", "timestep", "timesteps", "time", "times", "sigma", "sigmas", "noise_level", "step", "steps"}
TOKEN_NAMES = {"tokens", "input_ids", "idx", "ids", "token_ids", "input_tokens", "tok", "toks", "src_tokens"}
LABEL_NAMES = {"y", "label", "labels", "class_labels", "cls", "class_ids", "classes", "target", "targets"}
MAX_ATTEMPTS = 32


# ----------------------------------------------------------------------------- import + build
class NS(dict):
    """Config stand-in supporting both ``cfg.key`` and ``cfg["key"]``."""

    def __getattr__(self, k: str) -> Any:
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k) from None

    def __setattr__(self, k: str, v: Any) -> None:
        self[k] = v


def decode(v: Any) -> Any:
    if isinstance(v, list):
        return [decode(x) for x in v]
    if isinstance(v, dict):
        if "__tuple__" in v:
            return tuple(decode(x) for x in v["__tuple__"])
        if "__class__" in v:
            kwargs = {k: decode(x) for k, x in v.get("kwargs", {}).items()}
            try:
                mod, _, name = v["__class__"].rpartition(".")
                return getattr(importlib.import_module(mod), name)(**kwargs)
            except Exception:  # noqa: BLE001 - fall back to an attribute bag
                return NS(kwargs)
        if "__ns__" in v:
            return NS({k: decode(x) for k, x in v["__ns__"].items()})
        return {k: decode(x) for k, x in v.items()}
    return v


def _local_dir(root: str, parts: list[str], name: str) -> str | None:
    """Directory along the entry's path that holds module ``name`` as a file or package."""
    head = name.split(".")[0]
    for j in range(len(parts), -1, -1):
        d = os.path.join(root, *parts[:j])
        if os.path.isfile(os.path.join(d, head + ".py")) or os.path.isfile(os.path.join(d, head, "__init__.py")):
            return d
    return None


def import_entry(root: str, dotted: str, cls_name: str) -> Any:
    """Import ``dotted`` from the repo, tolerating src/ layouts and script-style folders.

    Repo-local absolute imports (``from kernel import ...`` next to model.py, or
    ``from tiny_llm.x import ...`` with the package under ``model/``) put that folder on sys.path,
    the way running the scripts from their own directory would.
    """
    parts = dotted.split(".")
    errors: list[BaseException] = []
    added: set[str] = set()
    for k in range(len(parts)):
        base = os.path.join(root, *parts[:k])
        name = ".".join(parts[k:])
        if base not in sys.path:
            sys.path.insert(0, base)
        for _ in range(8):
            try:
                mod = importlib.import_module(name)
                return getattr(mod, cls_name)
            except ModuleNotFoundError as e:
                prefixes = {".".join(parts[k:j]) for j in range(k + 1, len(parts) + 1)}
                if e.name and e.name not in prefixes:
                    d = _local_dir(root, parts[:-1], e.name)
                    if d is None or d in added:
                        raise  # a third-party package that really is missing: report it
                    added.add(d)
                    sys.path.insert(0, d)
                    for m in [m for m in sys.modules if m == name or m.startswith(name + ".")]:
                        sys.modules.pop(m, None)
                    continue
                errors.append(e)
                break
            except AttributeError as e:
                errors.append(e)
                break
    raise errors[-1] if errors else ImportError(dotted)


def _real_bytes(t: Any) -> int:
    import torch

    if t is None or t.is_meta:
        return 0
    try:
        from torch._subclasses.fake_tensor import is_fake

        if is_fake(t):
            return 0
    except ImportError:  # pragma: no cover
        pass
    return int(t.numel() * t.element_size()) if isinstance(t, torch.Tensor) else 0


def fakeify(model: Any, fm: Any) -> None:
    """Replace parameters/buffers (meta or real) by storage-less FakeTensors on cpu."""
    import torch
    from torch import nn

    cpu = torch.device("cpu")
    conv = fm.fake_tensor_converter

    def fake(t: Any) -> Any:
        if t.is_meta:
            return conv.from_meta_and_device(fm, t, cpu)
        return fm.from_tensor(t)

    for mod in model.modules():
        for n, p in list(mod._parameters.items()):
            if p is not None:
                mod._parameters[n] = nn.Parameter(fake(p), requires_grad=p.requires_grad)
        for n, b in list(mod._buffers.items()):
            if b is not None:
                mod._buffers[n] = fake(b)


# ----------------------------------------------------------------------------- input inference
def _first_leaf(mod: Any) -> Any:
    for m in mod.modules():
        if not list(m.children()):
            return m
    return mod


def _sizes(hint: int | None) -> list[int]:
    out = [hint] if hint else []
    return out + [s for s in SPATIAL_DEFAULTS if s != hint]


def candidates(name: str, mod: Any, hints: dict[str, Any]) -> list[tuple[list[int], str]]:
    """Ranked (shape, dtype) guesses for one forward argument."""
    from torch import nn

    n = name.lower()
    B, T = BATCH, int(hints.get("seq") or SEQ)
    sp = _sizes(hints.get("spatial"))
    out: list[tuple[list[int], str]] = []
    if n in TIME_NAMES:
        out.append(([B], "float32"))
    if n in LABEL_NAMES:
        out.append(([B], "int64"))
    if n in TOKEN_NAMES:
        out.append(([B, T], "int64"))
    leaf = _first_leaf(mod) if mod is not None else None
    if leaf is not None and not isinstance(leaf, nn.Embedding) and "embedding" in type(leaf).__name__.lower() \
            and getattr(getattr(leaf, "weight", None), "dim", lambda: 0)() == 2:
        out += [([B, T], "int64"), ([B], "int64")]  # custom embeddings (ParallelEmbedding, LoraEmbedding)
    if isinstance(leaf, nn.Conv1d | nn.ConvTranspose1d):
        out += [([B, leaf.in_channels, s], "float32") for s in [T * 4, *sp[:3]]]
    elif isinstance(leaf, nn.Conv2d | nn.ConvTranspose2d):
        out += [([B, leaf.in_channels, s, s], "float32") for s in sp]
    elif isinstance(leaf, nn.Conv3d | nn.ConvTranspose3d):
        out += [([B, leaf.in_channels, 8, s, s], "float32") for s in sp[:3]]
    elif isinstance(leaf, nn.Linear):
        out += [([B, leaf.in_features], "float32"), ([B, T, leaf.in_features], "float32")]
    elif isinstance(leaf, nn.Embedding):
        out += [([B, T], "int64"), ([B], "int64")]
    elif isinstance(leaf, nn.LayerNorm) or type(leaf).__name__ == "RMSNorm":
        d = list(getattr(leaf, "normalized_shape", [32]))
        out += [([B, T, *d], "float32"), ([B, *d], "float32")]
    elif isinstance(leaf, nn.MultiheadAttention):
        out += [([B, T, leaf.embed_dim], "float32")]
    elif isinstance(leaf, nn.BatchNorm1d):
        out += [([B, leaf.num_features], "float32"), ([B, leaf.num_features, T], "float32")]
    elif isinstance(leaf, nn.BatchNorm2d):
        out += [([B, leaf.num_features, s, s], "float32") for s in sp[:3]]
    elif isinstance(leaf, nn.GroupNorm):
        out += [([B, leaf.num_channels, s, s], "float32") for s in sp[:3]]
    elif isinstance(leaf, nn.RNNBase):
        out += [([B, T, leaf.input_size], "float32"), ([T, B, leaf.input_size], "float32")]
    if n not in TIME_NAMES and n not in LABEL_NAMES:
        out += [([B], "float32")] if not out else []
        out += [([B, 3, s, s], "float32") for s in sp[:2]] + [([B, T, 32], "float32")]
    seen: set[tuple] = set()
    uniq = []
    for shape, dt in out:
        key = (tuple(shape), dt)
        if key not in seen:
            seen.add(key)
            uniq.append((shape, dt))
    return uniq


def forward_args(model: Any) -> tuple[list[str], list[str]]:
    """(required parameter names, optional parameter names) of ``model.forward``."""
    import inspect

    try:
        sig = inspect.signature(model.forward)
    except (TypeError, ValueError):
        return [], []
    req, opt = [], []
    for p in sig.parameters.values():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        (req if p.default is p.empty else opt).append(p.name)
    return req, opt


# ----------------------------------------------------------------------------- tracing
def _shapes(obj: Any, out: list[list[int]], depth: int = 0) -> list[list[int]]:
    import torch

    if depth > 4 or len(out) > 16:
        return out
    if isinstance(obj, torch.Tensor):
        out.append([int(s) for s in obj.shape])
    elif isinstance(obj, list | tuple):
        for x in obj:
            _shapes(x, out, depth + 1)
    elif isinstance(obj, dict):
        for x in obj.values():
            _shapes(x, out, depth + 1)
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):  # e.g. a ModelOutput-style result
        for f in dataclasses.fields(obj):
            _shapes(getattr(obj, f.name, None), out, depth + 1)
    return out


def _first_dtype(obj: Any) -> str | None:
    import torch

    if isinstance(obj, torch.Tensor):
        return str(obj.dtype).replace("torch.", "")
    if isinstance(obj, list | tuple):
        for x in obj:
            d = _first_dtype(x)
            if d:
                return d
    if isinstance(obj, dict):
        return _first_dtype(list(obj.values()))
    return None


class Recorder:
    """Forward hooks: per-module call list with shapes, inclusive FLOPs and receptive field."""

    def __init__(self, model: Any, names: dict[int, str]):
        self.names = names
        self.calls: dict[str, list[dict[str, Any]]] = {}
        self.stack: list[tuple[str, int]] = []
        self.flop_counter: Any = None
        self.rf = 1.0
        self.jump = 1.0
        self.spatial_seen = False
        self.global_mix = False
        self.handles = []
        for mod in model.modules():
            self.handles.append(mod.register_forward_pre_hook(self._pre))
            self.handles.append(mod.register_forward_hook(self._post))

    def remove(self) -> None:
        for h in self.handles:
            h.remove()

    def _flops(self) -> int:
        fc = self.flop_counter
        return int(fc.get_total_flops()) if fc is not None else 0

    def current(self) -> str | None:
        return self.stack[-1][0] if self.stack else None

    def _pre(self, mod: Any, args: Any) -> None:
        name = self.names.get(id(mod), "?")
        self.stack.append((name, self._flops()))

    def _post(self, mod: Any, args: Any, output: Any) -> None:
        name, f0 = self.stack.pop() if self.stack else ("?", 0)
        self._receptive(mod)
        if "Attention" in type(mod).__name__:
            self.global_mix = True  # attention mixes all positions: receptive field is global
        outs = _shapes(output, [])
        rec = {
            "in": _shapes(args, []),
            "out": outs,
            "dtype": _first_dtype(output),
            "flops": self._flops() - f0,
            "act_bytes_fp16": sum(2 * _numel(s) for s in outs),
            "rf": int(self.rf) if self.spatial_seen and not self.global_mix and outs and len(outs[0]) >= 3 else None,
        }
        self.calls.setdefault(name, []).append(rec)

    def _receptive(self, mod: Any) -> None:
        from torch import nn

        def first(v: Any) -> int:
            return int(v[0] if isinstance(v, tuple | list) else v)

        if isinstance(mod, nn.modules.conv._ConvNd) and not isinstance(mod, nn.modules.conv._ConvTransposeNd):
            k, s, d = first(mod.kernel_size), first(mod.stride), first(mod.dilation)
            self.rf += (k - 1) * d * self.jump
            self.jump *= s
            self.spatial_seen = True
        elif isinstance(mod, nn.modules.pooling._MaxPoolNd | nn.modules.pooling._AvgPoolNd):
            k = first(mod.kernel_size)
            s = first(mod.stride if mod.stride is not None else mod.kernel_size)
            d = first(getattr(mod, "dilation", 1))
            self.rf += (k - 1) * d * self.jump
            self.jump *= s
            self.spatial_seen = True
        elif isinstance(mod, nn.modules.conv._ConvTransposeNd):
            self.jump /= max(1, first(mod.stride))
            self.spatial_seen = True
        elif isinstance(mod, nn.Upsample) and mod.scale_factor:
            self.jump /= float(first(mod.scale_factor))


def _numel(shape: list[int]) -> int:
    n = 1
    for s in shape:
        n *= int(s)
    return n


def _make_input(spec: tuple[list[int], str]) -> Any:
    import torch

    shape, dt = spec
    dtype = getattr(torch, dt)
    if dtype == torch.float32 and torch.get_default_dtype() != torch.float32:
        dtype = torch.get_default_dtype()  # the repo builds in bf16/fp16 (torch.set_default_dtype)
    return torch.zeros(shape, dtype=dtype) if not dtype.is_floating_point else torch.empty(shape, dtype=dtype)


def _build_args(names: list[str], specs: dict[str, Any]) -> dict[str, Any]:
    kwargs = {}
    for n in names:
        s = specs[n]
        if isinstance(s, dict):  # nested dict input: {"images": spec, ...}
            kwargs[n] = {k: _make_input(v) for k, v in s.items()}
        else:
            kwargs[n] = _make_input(s)
    return kwargs


_DATA_DEPENDENT = ("DynamicOutputShapeException", "DataDependentOutputException", "GuardOnDataDependentSymNode",
                   "UnsupportedOperatorException")


def _data_dependent(e: BaseException) -> bool:
    seen = 0
    while e is not None and seen < 5:
        if type(e).__name__ in _DATA_DEPENDENT or "data-dependent" in str(e).lower():
            return True
        e, seen = e.__cause__ or e.__context__, seen + 1  # type: ignore[assignment]
    return False


def _assume_scalars() -> Any:
    """A dispatch mode answering value reads (``.item()``, ``if mask.all():``) with 1 / True, so models that
    check their inputs' *values* (Hugging Face attention masks) can still be traced for shapes."""
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    class AssumeScalars(TorchDispatchMode):
        count = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # noqa: ANN001
            if func is torch.ops.aten._local_scalar_dense.default:
                AssumeScalars.count += 1
                t = args[0]
                return True if t.dtype == torch.bool else 1.0 if t.dtype.is_floating_point else 1
            return func(*args, **(kwargs or {}))

    return AssumeScalars()


def run_forward(model: Any, fm: Any, names: list[str], specs: dict[str, Any], mod_names: dict[int, str],
                assume: Any = None):
    import contextlib

    from torch.utils.flop_counter import FlopCounterMode

    rec = Recorder(model, mod_names)
    try:
        # Grad stays enabled on purpose: it disables fused inference fast paths (e.g. MHA's
        # native kernel) that FlopCounterMode cannot see. Fake tensors make autograd free.
        with fm:
            kwargs = _build_args(names, specs)
            with FlopCounterMode(display=False) as fc, (assume or contextlib.nullcontext()):
                rec.flop_counter = fc
                out = model(**kwargs)
            total = int(fc.get_total_flops())
        return rec, out, total
    except BaseException as e:
        e.archlens_module = rec.current()  # type: ignore[attr-defined]
        e.archlens_calls = dict(rec.calls)  # type: ignore[attr-defined]  # what ran before the stop
        raise
    finally:
        rec.remove()


# ----------------------------------------------------------------------------- main body
def trace(ctx: Ctx) -> dict[str, Any]:
    req = ctx.request
    import logging

    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    for lg in ("torch._subclasses.fake_tensor", "torch.utils.flop_counter", "torch._dynamo"):
        logging.getLogger(lg).setLevel(logging.CRITICAL)

    root = req["repo_root"]
    os.chdir(root)
    ctx.progress(5, f"importing {req['entry']['class']}")
    cls = import_entry(root, req["entry"]["module"], req["entry"]["class"])
    args = decode(req.get("init_args") or [])
    kwargs = decode(req.get("init_kwargs") or {})
    cuda_before = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0

    dd = req.get("default_dtype")
    if dd and isinstance(getattr(torch, dd, None), torch.dtype):
        torch.set_default_dtype(getattr(torch, dd))  # mirror the repo's own torch.set_default_dtype(...)
    ctx.progress(20, "building on the meta device")
    with torch.device("meta"):
        model = cls(*args, **kwargs)
    model.eval()
    params = list(model.parameters())
    buffers = list(model.buffers())
    construction = {
        "device": "meta",
        "all_params_meta": all(p.is_meta for p in params),
        "param_tensors": len(params),
        "real_storage_bytes": sum(_real_bytes(t) for t in [*params, *buffers]),
        "cuda_memory_allocated": (torch.cuda.memory_allocated() - cuda_before) if torch.cuda.is_available() else 0,
    }

    try:  # exact state_dict keys/shapes (meta tensors: free) for the Tier 3 remap workbench
        payload_state = {k: [int(x) for x in v.shape] for k, v in list(model.state_dict().items())[:50000]}
    except Exception:  # noqa: BLE001 - custom state_dict hooks may need real data
        payload_state = {}
    mod_names: dict[int, str] = {}
    modules: dict[str, dict[str, Any]] = {}
    for name, mod in model.named_modules():
        mod_names[id(mod)] = name
        ps = list(mod.parameters())
        t = type(mod)
        modules[name] = {
            "type": t.__name__,
            "class_ref": f"{t.__module__}.{t.__qualname__}",
            "params": int(sum(p.numel() for p in ps)),
            "trainable": int(sum(p.numel() for p in ps if p.requires_grad)),
            "leaf": not any(True for _ in mod.children()),
            "calls": [],
        }
    payload: dict[str, Any] = {
        "worker_version": WORKER_VERSION,
        "torch_version": torch.__version__,
        "entry": req["entry"],
        "construction": construction,
        "modules": modules,
        "state_shapes": payload_state,
        "total_params": modules[""]["params"],
        "trainable_params": modules[""]["trainable"],
        "total_flops": None,
        "inputs": [],
        "outputs": [],
        "sweep": [],
        "forward_ok": False,
        "forward_error": None,
    }

    fm = FakeTensorMode(allow_non_fake_inputs=True)
    fakeify(model, fm)

    # ---- choose inputs
    required, optional = forward_args(model)
    explicit: dict[str, Any] = req.get("input_shapes") or {}
    configured = {k.split(".", 1)[0] for k in explicit}
    names = required + [o for o in optional if o in configured]
    dtypes: dict[str, str] = req.get("input_dtypes") or {}
    hints: dict[str, Any] = req.get("input_hints") or {}
    per_arg: dict[str, list[Any]] = {}
    sources: dict[str, str] = {}
    for n in names:
        nested = {k.split(".", 1)[1]: v for k, v in explicit.items() if k.startswith(n + ".")}
        if n in explicit:
            per_arg[n] = [(list(explicit[n]), dtypes.get(n) or _default_dtype(n))]
            sources[n] = "config"
        elif nested:
            per_arg[n] = [{k: (list(v), dtypes.get(f"{n}.{k}") or _default_dtype(k)) for k, v in nested.items()}]
            sources[n] = "config"
        else:
            consumer = (hints.get("consumers") or {}).get(n)
            mod = model.get_submodule(consumer) if consumer and _has_sub(model, consumer) else None
            per_arg[n] = candidates(n, mod, hints)
            sources[n] = "inferred"
    if not names and optional:
        shown = ", ".join(optional[:8])
        ctx.warn(f"forward() has only optional arguments ({shown}); set the tensors it needs under "
                 "[model] input_shapes in .archlens.toml to trace shapes and FLOPs.")

    ctx.progress(45, "fake-tensor forward")
    combos = sorted(
        itertools.product(*[list(enumerate(per_arg[n])) for n in names]),
        key=lambda c: sum(i for i, _ in c),
    )[:MAX_ATTEMPTS] if names else [()]
    first_err: BaseException | None = None
    result = None
    chosen: dict[str, Any] = {}
    furthest: tuple[int, BaseException, dict[str, Any]] | None = None
    for combo in combos:
        specs = {n: spec for n, (_, spec) in zip(names, combo, strict=True)}
        try:
            result = run_forward(model, fm, names, specs, mod_names)
            chosen = specs
            break
        except Exception as e:  # noqa: BLE001 - try the next candidate
            first_err = first_err or e
            ran = sum(len(c) for c in getattr(e, "archlens_calls", {}).values())
            if _data_dependent(e) and (furthest is None or ran > furthest[0]):
                furthest = (ran, e, specs)
    if result is None and furthest is not None:
        # The model reads tensor values (if mask.all(): ...): retry assuming 1 / True for each read.
        assume = _assume_scalars()
        try:
            result = run_forward(model, fm, names, furthest[2], mod_names, assume)
            chosen = furthest[2]
            ctx.warn(f"forward() reads {type(assume).count} tensor value(s) (e.g. `.item()` or `if mask.all():`); "
                     "Tier 2 traced it assuming each is 1 / True (no padding, all checks pass).")
        except Exception:  # noqa: BLE001 - keep the original failure
            pass
    if result is None and furthest is not None and furthest[0] > 0:
        # MoE routing etc.: the inputs were right, the model just branches on tensor *values*.
        ran, e, specs = furthest
        err = error_info(e)
        err["module"] = getattr(e, "archlens_module", None)
        payload["forward_error"] = err
        payload["partial_forward"] = True
        payload["inputs"] = [_spec_json(n, specs[n], sources[n]) for n in names]
        for name, calls in getattr(e, "archlens_calls", {}).items():
            if name in modules:
                modules[name]["calls"] = calls[:64]
                modules[name]["n_calls"] = len(calls)
        op = err["message"].split()[0] if err["message"] else err["type"]
        ctx.warn(f"forward() stopped at {err['module'] or 'a data-dependent op'} ({err['type']}: {op}): the "
                 "model routes on tensor values (typical of Mixture-of-Experts), which zero-memory tracing "
                 "cannot predict. Shapes/FLOPs are exact up to that point; parameter counts are exact for "
                 "the whole model.")
        return payload
    if result is None:
        err = error_info(first_err) if first_err else {"type": "Error", "message": "no inputs"}
        err["module"] = getattr(first_err, "archlens_module", None)
        payload["forward_error"] = err
        hint = ", ".join(f"{n}={per_arg[n][0]}" for n in names[:4])
        ctx.warn(
            f"Forward pass could not be traced ({err['type']}: {err['message'][:300]}). Parameter counts "
            f"are exact; shapes/FLOPs need inputs. Tried e.g. {hint}. Set [model] input_shapes in "
            ".archlens.toml."
        )
        if first_err is not None:
            raise PartialResult(payload, first_err)
        return payload

    rec, out, total = result
    payload["forward_ok"] = True
    payload["total_flops"] = total
    payload["outputs"] = _shapes(out, [])
    payload["inputs"] = [_spec_json(n, chosen[n], sources[n]) for n in names]
    for name, calls in rec.calls.items():
        if name in modules:
            modules[name]["calls"] = calls[:64]
            modules[name]["n_calls"] = len(calls)

    # ---- spatial size sweep (encoder-decoder skip alignment)
    sweep = _sweep_plan(names, chosen, sources, req)
    if sweep:
        ctx.progress(75, "input size sweep")
    for size in sweep:
        specs = {n: _resize(chosen[n], size) for n in names}
        entry: dict[str, Any] = {"size": size, "ok": True}
        try:
            run_forward(model, fm, names, specs, mod_names)
        except Exception as e:  # noqa: BLE001
            entry.update(ok=False, error=f"{type(e).__name__}: {str(e)[:300]}",
                         module=getattr(e, "archlens_module", None))
        payload["sweep"].append(entry)

    if torch.cuda.is_available():
        construction["cuda_memory_allocated"] = torch.cuda.memory_allocated() - cuda_before
    ctx.progress(100, "done")
    return payload


def _has_sub(model: Any, path: str) -> bool:
    try:
        model.get_submodule(path)
        return True
    except AttributeError:
        return False


def _default_dtype(name: str) -> str:
    n = name.lower()
    if n in LABEL_NAMES or n in {"input_ids", "ids", "tokens", "token_ids", "idx"}:
        return "int64"
    return "float32"


def _spec_json(name: str, spec: Any, source: str) -> dict[str, Any]:
    if isinstance(spec, dict):
        return {"name": name, "shape": None, "dtype": None, "source": source,
                "fields": {k: {"shape": v[0], "dtype": v[1]} for k, v in spec.items()}}
    return {"name": name, "shape": spec[0], "dtype": spec[1], "source": source}


def _spatial(spec: Any) -> int | None:
    if isinstance(spec, tuple) and len(spec[0]) in (4, 5) and spec[1].startswith("float"):
        return spec[0][-1]
    return None


def _sweep_plan(names: list[str], chosen: dict[str, Any], sources: dict[str, str], req: dict[str, Any]) -> list[int]:
    sizes = [_spatial(chosen[n]) for n in names]
    sizes = [s for s in sizes if s]
    if not sizes:
        return []
    base = sizes[0]
    plan = req.get("sweep_sizes")
    if plan is None:
        plan = [base + 1, base + base // 2] if base >= 8 else []
    return [int(s) for s in plan if int(s) != base][:6]


def _resize(spec: Any, size: int) -> Any:
    if _spatial(spec):
        shape = list(spec[0])
        shape[-1] = shape[-2] = size
        return (shape, spec[1])
    return spec


def main() -> int:
    return run_worker(trace)


if __name__ == "__main__":
    sys.exit(main())

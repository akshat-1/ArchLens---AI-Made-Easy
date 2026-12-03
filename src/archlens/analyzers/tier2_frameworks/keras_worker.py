"""Tier 2 worker for TensorFlow / Keras: exact shapes from a symbolic call.

STDLIB + KERAS ONLY. Runs inside the user's interpreter:

    python -m archlens.analyzers.tier2_frameworks.keras_worker --request req.json --response res.json

1. Patch ``keras.layers.Layer.__call__`` to record every call (input/output shapes, inclusive FLOPs).
2. Build the model: a ``keras.Model`` subclass, a function returning a Functional / Sequential
   model, or a model assigned at module level.
3. Functional models record their layer calls while they are built. Other models are called on
   ``keras.Input`` tensors (no data is computed). Keras creates the weights on that first call,
   in CPU memory: they are reported as real storage.
4. Module paths follow Tier 1 ids: attribute paths (``stem.conv``, ``blocks.0``) inside subclassed
   models, Keras layer names (``dense_1``) for Functional / Sequential roots.
"""

from __future__ import annotations

import os
import sys
from typing import Any

from archlens._wire.protocol import Ctx, PartialResult, error_info, run_worker
from archlens.analyzers.tier2_frameworks.common import (
    BATCH,
    call_args,
    call_record,
    combos,
    einsum_contraction,
    input_plan,
    kernel_flops,
    numel,
    shapes,
    spec_json,
)

WORKER_VERSION = "1.0"
_INTERNAL = {"compiled", "loss", "optimizer", "train_function", "test_function", "predict_function",
             "built", "trainable", "dtype_policy", "input_spec"}


class Recorder:
    """Class-level ``Layer.__call__`` hook: per-layer call list with inclusive FLOPs."""

    def __init__(self, keras: Any, batch: int):
        self.keras = keras
        self.batch = batch
        self.calls: dict[int, list[dict[str, Any]]] = {}
        self.objs: dict[int, Any] = {}
        self.stack: list[int] = []
        self.total = 0
        self.orig = keras.layers.Layer.__call__
        rec = self

        def hook(layer: Any, *args: Any, **kwargs: Any) -> Any:
            rec.stack.append(rec.total)
            seen = {id(x): len(rec.calls.get(id(x), [])) for x in _mha_projections(layer)}
            try:
                out = rec.orig(layer, *args, **kwargs)
            finally:
                f0 = rec.stack.pop()
            try:
                own = own_flops(layer, args, kwargs, out, rec.batch)
                # projections that ran without passing through __call__ (Functional construction)
                missed = [x for x in _mha_projections(layer)  # built during this very call
                          if len(rec.calls.get(id(x), [])) == seen.get(id(x), 0)]
                own += _projection_flops(layer, missed, list(args), rec.batch)
                rec.total += own
                rec.objs[id(layer)] = layer
                rec.calls.setdefault(id(layer), []).append(call_record(list(args), out, rec.total - f0, rec.batch))
            except Exception:  # noqa: BLE001 - recording must never break the model
                pass
            return out

        keras.layers.Layer.__call__ = hook

    def reset(self) -> None:
        self.calls.clear()
        self.objs.clear()
        self.stack.clear()
        self.total = 0

    def remove(self) -> None:
        self.keras.layers.Layer.__call__ = self.orig


_PROJ = ("_query_dense", "_key_dense", "_value_dense", "_output_dense")


def _mha_projections(layer: Any) -> list[Any]:
    if type(layer).__name__ != "MultiHeadAttention":
        return []
    return [p for p in (getattr(layer, a, None) for a in _PROJ) if p is not None]


def _projection_flops(layer: Any, missed: list[Any], args: list[Any], batch: int) -> int:
    if not missed:
        return 0
    ins = shapes(args, batch=batch)
    if not ins:
        return 0
    q = ins[0]
    v = ins[1] if len(ins) > 1 else q
    tokens = {"_query_dense": numel(q[:-1]), "_output_dense": numel(q[:-1]),
              "_key_dense": numel(v[:-1]), "_value_dense": numel(v[:-1])}
    total = 0
    for a in _PROJ:
        p = getattr(layer, a, None)
        k = getattr(p, "kernel", None) if p is not None and any(p is m for m in missed) else None
        if k is not None:
            total += 2 * tokens[a] * numel(_wshape(k))
    return total


def _wshape(w: Any) -> list[int]:
    return [int(d) for d in w.shape]


def own_flops(layer: Any, args: tuple, kwargs: dict, out: Any, batch: int) -> int:
    """FLOPs of the layer itself (sublayers called through ``__call__`` count on their own)."""
    if not type(layer).__module__.startswith(("keras", "tf_keras", "tensorflow")):
        return 0
    outs = shapes(out, batch=batch)
    ins = shapes(list(args), batch=batch)
    if not outs:
        return 0
    name = type(layer).__name__
    o = outs[0]
    if name == "MultiHeadAttention" and ins:
        q = ins[0]
        v = ins[1] if len(ins) > 1 else q
        h, kd = int(getattr(layer, "num_heads", 1)), int(getattr(layer, "key_dim", 0) or 0)
        vd = int(getattr(layer, "value_dim", None) or kd)
        tq, tk = (q[-2] if len(q) >= 3 else 1), (v[-2] if len(v) >= 3 else 1)
        return 2 * q[0] * h * tq * tk * (kd + vd)
    if "Depthwise" in name and getattr(layer, "depthwise_kernel", None) is not None:
        k = _wshape(layer.depthwise_kernel)
        return 2 * numel(o) * numel(k[:-2])
    if "Separable" in name and getattr(layer, "pointwise_kernel", None) is not None:
        dk, pk = _wshape(layer.depthwise_kernel), _wshape(layer.pointwise_kernel)
        mid = list(o[:-1]) + [dk[-2] * dk[-1]]
        return 2 * numel(mid) * numel(dk[:-2]) + 2 * numel(o) * pk[-2]
    cell = getattr(layer, "cell", None)
    if cell is not None and getattr(cell, "kernel", None) is not None and ins and len(ins[0]) >= 3:
        b, t = ins[0][0], ins[0][1]
        rk = getattr(cell, "recurrent_kernel", None)
        return 2 * b * t * (numel(_wshape(cell.kernel)) + (numel(_wshape(rk)) if rk is not None else 0))
    try:
        kernel = getattr(layer, "kernel", None)
    except Exception:  # noqa: BLE001 - e.g. a quantized layer without a plain kernel
        kernel = None
    if kernel is not None and hasattr(kernel, "shape"):
        eq = getattr(layer, "equation", None)
        k = _wshape(kernel)
        return kernel_flops(k, o, einsum_contraction(eq, k) if isinstance(eq, str) else None)
    if name in ("LayerNormalization", "BatchNormalization", "GroupNormalization", "RMSNormalization"):
        return 5 * numel(o)
    if name in ("Softmax", "Activation", "ReLU", "GELU", "LeakyReLU", "ELU", "PReLU", "Add", "Multiply",
                "Subtract", "Average"):
        return numel(o)
    return 0


# ----------------------------------------------------------------------------- paths
def module_paths(keras: Any, model: Any) -> dict[int, str]:
    """id(layer) -> Tier 1 style path."""
    Layer = keras.layers.Layer
    paths: dict[int, str] = {id(model): ""}

    def is_graph(m: Any) -> bool:
        return isinstance(m, keras.Sequential) or type(m).__name__ == "Functional"

    def add(obj: Any, path: str, depth: int) -> None:
        if id(obj) in paths and path != "":
            return
        paths[id(obj)] = path
        walk(obj, path, depth + 1)

    def walk(obj: Any, prefix: str, depth: int) -> None:
        if depth > 16:
            return
        pre = prefix + "." if prefix else ""
        if is_graph(obj):
            kids = [ly for ly in obj.layers if type(ly).__name__ != "InputLayer"]
            for i, ly in enumerate(kids):
                # root graphs use Keras layer names (as Tier 1 does); nested Sequential its indices
                add(ly, f"{pre}{ly.name}" if prefix == "" else f"{pre}{i}", depth)
            return
        for k, v in list(vars(obj).items()):
            if k.startswith("_") or k in _INTERNAL:
                continue
            visit(v, f"{pre}{k}", depth)

    def visit(v: Any, path: str, depth: int) -> None:
        if isinstance(v, Layer):
            add(v, path, depth)
        elif isinstance(v, list | tuple):
            for i, x in enumerate(v):
                visit(x, f"{path}.{i}", depth + 1)
        elif isinstance(v, dict):
            for k, x in v.items():
                visit(x, f"{path}.{k}", depth + 1)

    walk(model, "", 0)
    return paths


def _all_layers(keras: Any, model: Any) -> list[Any]:
    out, seen, todo = [], set(), [model]
    while todo:
        cur = todo.pop()
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        out.append(cur)
        try:
            todo.extend(cur._flatten_layers(include_self=False, recursive=False))
        except Exception:  # noqa: BLE001
            pass
    return out


def _weights_numel(ws: Any) -> int:
    try:
        return int(sum(numel(_wshape(w)) for w in ws))
    except Exception:  # noqa: BLE001
        return 0


# ----------------------------------------------------------------------------- build
def build(keras: Any, req: dict[str, Any]) -> Any:
    import importlib

    from archlens.analyzers.tier2_meta.worker import decode, import_entry

    entry = req["entry"]
    kind = entry.get("kind", "class")
    if kind == "module":
        mod = importlib.import_module(entry["module"]) if entry["module"] not in sys.modules \
            else importlib.reload(sys.modules[entry["module"]])
        models = [v for k, v in vars(mod).items() if isinstance(v, keras.Model) and not k.startswith("_")]
        if not models:
            raise RuntimeError(f"no keras.Model found at module level in {entry['file']}")
        return next((m for k, m in vars(mod).items() if k == "model" and m in models), models[0])
    obj = import_entry(req["repo_root"], entry["module"], entry["class"])
    args = decode(req.get("init_args") or [])
    kwargs = decode(req.get("init_kwargs") or {})
    return obj(*args, **kwargs)


def trace(ctx: Ctx) -> dict[str, Any]:
    req = ctx.request
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")  # symbolic: never claim GPU memory
    import logging
    import warnings

    warnings.filterwarnings("ignore")
    logging.getLogger("tensorflow").setLevel(logging.ERROR)
    root = req["repo_root"]
    os.chdir(root)
    if root not in sys.path:
        sys.path.insert(0, root)
    ctx.progress(5, "importing keras")
    import keras

    version = getattr(keras, "__version__", "?")
    batch = BATCH
    rec = Recorder(keras, batch)
    try:
        return _trace(ctx, keras, rec, version)
    finally:
        rec.remove()


def _trace(ctx: Ctx, keras: Any, rec: Recorder, version: str) -> dict[str, Any]:
    req = ctx.request
    name = req["entry"]["class"]
    first_err: BaseException | None = None
    attempts: list[dict[str, Any]] = [{}]
    plan: tuple[list[str], dict[str, list[Any]], dict[str, str]] | None = None
    tried = 0
    model = None
    chosen: dict[str, Any] = {}
    sources: dict[str, str] = {}
    graph = False
    while attempts and tried < 24:
        specs = attempts.pop(0)
        tried += 1
        keras.backend.clear_session()  # same layer names on every attempt
        rec.reset()
        ctx.progress(10 + min(tried, 10) * 3, f"building {name}")
        try:
            m = build(keras, req)
        except Exception as e:  # noqa: BLE001 - construction errors are final
            raise e
        graph_calls = [k for k in rec.calls if k != id(m)]
        if getattr(m, "inputs", None) and graph_calls:  # Functional: layers ran while it was built
            model, graph = m, True
            chosen = {getattr(t, "name", f"input_{i}"): ([int(d) if d is not None else rec.batch for d in t.shape],
                                                         str(getattr(t.dtype, "name", t.dtype)))
                      for i, t in enumerate(m.inputs)}
            sources = {k: "model" for k in chosen}
            break
        if plan is None:
            names, _ = call_args(m.call)
            per_arg, sources = input_plan(names, req, "int32")
            plan = (names, per_arg, sources)
            attempts = combos(names, per_arg)
            if not attempts:
                break
            continue  # retry from a clean session with the first input guess
        names = plan[0]
        try:
            inputs = [_kinput(keras, n, specs[n]) for n in names]
            m(*inputs)  # builds the weights
            rec.reset()
            m(*inputs)  # the recorded pass
        except Exception as e:  # noqa: BLE001 - try the next guess
            first_err = first_err or e
            continue
        model, chosen, sources = m, specs, plan[2]
        break

    if model is None:
        if first_err is not None:
            raise first_err
        raise RuntimeError("could not find inputs that the model accepts; set [model] input_shapes")

    ctx.progress(80, "collecting layers")
    paths = module_paths(keras, model)
    modules: dict[str, dict[str, Any]] = {}
    real_bytes = 0
    for layer in _all_layers(keras, model):
        path = paths.get(id(layer))
        if path is None:
            continue
        t = type(layer)
        calls = rec.calls.get(id(layer), [])
        ws = list(getattr(layer, "weights", []) or [])
        kids = [k for k in _all_layers(keras, layer) if k is not layer]
        modules[path] = {
            "type": t.__name__,
            "class_ref": f"{t.__module__}.{t.__qualname__}",
            "params": _weights_numel(ws),
            "trainable": _weights_numel(getattr(layer, "trainable_weights", []) or []),
            "leaf": not kids,
            "calls": calls[:64],
            "n_calls": len(calls),
        }
        if path == "":
            real_bytes = sum(numel(_wshape(w)) * _itemsize(w) for w in ws)
    root = modules[""]
    if graph and not root["calls"]:
        top = [c for k, cs in rec.calls.items() if k != id(model) and paths.get(k, "x").count(".") == 0
               for c in cs]
        root["calls"] = [{"in": [s[0] for s in chosen.values()], "out": [], "dtype": None,
                          "flops": sum(c["flops"] for c in top), "act_bytes_fp16": 0, "rf": None}]
    total_flops = root["calls"][0]["flops"] if root["calls"] else None
    outs = root["calls"][0]["out"] if root["calls"] and root["calls"][0]["out"] else \
        [s for o in (getattr(model, "outputs", None) or []) for s in shapes([o], batch=rec.batch)]
    state = {}
    for w in list(getattr(model, "weights", []) or [])[:50000]:
        state[str(getattr(w, "path", None) or w.name)] = _wshape(w)
    ctx.progress(100, "done")
    return {
        "worker_version": WORKER_VERSION,
        "framework": "tensorflow",
        "framework_version": f"keras {version}",
        "torch_version": "",
        "entry": req["entry"],
        "construction": {"device": "keras-symbolic", "all_params_meta": False, "param_tensors": len(state),
                         "real_storage_bytes": int(real_bytes), "cuda_memory_allocated": 0},
        "modules": modules,
        "state_shapes": state,
        "total_params": root["params"],
        "trainable_params": root["trainable"],
        "total_flops": total_flops,
        "inputs": [spec_json(n, s, sources.get(n, "inferred")) for n, s in chosen.items()],
        "outputs": outs,
        "sweep": [],
        "forward_ok": True,
        "forward_error": None,
    }


def _kinput(keras: Any, name: str, spec: Any) -> Any:
    if spec[0] == "tuple":  # call(self, inputs) with x, adj = inputs
        return tuple(keras.Input(batch_shape=tuple(s), dtype=d, name=f"{name}_{i}") for i, (s, d) in enumerate(spec[1]))
    return keras.Input(batch_shape=tuple(spec[0]), dtype=spec[1], name=name)


def _itemsize(w: Any) -> int:
    dt = str(getattr(getattr(w, "dtype", None), "name", getattr(w, "dtype", "float32")))
    return 2 if "16" in dt else 8 if "64" in dt else 1 if "8" in dt else 4


def main() -> int:
    return run_worker(trace)


__all__ = ["PartialResult", "error_info", "main", "trace"]

if __name__ == "__main__":
    sys.exit(main())

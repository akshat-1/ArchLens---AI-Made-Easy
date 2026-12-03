"""Tier 2 worker for JAX / Flax: exact shapes with zero memory (abstract evaluation).

STDLIB + JAX/FLAX ONLY. Runs inside the user's interpreter:

    python -m archlens.analyzers.tier2_frameworks.flax_worker --request req.json --response res.json

* linen: ``jax.eval_shape(model.init, ...)`` under ``nn.intercept_methods``, which reports every
  submodule call with its path (``block_0.token_mlp.Dense_1``) and abstract shapes.
* nnx: ``nnx.eval_shape`` builds an abstract module; it is then called inside ``jax.eval_shape``
  with each module class's ``__call__`` wrapped for the duration.

No array is ever allocated (checked with ``jax.live_arrays()``). Parameter counts come from the
abstract ``params`` tree, per-layer FLOPs analytically from kernel shapes, and the model total
from XLA's cost analysis of the lowered (not compiled) apply function.
"""

from __future__ import annotations

import inspect
import os
import sys
from typing import Any

from archlens._wire.protocol import Ctx, run_worker
from archlens.analyzers.tier2_frameworks.common import (
    SKIP_ARGS,
    call_args,
    call_record,
    combos,
    input_plan,
    numel,
    shapes,
    spec_json,
)

WORKER_VERSION = "1.0"
_FLAG_DEFAULTS = {"deterministic": True, "use_running_average": True}  # anything else (train, training): False


def own_flops(mod: Any, kernel: list[int] | None, args: tuple, out: Any) -> int:
    """FLOPs of the module itself: linear maps from the kernel, attention scores, norms."""
    outs = shapes(out)
    if not outs:
        return 0
    o = outs[0]
    name = type(mod).__name__
    if kernel and "Embed" not in name:
        feats = getattr(mod, "features", None) or getattr(mod, "out_features", None)
        out_size = numel(feats) if isinstance(feats, tuple | list) else int(feats) if isinstance(feats, int) else kernel[-1]
        return 2 * (numel(o) // max(1, out_size)) * numel(kernel)
    if "Attention" in name:
        ins = shapes(list(args))
        if ins and len(ins[0]) >= 3:  # scores q.k and weights.v: 2 matmuls of (Tq x Tk x width) per batch
            q = ins[0]
            kv = ins[1] if len(ins) > 1 and len(ins[1]) >= 3 else q
            width = int(getattr(mod, "qkv_features", None) or q[-1])
            return 2 * 2 * numel(q[:-2]) * q[-2] * kv[-2] * width
    if "Norm" in name:
        return 5 * numel(o)
    return 0


def _flag_kwargs(fn: Any) -> dict[str, Any]:
    """Required mode flags (``train``, ``deterministic``...) get their inference values."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return {}
    return {p.name: _FLAG_DEFAULTS.get(p.name, False) for p in sig.parameters.values()
            if p.name in SKIP_ARGS and p.default is p.empty and p.name != "rngs"}


def _make(jnp: Any, jax: Any, spec: Any) -> Any:
    if spec[0] == "tuple":
        return tuple(jax.ShapeDtypeStruct(tuple(s), getattr(jnp, d)) for s, d in spec[1])
    return jax.ShapeDtypeStruct(tuple(spec[0]), getattr(jnp, spec[1]))


def _tree_paths(tree: Any, prefix: str = "") -> dict[str, list[int]]:
    """Flatten ``{"block_0": {"Dense_0": {"kernel": SDS}}}`` -> ``{"block_0.Dense_0.kernel": shape}``."""
    out: dict[str, list[int]] = {}
    if isinstance(tree, dict) or hasattr(tree, "items"):
        for k, v in tree.items():
            out.update(_tree_paths(v, f"{prefix}.{k}" if prefix else str(k)))
    elif hasattr(tree, "shape"):
        out[prefix] = [int(d) for d in tree.shape]
    return out


def _subtree_params(flat: dict[str, list[int]], path: str) -> int:
    pre = path + "." if path else ""
    return sum(numel(s) for k, s in flat.items() if k.startswith(pre) or (not path))


def trace(ctx: Ctx) -> dict[str, Any]:
    req = ctx.request
    os.environ.setdefault("JAX_PLATFORMS", "cpu")  # abstract evaluation: no device memory needed
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import logging
    import warnings

    warnings.filterwarnings("ignore")
    logging.getLogger("jax").setLevel(logging.ERROR)
    root = req["repo_root"]
    os.chdir(root)
    ctx.progress(5, "importing jax / flax")
    import flax
    import jax
    import jax.numpy as jnp

    from archlens.analyzers.tier2_meta.worker import decode, import_entry

    entry = req["entry"]
    cls = import_entry(root, entry["module"], entry["class"])
    args = decode(req.get("init_args") or [])
    kwargs = decode(req.get("init_kwargs") or {})
    nnx_mod = getattr(flax, "nnx", None)
    is_nnx = req.get("framework") == "nnx" or (nnx_mod is not None and isinstance(cls, type)
                                               and issubclass(cls, nnx_mod.Module))
    ctx.progress(20, f"building {entry['class']} (abstract)")
    body = _trace_nnx if is_nnx else _trace_linen
    payload = body(ctx, jax, jnp, cls, args, kwargs)
    payload.update({
        "worker_version": WORKER_VERSION,
        "framework": "jax",
        "framework_version": f"jax {jax.__version__}, flax {flax.__version__}",
        "torch_version": "",
        "entry": entry,
        "sweep": [],
        "forward_ok": True,
        "forward_error": None,
    })
    live = len(jax.live_arrays())
    payload["construction"] = {"device": "jax-abstract", "all_params_meta": live == 0,
                               "param_tensors": len(payload["state_shapes"]), "real_storage_bytes": 0,
                               "cuda_memory_allocated": 0}
    if live:
        ctx.warn(f"{live} array(s) were allocated while tracing (module-level code in the repo).")
    ctx.progress(100, "done")
    return payload


def _attempts(ctx: Ctx, fn: Any) -> tuple[list[str], dict[str, list[Any]], dict[str, str], list[dict[str, Any]]]:
    names, _ = call_args(fn)
    per_arg, sources = input_plan(names, ctx.request, "int32")
    return names, per_arg, sources, combos(names, per_arg)


# ----------------------------------------------------------------------------- linen
def _trace_linen(ctx: Ctx, jax: Any, jnp: Any, cls: Any, args: list, kwargs: dict) -> dict[str, Any]:
    from flax import linen as nn

    model = cls(*args, **kwargs)
    names, _, sources, attempts = _attempts(ctx, model.__call__)
    flags = _flag_kwargs(model.__call__)
    calls: dict[str, list[dict[str, Any]]] = {}
    types: dict[str, Any] = {}
    stack: list[int] = []
    state = {"total": 0, "params": {}}

    def kernel_of(path: str) -> list[int] | None:
        node: Any = state["params"]
        for seg in [s for s in path.split(".") if s]:
            node = node.get(seg) if hasattr(node, "get") else None
            if node is None:
                return None
        k = node.get("kernel") if hasattr(node, "get") else None
        return [int(d) for d in k.shape] if k is not None and hasattr(k, "shape") else None

    def icpt(next_fun: Any, a: tuple, k: dict, context: Any) -> Any:
        if context.method_name != "__call__":
            return next_fun(*a, **k)
        m = context.module
        path = ".".join(str(p) for p in getattr(m, "path", ()) or ())
        stack.append(state["total"])
        try:
            out = next_fun(*a, **k)
        finally:
            f0 = stack.pop()
        try:
            state["total"] += own_flops(m, kernel_of(path), a, out)
            types.setdefault(path, type(m))
            calls.setdefault(path, []).append(call_record(list(a), out, state["total"] - f0))
        except Exception:  # noqa: BLE001 - recording must never break the model
            pass
        return out

    first_err: BaseException | None = None
    variables = chosen = None
    rngs = {"params": jax.random.PRNGKey(0), "dropout": jax.random.PRNGKey(1)}
    for specs in attempts:
        xs = [_make(jnp, jax, specs[n]) for n in names]
        try:  # pass 1: abstract init gives the parameter tree; pass 2 records with kernels known
            variables = jax.eval_shape(lambda *x: model.init(rngs, *x, **flags), *xs)
            state["params"] = variables.get("params", {})
            calls.clear()
            types.clear()
            state["total"] = 0
            with nn.intercept_methods(icpt):
                jax.eval_shape(lambda *x: model.init(rngs, *x, **flags), *xs)
            chosen = specs
            break
        except Exception as e:  # noqa: BLE001 - try the next input guess
            first_err = first_err or e
    if variables is None or chosen is None:
        raise first_err or RuntimeError("could not find inputs the model accepts; set [model] input_shapes")

    flat = _tree_paths(variables.get("params", {}))
    modules: dict[str, dict[str, Any]] = {}
    for path in sorted(set(calls) | {""}, key=lambda p: (p.count("."), p)):
        t = types.get(path, type(model))
        p = _subtree_params(flat, path)
        modules[path] = {"type": t.__name__, "class_ref": f"{t.__module__}.{t.__qualname__}", "params": p,
                         "trainable": p, "leaf": not any(q.startswith(path + ".") for q in calls) if path else False,
                         "calls": calls.get(path, [])[:64], "n_calls": len(calls.get(path, []))}
    xs = [_make(jnp, jax, chosen[n]) for n in names]
    total = _xla_flops(jax, lambda p, *x: model.apply({**variables, "params": p}, *x, **flags),
                       variables.get("params", {}), xs)
    return _finish(modules, flat, total, names, chosen, sources)


# ----------------------------------------------------------------------------- nnx
def _trace_nnx(ctx: Ctx, jax: Any, jnp: Any, cls: Any, args: list, kwargs: dict) -> dict[str, Any]:
    from flax import nnx

    try:
        takes_rngs = "rngs" in inspect.signature(cls.__init__).parameters  # nnx's metaclass hides it on cls
    except (TypeError, ValueError):
        takes_rngs = False
    need_rngs = takes_rngs and "rngs" not in kwargs

    def construct() -> Any:  # the Rngs must be created inside the abstract trace
        return cls(*args, **({**kwargs, "rngs": nnx.Rngs(0)} if need_rngs else kwargs))

    abstract = nnx.eval_shape(construct)
    graphdef, st = nnx.split(abstract)
    names, _, sources, attempts = _attempts(ctx, abstract.__call__)
    flags = _flag_kwargs(abstract.__call__)
    calls: dict[str, list[dict[str, Any]]] = {}
    totals = {"total": 0}

    def run(state: Any, *xs: Any) -> Any:
        m = nnx.merge(graphdef, state)
        paths = {id(mm): ".".join(str(p) for p in path) for path, mm in nnx.iter_modules(m)}
        mods = {id(mm): mm for _, mm in nnx.iter_modules(m)}
        stack: list[int] = []
        origs = {}
        for t in {type(mm) for mm in mods.values()}:
            if "__call__" not in vars(t):
                continue
            origs[t] = vars(t)["__call__"]

            def wrapped(self: Any, *a: Any, __orig: Any = origs[t], **k: Any) -> Any:
                stack.append(totals["total"])
                try:
                    out = __orig(self, *a, **k)
                finally:
                    f0 = stack.pop()
                try:
                    kern = getattr(self, "kernel", None)
                    shape = [int(d) for d in kern.shape] if kern is not None and hasattr(kern, "shape") else None
                    totals["total"] += own_flops(self, shape, a, out)
                    path = paths.get(id(self))
                    if path is not None:
                        calls.setdefault(path, []).append(call_record(list(a), out, totals["total"] - f0))
                except Exception:  # noqa: BLE001
                    pass
                return out

            t.__call__ = wrapped
        try:
            return m(*xs, **flags)
        finally:
            for t, o in origs.items():
                t.__call__ = o

    first_err: BaseException | None = None
    chosen = None
    for specs in attempts:
        calls.clear()
        totals["total"] = 0
        try:
            jax.eval_shape(run, st, *[_make(jnp, jax, specs[n]) for n in names])
            chosen = specs
            break
        except Exception as e:  # noqa: BLE001
            first_err = first_err or e
    if chosen is None:
        raise first_err or RuntimeError("could not find inputs the model accepts; set [model] input_shapes")

    modules: dict[str, dict[str, Any]] = {}
    flat: dict[str, list[int]] = {}
    for path_t, mm in nnx.iter_modules(abstract):
        path = ".".join(str(p) for p in path_t)
        shapes_ = [[int(d) for d in leaf.shape] for leaf in jax.tree_util.tree_leaves(nnx.state(mm, nnx.Param))
                   if hasattr(leaf, "shape")]
        p = sum(numel(s) for s in shapes_)
        if path == "":
            for k, v in _tree_paths(_pure(nnx.state(mm, nnx.Param))).items():
                flat[k] = v
        t = type(mm)
        kids = any(len(q) > len(path_t) and tuple(q[:len(path_t)]) == tuple(path_t)
                   for q, _ in nnx.iter_modules(mm) if q)
        modules[path] = {"type": t.__name__, "class_ref": f"{t.__module__}.{t.__qualname__}", "params": p,
                         "trainable": p, "leaf": not kids, "calls": calls.get(path, [])[:64],
                         "n_calls": len(calls.get(path, []))}

    def apply(state: Any, *xs: Any) -> Any:
        return nnx.merge(graphdef, state)(*xs, **flags)

    total = _xla_flops(jax, apply, st, [_make(jnp, jax, chosen[n]) for n in names])
    return _finish(modules, flat, total, names, chosen, sources)


def _pure(state: Any) -> Any:
    try:
        return state.to_pure_dict()
    except Exception:  # noqa: BLE001 - older flax
        return {}


# ----------------------------------------------------------------------------- shared
def _xla_flops(jax: Any, fn: Any, params: Any, xs: list[Any]) -> int | None:
    """Model FLOPs from XLA's cost analysis of the lowered function (nothing is compiled or run)."""
    try:
        ca = jax.jit(fn).lower(params, *xs).cost_analysis()
        if isinstance(ca, list | tuple):
            ca = ca[0] if ca else None
        f = ca.get("flops") if ca else None
        return int(f) if f and f > 0 else None
    except Exception:  # noqa: BLE001
        return None


def _finish(modules: dict[str, dict[str, Any]], flat: dict[str, list[int]], xla_total: int | None,
            names: list[str], chosen: dict[str, Any], sources: dict[str, str]) -> dict[str, Any]:
    root = modules[""]
    analytic = root["calls"][0]["flops"] if root["calls"] else None
    total = xla_total or analytic
    if root["calls"] and total:
        root["calls"][0]["flops"] = total
    return {
        "modules": modules,
        "state_shapes": dict(list(flat.items())[:50000]),
        "total_params": root["params"],
        "trainable_params": root["trainable"],
        "total_flops": total,
        "inputs": [spec_json(n, chosen[n], sources.get(n, "inferred")) for n in names],
        "outputs": root["calls"][0]["out"] if root["calls"] else [],
    }


def main() -> int:
    return run_worker(trace)


if __name__ == "__main__":
    sys.exit(main())

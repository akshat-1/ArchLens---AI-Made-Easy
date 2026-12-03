"""Helpers shared by the Keras and Flax Tier 2 workers. STDLIB ONLY (runs in the user's Python).

Shapes are plain ``list[int]``; anything with a ``.shape`` counts as a tensor (Keras symbolic
tensors, TF graph tensors, JAX tracers and ``ShapeDtypeStruct``).
"""

from __future__ import annotations

import inspect
from typing import Any

BATCH = 2
SEQ = 16
TOKEN_NAMES = {"tokens", "input_ids", "idx", "ids", "token_ids", "input_tokens", "tok", "toks", "src_tokens"}
SKIP_ARGS = {"training", "train", "mask", "deterministic", "use_running_average", "rngs", "return_attention_scores"}


def dims(shape: Any, batch: int = BATCH) -> list[int] | None:
    try:
        raw = shape.as_list() if hasattr(shape, "as_list") else list(shape)
    except (TypeError, ValueError):
        return None
    out = []
    for d in raw:
        if d is None:
            out.append(batch)  # symbolic batch dimension
        else:
            try:
                out.append(int(d))
            except (TypeError, ValueError):
                return None
    return out


def shapes(obj: Any, out: list[list[int]] | None = None, batch: int = BATCH, depth: int = 0) -> list[list[int]]:
    out = [] if out is None else out
    if depth > 4 or len(out) > 16:
        return out
    if hasattr(obj, "shape") and hasattr(obj, "dtype") and not isinstance(obj, type):
        d = dims(obj.shape, batch)
        if d is not None:
            out.append(d)
    elif isinstance(obj, list | tuple):
        for x in obj:
            shapes(x, out, batch, depth + 1)
    elif isinstance(obj, dict):
        for x in obj.values():
            shapes(x, out, batch, depth + 1)
    return out


def first_dtype(obj: Any) -> str | None:
    if hasattr(obj, "shape") and hasattr(obj, "dtype"):
        dt = obj.dtype
        return str(getattr(dt, "name", dt))
    if isinstance(obj, list | tuple):
        for x in obj:
            d = first_dtype(x)
            if d:
                return d
    if isinstance(obj, dict):
        return first_dtype(list(obj.values()))
    return None


def numel(shape: Any) -> int:
    n = 1
    for s in shape:
        n *= int(s)
    return n


def kernel_flops(kernel_shape: list[int], out_shape: list[int], contraction: int | None = None) -> int:
    """2 * outputs * contraction size. Dense / Conv kernels end in their single output dim
    (``(in, units)``, ``(kh, kw, cin, filters)``), so the contraction is everything before it."""
    k = list(kernel_shape)
    if contraction is None:
        contraction = numel(k[:-1]) if len(k) > 1 else 1
    return 2 * numel(out_shape) * max(1, contraction)


def einsum_contraction(equation: str, kernel_shape: list[int]) -> int | None:
    """Size of the dims summed over in ``"abc,cde->abde"`` (kernel letters missing from the output)."""
    try:
        lhs, out = equation.replace(" ", "").split("->")
        _, kern = lhs.split(",")
    except ValueError:
        return None
    if len(kern) != len(kernel_shape):
        return None
    return numel([d for c, d in zip(kern, kernel_shape, strict=True) if c not in out])


def call_record(args: Any, out: Any, flops: int, batch: int = BATCH) -> dict[str, Any]:
    outs = shapes(out, batch=batch)
    return {"in": shapes(args, batch=batch), "out": outs, "dtype": first_dtype(out), "flops": int(flops),
            "act_bytes_fp16": sum(2 * numel(s) for s in outs), "rf": None}


def call_args(fn: Any) -> tuple[list[str], list[str]]:
    """(required, optional) argument names of a model's call method (framework flags left out)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return [], []
    req, opt = [], []
    for p in sig.parameters.values():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) or p.name in ("self", *SKIP_ARGS):
            continue
        (req if p.default is p.empty else opt).append(p.name)
    return req, opt


def candidates(name: str, hint: dict[str, Any] | None, req: dict[str, Any], int_dtype: str) -> list[tuple[list[int], str]]:
    """Ranked (shape incl. batch, dtype) guesses for one call argument, channels last."""
    hint = hint or {}
    B = BATCH
    T = int((req.get("input_hints") or {}).get("seq") or SEQ)
    sp = int((req.get("input_hints") or {}).get("spatial") or 32)
    op, w = hint.get("op_type"), hint.get("in_width")
    out: list[tuple[list[int], str]] = []
    if name.lower() in TOKEN_NAMES or op == "Embedding":
        out.append(([B, T], int_dtype))
    if op == "Conv":
        rank = hint.get("rank") or 2
        c = w or 3
        out += [([B, *([sp] * rank), c], "float32")] + ([([B, T * 4, c], "float32")] if rank == 2 else [])
    if w:
        out += [([B, w], "float32"), ([B, T, w], "float32"), ([B, sp, sp, w], "float32")]
    out += [([B, sp, sp, 3], "float32"), ([B, T, 32], "float32"), ([B, 32], "float32"), ([B, T], int_dtype)]
    seen: set[tuple] = set()
    uniq = []
    for s, dt in out:
        if (tuple(s), dt) not in seen:
            seen.add((tuple(s), dt))
            uniq.append((s, dt))
    return uniq


def input_plan(names: list[str], req: dict[str, Any], int_dtype: str) -> tuple[dict[str, list[Any]], dict[str, str]]:
    """Per argument: the configured shape, or ranked guesses."""
    explicit: dict[str, Any] = req.get("input_shapes") or {}
    dtypes: dict[str, str] = req.get("input_dtypes") or {}
    hints: dict[str, Any] = (req.get("input_hints") or {}).get("first") or {}
    per_arg: dict[str, list[Any]] = {}
    sources: dict[str, str] = {}
    for i, n in enumerate(names):
        given = explicit.get(n) or (next(iter(explicit.values())) if len(names) == 1 and len(explicit) == 1 else None)
        if not given and len(names) == 1 and len(explicit) > 1:  # call(self, inputs) with x, adj = inputs
            per_arg[n] = [("tuple", [(list(v), _norm_dtype(dtypes.get(k) or "float32", int_dtype))
                                     for k, v in explicit.items()])]
            sources[n] = "config"
            continue
        if given:
            dt = dtypes.get(n) or (int_dtype if n.lower() in TOKEN_NAMES else "float32")
            per_arg[n] = [(list(given), _norm_dtype(dt, int_dtype))]
            sources[n] = "config"
        else:
            hint = hints.get(n) or (next(iter(hints.values())) if i == 0 and len(hints) == 1 else None)
            per_arg[n] = candidates(n, hint, req, int_dtype)
            sources[n] = "inferred"
    return per_arg, sources


def _norm_dtype(dt: str, int_dtype: str) -> str:
    return int_dtype if dt in ("int64", "long", "int32", "int") else {"float": "float32", "half": "float16"}.get(dt, dt)


def combos(names: list[str], per_arg: dict[str, list[Any]], limit: int = 24) -> list[dict[str, Any]]:
    import itertools

    if not names:
        return [{}]
    prod = sorted(itertools.product(*[list(enumerate(per_arg[n])) for n in names]), key=lambda c: sum(i for i, _ in c))
    return [{n: spec for n, (_, spec) in zip(names, c, strict=True)} for c in prod[:limit]]


def spec_json(name: str, spec: Any, source: str) -> dict[str, Any]:
    if spec[0] == "tuple":
        return {"name": name, "shape": None, "dtype": None, "source": source,
                "fields": {str(i): {"shape": s, "dtype": d} for i, (s, d) in enumerate(spec[1])}}
    return {"name": name, "shape": list(spec[0]), "dtype": spec[1], "source": source}

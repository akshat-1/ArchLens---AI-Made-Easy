"""Host side of Tier 2: build the worker request from the Tier 1 result, run it, cache it.

Never raises for worker problems: failures become a ``Tier2Outcome`` with a banner so the
orchestrator can keep serving the Tier 1 graph.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from archlens.analyzers.tier1_ast.analyze import Tier1Result, _bindings
from archlens.analyzers.tier1_ast.values import (
    UNKNOWN,
    ArgsNS,
    ConfigNode,
    DataclassInst,
    DictV,
    ParserObj,
    V,
    _Opaque,
    to_json,
)
from archlens.config import Settings
from archlens.ir.worker_schema import Tier2Payload, WorkerResponse
from archlens.jobs.cache import ResultCache, cache_key, env_fingerprint
from archlens.jobs.worker_launcher import WorkerLaunchError, run_worker, runtime_digest

SPATIAL_KEYS = ("img_size", "image_size", "input_size", "resolution", "img_res", "crop_size",
                "image_resolution", "input_resolution", "res")
SEQ_KEYS = ("seq_len", "max_seq_len", "block_size", "context_length", "max_len", "n_ctx",
            "max_length", "seq_length", "num_tokens", "max_position_embeddings")
MISSING: Any = object()


class Tier2Unavailable(Exception):
    pass


@dataclass
class Tier2Outcome:
    payload: Tier2Payload | None
    response: WorkerResponse | None
    banner: str | None = None
    cached: bool = False
    request: dict[str, Any] | None = None


# ----------------------------------------------------------------------------- encoding
def encode(v: V | Any) -> Any:
    """Tier 1 static value -> JSON the worker can rebuild (MISSING if not resolvable)."""
    x = v.value if isinstance(v, V) else v
    if x is UNKNOWN:
        return MISSING
    if isinstance(x, ConfigNode):
        if isinstance(x.data, dict):
            return {"__ns__": {str(k): _enc_or_none(x.child(k)) for k in x.data}}
        return to_json(x)
    if isinstance(x, DataclassInst):
        return {"__class__": x.cls.key, "kwargs": _enc_fields(x.fields)}
    if isinstance(x, ArgsNS | ParserObj):
        return {"__ns__": _enc_fields(x.fields)}
    if isinstance(x, DictV):
        return _enc_fields(x.items_)
    if isinstance(x, _Opaque):
        return MISSING
    if isinstance(x, tuple):
        items = [encode(i) for i in x]
        return MISSING if any(i is MISSING for i in items) else {"__tuple__": items}
    if isinstance(x, list):
        items = [encode(i) for i in x]
        return MISSING if any(i is MISSING for i in items) else items
    if isinstance(x, dict):
        out = {str(k): encode(i) for k, i in x.items()}
        return MISSING if any(i is MISSING for i in out.values()) else out
    j = to_json(x)
    return j if j is not None or x is None else MISSING


def _enc_or_none(v: V) -> Any:
    e = encode(v)
    return None if e is MISSING else e


def _enc_fields(fields: dict[str, V]) -> dict[str, Any]:
    out = {}
    for k, v in fields.items():
        e = encode(v)
        if e is not MISSING:
            out[k] = e
    return out


# ----------------------------------------------------------------------------- request
def _consumers(t1: Tier1Result) -> dict[str, str]:
    """input:<arg> -> first module node reached through op nodes."""
    ir = t1.ir
    kinds = {n.id: n.kind for n in ir.nodes}
    out_edges: dict[str, list[str]] = {}
    for e in ir.edges:
        out_edges.setdefault(e.source, []).append(e.target)
    res: dict[str, str] = {}
    for n in ir.nodes:
        if n.kind != "input":
            continue
        q, seen = deque(out_edges.get(n.id, [])), set()
        while q:
            cur = q.popleft()
            if cur in seen:
                continue
            seen.add(cur)
            if kinds.get(cur) in ("module", "container"):
                res[n.id.split(":", 1)[1]] = cur.split("#", 1)[0]
                break
            q.extend(out_edges.get(cur, []))
    return res


def _int_hint(env: dict[str, Any], keys: tuple[str, ...]) -> int | None:
    for k in keys:
        v = env.get(k)
        if isinstance(v, int) and not isinstance(v, bool) and 1 < v <= 8192:
            return v
        if isinstance(v, list | tuple) and v and isinstance(v[0], int):
            return int(v[0])
    return None


def build_request(t1: Tier1Result, settings: Settings, repo_root: Path) -> dict[str, Any]:
    meta = t1.ir.model_meta
    if meta is None:
        raise Tier2Unavailable("no nn.Module entry class was found")
    mod = t1.index.by_rel.get(meta.file_path)
    ci = mod.classes.get(meta.class_name) if mod else None
    if ci is None:
        raise Tier2Unavailable(f"entry class {meta.class_name} not found")
    args, kwargs = _bindings(ci, t1.facts)
    names: list[str] = []
    init = t1.index.mro_method(ci, "__init__")
    has_varargs = False
    if init is not None:
        a = init[1].args
        names = [p.arg for p in a.posonlyargs + a.args][1:]
        has_varargs = a.vararg is not None
    init_args: list[Any] = []
    init_kwargs: dict[str, Any] = {}
    skipped: list[str] = []
    for i, v in enumerate(args):
        e = encode(v)
        if i < len(names) and not has_varargs:
            if e is MISSING:
                skipped.append(names[i])
            else:
                init_kwargs[names[i]] = e
        elif e is not MISSING:
            init_args.append(e)
        else:
            skipped.append(f"arg{i}")
    for k, v in kwargs.items():
        e = encode(v)
        if e is MISSING:
            skipped.append(k)
        else:
            init_kwargs[k] = e
    init_kwargs.update(settings.model.init_kwargs)
    skipped = [s for s in skipped if s not in settings.model.init_kwargs]

    env = {k: to_json(v.value) for k, v in (t1.root.params.items() if t1.root else [])}
    env.update(init_kwargs)
    hints = {
        "consumers": _consumers(t1),
        "spatial": _int_hint(env, SPATIAL_KEYS),
        "seq": _int_hint(env, SEQ_KEYS),
    }
    return {
        "repo_root": str(repo_root),
        "entry": {"module": mod.dotted, "class": ci.name, "file": meta.file_path},
        "init_args": init_args,
        "init_kwargs": init_kwargs,
        "unresolved_init_args": skipped,
        "input_shapes": dict(settings.model.input_shapes),
        "input_dtypes": dict(settings.model.input_dtypes),
        "sweep_sizes": settings.model.sweep_sizes,
        "input_hints": hints,
    }


# ----------------------------------------------------------------------------- run
def failure_banner(resp: WorkerResponse, python: str, request: dict[str, Any] | None) -> str:
    err = resp.error
    if err is None:
        return "Tier 2 tracing failed for an unknown reason. Showing the Tier 1 static graph."
    if err.missing_module == "torch":
        return (f"Tier 2 needs PyTorch, but `{python}` has no `torch` installed. Showing the Tier 1 "
                "static graph. Point ArchLens at a torch environment with "
                "`archlens config --venv /path/to/python`.")
    if err.missing_module:
        return (f"Tier 2 could not import the model: it needs `{err.missing_module}`, which is not "
                f"installed in `{python}`. Install it there (`{python} -m pip install "
                f"{err.missing_module}`) or point ArchLens at the project's environment. "
                "Showing the Tier 1 static graph.")
    extra = ""
    if request and request.get("unresolved_init_args") and err.type == "TypeError":
        extra = (" Constructor arguments ArchLens could not resolve statically: "
                 f"{', '.join(request['unresolved_init_args'][:6])}. Set them under "
                 "[model] init_kwargs in .archlens.toml.")
    return f"Tier 2 tracing failed ({err.type}: {err.message[:300]}).{extra} Showing the Tier 1 static graph."


def run_tier2(
    t1: Tier1Result,
    settings: Settings,
    repo_root: Path,
    python: str,
    cache_dir: Path | None = None,
    timeout: float = 180.0,
    on_progress: Callable[[float, str], None] | None = None,
) -> Tier2Outcome:
    try:
        request = build_request(t1, settings, repo_root)
    except Tier2Unavailable as e:
        return Tier2Outcome(None, None, f"Tier 2 skipped: {e}.")
    cache = ResultCache(cache_dir / "tier2" if cache_dir else None)
    keyed = {k: v for k, v in request.items() if k != "repo_root"}
    key = cache_key("tier2", runtime_digest(), t1.ir.repo_hash, keyed, env_fingerprint(python))
    hit = cache.get(key)
    if hit is not None:
        resp = WorkerResponse.model_validate(hit)
        return Tier2Outcome(Tier2Payload.model_validate(resp.payload), resp, None, True, request)
    try:
        run = run_worker(python, "tier2", request, repo_root, timeout=timeout, on_progress=on_progress)
    except WorkerLaunchError as e:
        return Tier2Outcome(None, None, f"Tier 2 unavailable: {e}. Showing the Tier 1 static graph.")
    resp = run.response
    if resp.status == "error" or not resp.payload:
        return Tier2Outcome(None, resp, failure_banner(resp, python, request), False, request)
    try:
        payload = Tier2Payload.model_validate(resp.payload)
    except ValueError as e:
        return Tier2Outcome(None, resp, f"Tier 2 returned an invalid payload ({e}). Showing Tier 1.")
    cache.put(key, resp.model_dump(mode="json", by_alias=True))
    return Tier2Outcome(payload, resp, None, False, request)

"""Host side of Tier 2: build the worker request from the Tier 1 result, run it, cache it.

Never raises for worker problems: failures become a ``Tier2Outcome`` with a banner so the
orchestrator can keep serving the Tier 1 graph.
"""

from __future__ import annotations

import ast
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
from archlens.ir.worker_schema import ModuleRecord, Tier2Payload, WorkerResponse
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


WORKER_FOR = {"torch": "tier2", "keras": "tier2_keras", "flax": "tier2_flax", "nnx": "tier2_flax"}
FRAMEWORK_MODULES = {"torch": ("torch",), "keras": ("keras", "tensorflow"), "flax": ("jax", "flax"),
                     "nnx": ("jax", "flax")}


def _builder_request(t1: Tier1Result, settings: Settings, repo_root: Path) -> dict[str, Any]:
    """Keras Functional / Sequential model built by a function or at module level."""
    b = t1.builder
    meta = t1.ir.model_meta
    assert b is not None and meta is not None
    return {
        "repo_root": str(repo_root),
        "framework": "keras",
        "entry": {"module": b.mod.dotted, "class": b.name, "file": meta.file_path,  # type: ignore[attr-defined]
                  "kind": "function" if b.fdef is not None else "module"},
        "init_args": [],
        "init_kwargs": dict(settings.model.init_kwargs),
        "unresolved_init_args": [],
        "input_shapes": {**_builder_shapes(repo_root), **settings.model.input_shapes},
        "input_dtypes": dict(settings.model.input_dtypes),
        "sweep_sizes": [],
        "input_hints": {"consumers": _consumers(t1), "first": _first_layers(t1), "spatial": None, "seq": None},
        "host_notes": [],
        "default_dtype": None,
    }


def _builder_shapes(repo_root: Path) -> dict[str, list[int]]:
    """Input shapes recorded by the Builder (batch dim added), for Keras / Flax models."""
    import json

    from archlens.analyzers.tier1_ast.analyze import builder_inputs

    out = {k: [2, *v] for k, v in builder_inputs(repo_root).items()}
    try:
        spec = json.loads((repo_root / "archlens_model.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return out
    if isinstance(spec, dict) and (spec.get("input") or {}).get("kind") == "nodes" and "x" in out:
        n = out["x"][1]
        out["adj"] = [2, n, n]  # graph designs: node features + a dense adjacency matrix
    return out


def _builder_dtypes(repo_root: Path) -> dict[str, str]:
    import json

    try:
        spec = json.loads((repo_root / "archlens_model.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {"x": "int32"} if isinstance(spec, dict) and (spec.get("input") or {}).get("kind") == "tokens" else {}


_WIDTH_KEYS = ("in_features", "in_channels", "num_features", "embed_dim", "input_size", "din", "in_dim")


def _first_layers(t1: Tier1Result) -> dict[str, dict[str, Any]]:
    """input name -> what the first layer it reaches expects (op type, input width, conv rank)."""
    if t1.root is None:
        return {}
    by_id = {i.id: i for i in t1.root.walk()}
    out: dict[str, dict[str, Any]] = {}
    for name, nid in _consumers(t1).items():
        inst = by_id.get(nid)
        while inst is not None and inst.layer is None and inst.children:
            inst = next(iter(inst.children.values()))  # a block: its first layer
        if inst is None:
            continue
        width = inst.in_width
        for k in _WIDTH_KEYS:
            v = inst.params.get(k)
            if width is None and v is not None and v.known and isinstance(v.value, int):
                width = v.value
        op = inst.layer.op_type if inst.layer is not None else inst.op_type
        rank = 1 if "1D" in inst.label or "1d" in inst.label else 3 if "3D" in inst.label or "3d" in inst.label else 2
        out[name] = {"op_type": op, "in_width": width, "rank": rank, "label": inst.label}
    return out


def build_request(t1: Tier1Result, settings: Settings, repo_root: Path) -> dict[str, Any]:
    meta = t1.ir.model_meta
    if meta is None:
        raise Tier2Unavailable("no model entry was found")
    if t1.builder is not None:
        return _builder_request(t1, settings, repo_root)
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
    notes: list[str] = []
    if init is not None:
        _fill_config_objects(t1, init, len(init_args), init_kwargs, settings.model.init_kwargs, notes)
    for k, v in settings.model.init_kwargs.items():
        cur = init_kwargs.get(k)
        if isinstance(v, dict) and "__class__" not in v and isinstance(cur, dict) and "__class__" in cur:
            # `config = { with_encoder = false }` overrides fields of an auto-built config object
            init_kwargs[k] = {**cur, "kwargs": {**cur.get("kwargs", {}), **v}}
        else:
            init_kwargs[k] = v
    skipped = [s for s in skipped if s not in init_kwargs]

    env = {k: to_json(v.value) for k, v in (t1.root.params.items() if t1.root else [])}
    env.update(init_kwargs)
    hints = {
        "consumers": _consumers(t1),
        "spatial": _int_hint(env, SPATIAL_KEYS),
        "seq": _int_hint(env, SEQ_KEYS),
    }
    if t1.framework != "torch":
        hints["first"] = _first_layers(t1)
        return {
            "repo_root": str(repo_root),
            "framework": t1.framework,
            "entry": {"module": mod.dotted, "class": ci.name, "file": meta.file_path, "kind": "class"},
            "init_args": init_args,
            "init_kwargs": init_kwargs,
            "unresolved_init_args": skipped,
            "input_shapes": {**_builder_shapes(repo_root), **settings.model.input_shapes},
            "input_dtypes": {**_builder_dtypes(repo_root), **settings.model.input_dtypes},
            "sweep_sizes": [],
            "input_hints": hints,
            "host_notes": notes,
            "default_dtype": None,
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
        "host_notes": notes,
        "default_dtype": _default_dtype(t1, settings, notes),
    }


_DTYPES = {"bfloat16", "float16", "half", "float64", "double", "float32", "float"}


def _default_dtype(t1: Tier1Result, settings: Settings, notes: list[str]) -> str | None:
    """``torch.set_default_dtype(torch.bfloat16)`` in the repo's scripts -> build the same way."""
    if settings.model.default_dtype:
        return settings.model.default_dtype
    found: list[tuple[str, str]] = []
    for rel, mod in sorted(t1.index.by_rel.items()):
        if mod.tree is None or "set_default_dtype" not in mod.source:
            continue
        for n in ast.walk(mod.tree):
            if (isinstance(n, ast.Call) and n.args and t1.index.qualname(mod, n.func) == "torch.set_default_dtype"
                    and isinstance(n.args[0], ast.Attribute) and n.args[0].attr in _DTYPES):
                found.append((n.args[0].attr, f"{rel}:{n.lineno}"))
    picks = {d for d, _ in found}
    if len(picks) != 1:
        return None  # none, or scripts disagree: keep torch's float32 default
    dt = {"half": "float16", "double": "float64", "float": "float32"}.get(found[0][0], found[0][0])
    if dt != "float32":
        notes.append(f"built with torch default dtype {dt}, as {found[0][1]} sets it "
                     "(override with [model] default_dtype)")
    return dt

# ----------------------------------------------------------------------------- config objects
def _fill_config_objects(t1: Tier1Result, init: tuple[Any, Any], n_pos: int, init_kwargs: dict[str, Any],
                         user: dict[str, Any], notes: list[str]) -> None:
    """HF-style ``__init__(self, config)``: build the config class from the best-matching YAML."""
    from archlens.analyzers.tier1_ast.config_infer import infer_configs, required_params

    owner, fn = init
    req = [p.arg for p in required_params(fn)]
    skip = set(init_kwargs) | set(req[:n_pos])
    skip |= {k for k, v in user.items() if not isinstance(v, dict) or "__class__" in v}
    for ic in infer_configs(t1.index, owner, fn, skip):
        init_kwargs[ic.param] = {"__class__": ic.cls.key, "kwargs": dict(ic.kwargs), "bool_params": ic.bool_params}
        src = f"{len(ic.kwargs)} value(s) from {ic.source}" if ic.source else "its default values"
        notes.append(f"`{ic.param}` was built as {ic.cls.name}() using {src}; other fields keep the class "
                     f"defaults. Override them under [model] init_kwargs, e.g. {ic.param} = {{ ... }}.")


# ----------------------------------------------------------------------------- run
HUB_MARKERS = ("HF_HUB_OFFLINE", "OfflineModeIsEnabled", "LocalEntryNotFoundError", "offline mode",
               "huggingface.co", "couldn't connect to", "Cannot find the requested files in the disk cache")
_PRETRAINED_HINTS = ("pretrain", "with_", "load", "encoder", "backbone", "use_")


def _pretrained_flags(request: dict[str, Any] | None) -> list[str]:
    """`config = { with_encoder = false }`-style suggestions from boolean True constructor values."""
    out: list[str] = []

    def walk(d: Any, prefix: str) -> None:
        if not isinstance(d, dict):
            return
        if "__class__" in d:
            kw = d.get("kwargs", {})
            implied = {b: True for b in d.get("bool_params", []) if b not in kw}
            return walk({**implied, **kw}, prefix)
        for k, v in d.items():
            if v is True and any(h in k.lower() for h in _PRETRAINED_HINTS):
                out.append(f"{prefix}{k} = false" if not prefix else f"{prefix[:-1]} = {{ {k} = false }}")
            elif isinstance(v, dict) and not prefix:
                walk(v, f"{k}.")

    walk((request or {}).get("init_kwargs", {}), "")
    return out[:3]


def failure_banner(resp: WorkerResponse, python: str, request: dict[str, Any] | None) -> str:
    err = resp.error
    if err is None:
        return "Tier 2 tracing failed for an unknown reason. Showing the Tier 1 static graph."
    fw = (request or {}).get("framework", "torch")
    if fw != "torch" and err.missing_module in FRAMEWORK_MODULES.get(fw, ()):
        need = "TensorFlow / Keras" if fw == "keras" else "JAX and Flax"
        flag = "tf" if fw == "keras" else "jax"
        return (f"Tier 2 needs {need}, but `{python}` has no `{err.missing_module}` installed. Showing the "
                f"Tier 1 static graph. Point ArchLens at an environment that has it with "
                f"`archlens config --venv /path/to/python --framework {flag}`.")
    if err.missing_module == "torch":
        return (f"Tier 2 needs PyTorch, but `{python}` has no `torch` installed. Showing the Tier 1 "
                "static graph. Point ArchLens at a torch environment with "
                "`archlens config --venv /path/to/python`.")
    if err.missing_module:
        return (f"Tier 2 could not import the model: it needs `{err.missing_module}`, which is not "
                f"installed in `{python}`. Install it there (`{python} -m pip install "
                f"{err.missing_module}`) or point ArchLens at the project's environment. "
                "Showing the Tier 1 static graph.")
    msg = f"{err.type}: {err.message}"
    if any(s in msg for s in HUB_MARKERS):
        flags = _pretrained_flags(request)
        tip = (f" or switch it off for analysis under [model] init_kwargs ({', '.join(flags)})" if flags else
               " or disable the pretrained part under [model] init_kwargs")
        return ("Tier 2 stopped because the model downloads pretrained weights from the Hugging Face Hub, "
                "and ArchLens never downloads during analysis. Download them once with "
                f"`huggingface-cli download <repo-id>`{tip}. Showing the Tier 1 static graph.")
    extra = ""
    if request and request.get("unresolved_init_args") and err.type == "TypeError":
        extra = (" Constructor arguments ArchLens could not resolve statically: "
                 f"{', '.join(request['unresolved_init_args'][:6])}. Set them under "
                 "[model] init_kwargs in .archlens.toml.")
    detail = err.message[:300] or _failing_line(err.traceback, request) or "no message"
    return f"Tier 2 tracing failed ({err.type}: {detail}).{extra} Showing the Tier 1 static graph."


def _failing_line(tb: str | None, request: dict[str, Any] | None) -> str | None:
    """``model.py:122 `assert config.vocab_size is not None` `` from the innermost repo frame."""
    import re

    if not tb:
        return None
    root = (request or {}).get("repo_root") or ""
    frames = re.findall(r'File "([^"]+)", line (\d+), in [^\n]*\n\s+([^\n]+)', tb)
    mine = [f for f in frames if root and f[0].startswith(root)] or frames
    if not mine:
        return None
    file, line, code = mine[-1]
    rel = file[len(root):].lstrip("/\\") if root and file.startswith(root) else Path(file).name
    return f"{rel}:{line} `{code.strip()[:160]}`"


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
        return Tier2Outcome(_postprocess(Tier2Payload.model_validate(resp.payload), request, t1), resp, None, True,
                            request)
    try:
        run = run_worker(python, WORKER_FOR.get(request.get("framework", "torch"), "tier2"), request, repo_root,
                         timeout=timeout, on_progress=on_progress)
    except WorkerLaunchError as e:
        return Tier2Outcome(None, None, f"Tier 2 unavailable: {e}. Showing the Tier 1 static graph.")
    resp = run.response
    if resp.status == "error" or not resp.payload:
        return Tier2Outcome(None, resp, failure_banner(resp, python, request), False, request)
    try:
        payload = _postprocess(Tier2Payload.model_validate(resp.payload), request, t1)
    except ValueError as e:
        return Tier2Outcome(None, resp, f"Tier 2 returned an invalid payload ({e}). Showing Tier 1.")
    cache.put(key, resp.model_dump(mode="json", by_alias=True))
    return Tier2Outcome(payload, resp, None, False, request)


def _postprocess(payload: Tier2Payload, request: dict[str, Any], t1: Tier1Result) -> Tier2Payload:
    """Map Keras / Flax module paths onto Tier 1 ids (the cached response stays the raw worker output)."""
    fw = request.get("framework", "torch")
    if fw == "torch":
        return payload
    mods = {k: v.model_dump(by_alias=True) for k, v in payload.modules.items()}
    if fw in ("flax", "nnx"):
        mods = align_flax_paths(mods, {n.id for n in t1.ir.nodes})
    mods = fill_framework_gaps(mods, t1.ir)
    return payload.model_copy(update={"modules": {k: ModuleRecord.model_validate(v) for k, v in mods.items()}})


def align_flax_paths(modules: dict[str, Any], ids: set[str]) -> dict[str, Any]:
    """Flax names list items ``layers_0`` (setup lists) where Tier 1 says ``layers.0``."""
    import re

    out: dict[str, Any] = {}
    for path, rec in modules.items():
        new = path
        if path and path not in ids:
            segs = path.split(".")
            fixed: list[str] = []
            for seg in segs:
                m = re.fullmatch(r"(.+)_(\d+)", seg)
                cand = ".".join([*fixed, seg])
                if m and not any(i == cand or i.startswith(cand + ".") for i in ids):
                    alt = ".".join([*fixed, m.group(1), m.group(2)])
                    if any(i == alt or i.startswith(alt + ".") or i == ".".join([*fixed, m.group(1), "0"]) for i in ids):
                        fixed += [m.group(1), m.group(2)]
                        continue
                fixed.append(seg)
            new = ".".join(fixed)
        out.setdefault(new, rec)
    return out


def fill_framework_gaps(modules: dict[str, Any], ir: Any) -> dict[str, Any]:
    """Keras / Flax have no module object for a list of layers, and never build a layer that is
    never called. Tier 1 shows both: give them records so they don't read as missing."""
    out = dict(modules)
    for n in sorted(ir.nodes, key=lambda n: -n.id.count(".")):
        if n.id in out or n.kind not in ("container", "module"):
            continue
        pre = n.id + "."
        kids = [rec for p, rec in out.items() if p.startswith(pre) and "." not in p[len(pre):]]
        if n.kind == "container" and kids:
            params = sum(int(k.get("params", 0)) for k in kids)
            out[n.id] = {"type": n.label or "list", "class_ref": "builtins.list", "params": params,
                         "trainable": sum(int(k.get("trainable", 0)) for k in kids), "leaf": False,
                         "calls": [], "n_calls": 0}
        elif n.kind == "module" and n.static_param_count == 0 and not kids:
            out[n.id] = {"type": n.label, "class_ref": n.class_ref or n.label, "params": 0, "trainable": 0,
                         "leaf": True, "calls": [], "n_calls": 0}  # declared, never called: no weights
    return out


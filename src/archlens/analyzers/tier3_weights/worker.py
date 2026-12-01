"""Tier 3 worker: checkpoint loading, weight health, spectral lab and checkpoint drift.

    python -m archlens.analyzers.tier3_weights.worker --request req.json --response res.json

STDLIB + torch only (``safetensors`` / ``onnx`` are used when installed). Tensors are processed one
at a time (safetensors and zip ``.pt`` files are memory-mapped), so a checkpoint never has to fit
in RAM twice.

Request::

    {"weights": path, "weights_before": path | null, "allow_unsafe_pickle": false,
     "device": "auto", "spectral": "auto" | "on" | "off", "max_svd_elems": 4000000}

Security: ``.pt``/``.pth``/``.ckpt`` load with ``weights_only=True``. A pickle that needs arbitrary
classes is rejected (``UnsafePickleRejected``) unless the user explicitly allows unsafe pickles.
"""

from __future__ import annotations

import json
import mmap
import os
import re
import struct
import warnings
from typing import Any

from archlens._wire.protocol import Ctx, run_worker

WORKER_VERSION = "3.0"
DEAD_ABS = 1e-8
MAX_TENSORS = 20000
CONTAINER_KEYS = ("state_dict", "model_state_dict", "model", "module", "ema", "ema_model", "net",
                  "network", "params", "weights")
_ST_DTYPES = {"F64": "float64", "F32": "float32", "F16": "float16", "BF16": "bfloat16", "I64": "int64",
              "I32": "int32", "I16": "int16", "I8": "int8", "U8": "uint8", "BOOL": "bool",
              "F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2"}


class UnsafePickleRejected(Exception):
    pass


# ----------------------------------------------------------------------------- loaders
def _safetensors_stdlib(path: str) -> tuple[dict[str, Any], dict[str, Any], Any]:
    """Lazy safetensors reader without the ``safetensors`` package (header + mmap + frombuffer)."""
    import torch

    f = open(path, "rb")  # noqa: SIM115 - kept open for the mmap's lifetime
    n = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(n))
    meta = header.pop("__metadata__", {}) or {}
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    base = 8 + n

    def loader(key: str) -> Any:
        info = header[key]
        lo, hi = info["data_offsets"]
        dtype = getattr(torch, _ST_DTYPES[info["dtype"]])
        shape = info["shape"]
        if hi == lo:
            return torch.empty(shape, dtype=dtype)
        buf = memoryview(mm)[base + lo: base + hi]
        with warnings.catch_warnings():  # read-only mmap: we never write to these tensors
            warnings.simplefilter("ignore", UserWarning)
            return torch.frombuffer(buf, dtype=dtype).reshape(shape)

    keys = {k: {"shape": v["shape"], "dtype": _ST_DTYPES.get(v["dtype"], v["dtype"])} for k, v in header.items()}
    return keys, meta, loader


def _load_safetensors(path: str) -> tuple[dict[str, Any], dict[str, Any], Any]:
    try:
        from safetensors import safe_open
    except ImportError:
        return _safetensors_stdlib(path)
    h = safe_open(path, framework="pt", device="cpu")
    keys = {}
    for k in h.keys():
        sl = h.get_slice(k)
        keys[k] = {"shape": list(sl.get_shape()), "dtype": str(sl.get_dtype()).lower()}
    return keys, dict(h.metadata() or {}), h.get_tensor


def _pick_state(obj: Any, trail: str = "") -> tuple[dict[str, Any], str | None]:
    """The tensor mapping inside a checkpoint ({"model": sd, "optimizer": ...} -> sd)."""
    import torch

    if isinstance(obj, dict):
        tensors = {k: v for k, v in obj.items() if isinstance(k, str) and isinstance(v, torch.Tensor)}
        if tensors and len(tensors) >= max(1, len(obj) // 2):
            return tensors, trail or None
        for key in CONTAINER_KEYS:
            if isinstance(obj.get(key), dict):
                sd, where = _pick_state(obj[key], f"{trail}.{key}" if trail else key)
                if sd:
                    return sd, where
        best: tuple[dict[str, Any], str | None] = ({}, None)
        for k, v in obj.items():
            if isinstance(v, dict) and isinstance(k, str):
                sd, where = _pick_state(v, f"{trail}.{k}" if trail else k)
                if len(sd) > len(best[0]):
                    best = (sd, where)
        if best[0]:
            return best
        return tensors, trail or None
    if hasattr(obj, "state_dict") and callable(obj.state_dict):  # a whole pickled nn.Module
        return _pick_state(obj.state_dict(), trail)
    return {}, None


def _load_torch(path: str, allow_unsafe: bool) -> tuple[dict[str, Any], dict[str, Any], Any]:
    import pickle

    import torch

    def load(weights_only: bool) -> Any:
        try:
            return torch.load(path, map_location="cpu", weights_only=weights_only, mmap=True)
        except RuntimeError as e:  # legacy (non-zip) files cannot be memory-mapped
            if "mmap" not in str(e).lower():
                raise
            return torch.load(path, map_location="cpu", weights_only=weights_only)

    try:
        obj = load(True)
    except pickle.UnpicklingError as e:
        if not allow_unsafe:
            raise UnsafePickleRejected(
                "This checkpoint contains pickled Python objects beyond plain tensors, so loading it "
                "would run arbitrary code. ArchLens refused (weights_only=True). If you trust the file, "
                "pass --allow-unsafe-pickle or set [security] allow_unsafe_pickle = true. "
                f"Details: {str(e).splitlines()[0][:300]}"
            ) from None
        obj = load(False)
    sd, where = _pick_state(obj)
    keys = {k: {"shape": list(v.shape), "dtype": str(v.dtype).replace("torch.", "")} for k, v in sd.items()}
    meta = {"container_key": where} if where else {}
    return keys, meta, sd.__getitem__


def _load_onnx(path: str) -> tuple[dict[str, Any], dict[str, Any], Any]:
    import onnx
    import torch
    from onnx import numpy_helper

    m = onnx.load(path, load_external_data=True)
    inits = {i.name: i for i in m.graph.initializer}
    keys = {k: {"shape": list(v.dims), "dtype": onnx.helper.tensor_dtype_to_np_dtype(v.data_type).name}
            for k, v in inits.items()}
    return keys, {"producer": m.producer_name}, lambda k: torch.from_numpy(numpy_helper.to_array(inits[k]).copy())


def load_checkpoint(path: str, allow_unsafe: bool = False) -> tuple[str, dict[str, Any], dict[str, Any], Any]:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".safetensors":
        return ("safetensors", *_load_safetensors(path))
    if ext == ".onnx":
        return ("onnx", *_load_onnx(path))
    return ("pt", *_load_torch(path, allow_unsafe))


# ----------------------------------------------------------------------------- statistics
def _median_abs(t: Any) -> float:
    import torch

    flat = t.reshape(-1)
    if flat.numel() > 1_000_000:  # deterministic strided sample keeps this O(1M)
        flat = flat[:: flat.numel() // 1_000_000 + 1]
    return float(torch.median(flat.abs()))


def _esd_alpha(s: Any) -> float | None:
    """Power-law exponent of the empirical spectral density (eigenvalues of W^T W), Hill/MLE fit
    over the upper half of the spectrum. Heavy-tailed (alpha ~2-4) is typical of trained layers;
    alpha > 6 suggests an under-trained layer, alpha < 2 an over-fit one."""
    import torch

    lam = (s.double() ** 2).sort(descending=True).values
    lam = lam[lam > 0]
    n = lam.numel()
    if n < 10:
        return None
    k = max(5, n // 2)
    xmin = lam[k - 1]
    denom = float(torch.log(lam[:k] / xmin).sum())
    return round(1.0 + k / denom, 3) if denom > 0 else None


_EMB = re.compile(r"(^|_)(emb|embed|embedding|embeddings|wte|wpe|embed_tokens|tok_embeddings|word_embeddings|"
                  r"position_embeddings|token_embedding|pos_embed|lm_head)$")


def _is_embedding(key: str) -> bool:
    """Embedding tables have one row per token: unused rows are not "dead units"."""
    parts = key.lower().split(".")
    return len(parts) >= 2 and bool(_EMB.search(parts[-2]))


def tensor_stats(key: str, t: Any, dev: Any, spectral: bool, max_svd: int) -> dict[str, Any]:
    import torch

    shape = list(t.shape)
    out: dict[str, Any] = {"shape": shape, "dtype": str(t.dtype).replace("torch.", ""), "numel": t.numel()}
    if not (t.is_floating_point() or t.is_complex()) or t.numel() == 0:
        return out
    w = t.detach().to(dev, dtype=torch.float32)
    nan = int(torch.isnan(w).sum())
    inf = int(torch.isinf(w).sum())
    fin = w[torch.isfinite(w)] if (nan or inf) else w
    zero = int((fin == 0).sum())
    out.update(nan=nan, inf=inf, zero=zero, sparsity_pct=round(100.0 * zero / max(1, t.numel()), 4),
               l2=float(torch.linalg.vector_norm(fin)) if fin.numel() else 0.0)
    if fin.numel() > 1:
        med = _median_abs(fin)
        mx = float(fin.abs().max())
        out["outlier_ratio"] = round(mx / med, 3) if med > 0 else None
    leaf = key.rsplit(".", 1)[-1]
    if t.dim() >= 2 and leaf == "weight" and not _is_embedding(key):
        rows = w.reshape(shape[0], -1)
        norms = torch.linalg.vector_norm(torch.nan_to_num(rows, nan=1.0), dim=1)
        dead = (norms <= DEAD_ABS).nonzero().flatten().tolist()
        out.update(dead_units=len(dead), dead_unit_pct=round(100.0 * len(dead) / shape[0], 4), dead_idx=dead[:16])
        if spectral and not nan and not inf and t.numel() <= max_svd and min(rows.shape) >= 2:
            try:
                s = torch.linalg.svdvals(rows)
                smax, smin = float(s[0]), float(s[-1])
                p = s / s.sum()
                erank = float(torch.exp(-(p * torch.log(p.clamp_min(1e-30))).sum()))
                out.update(spectral_norm=round(smax, 6),
                           condition_number=round(smax / smin, 3) if smin > 0 else None,
                           effective_rank_ratio=round(erank / s.numel(), 4), esd_alpha=_esd_alpha(s))
            except Exception as e:  # noqa: BLE001 - SVD may not converge on pathological weights
                out["spectral_error"] = f"{type(e).__name__}: {str(e)[:120]}"
    return out


def drift(a: Any, b: Any, dev: Any) -> dict[str, Any]:
    import torch

    if not (a.is_floating_point() and b.is_floating_point()) or a.shape != b.shape:
        return {}
    x = a.detach().to(dev, dtype=torch.float32).reshape(-1)
    y = b.detach().to(dev, dtype=torch.float32).reshape(-1)
    if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
        return {"drift_nonfinite": True}
    d = float(torch.linalg.vector_norm(x - y))
    nb = float(torch.linalg.vector_norm(y))
    na = float(torch.linalg.vector_norm(x))
    cos = float(torch.dot(x, y) / (na * nb)) if na > 0 and nb > 0 else None
    return {"delta_l2": d, "before_l2": nb, "drift_rel": round(d / nb, 6) if nb > 0 else None,
            "cosine": round(cos, 6) if cos is not None else None}


# ----------------------------------------------------------------------------- main
def analyze(ctx: Ctx) -> dict[str, Any]:
    import torch

    from archlens._wire.device_backend import get_backend

    req = ctx.request
    be = get_backend(req.get("device") or "auto")
    dev = be.device
    allow = bool(req.get("allow_unsafe_pickle"))
    ctx.progress(2, "opening checkpoint")
    fmt, keys, meta, get = load_checkpoint(req["weights"], allow)
    before = None
    if req.get("weights_before"):
        ctx.progress(4, "opening the earlier checkpoint")
        _, bkeys, _, bget = load_checkpoint(req["weights_before"], allow)
        before = (bkeys, bget)
    mode = req.get("spectral") or "auto"
    max_svd = int(req.get("max_svd_elems") or 4_000_000)
    spectral = mode != "off"
    if mode == "auto" and be.kind == "cpu":
        max_svd = min(max_svd, 1_000_000)  # keep CPU runs snappy; "on" lifts the cap
    names = list(keys)[:MAX_TENSORS]
    if len(keys) > MAX_TENSORS:
        ctx.warn(f"checkpoint has {len(keys)} tensors; analyzed the first {MAX_TENSORS}")
    tensors: dict[str, Any] = {}
    n_svd = 0
    with torch.no_grad():
        for i, k in enumerate(names):
            if i % 25 == 0:
                ctx.progress(5 + 90 * i / max(1, len(names)), f"{k} ({i + 1}/{len(names)})")
            try:
                t = get(k)
                st = tensor_stats(k, t, dev, spectral, max_svd)
                n_svd += "spectral_norm" in st
                if before is not None and k in before[0]:
                    st.update(drift(t, before[1](k), dev))
                tensors[k] = st
            except Exception as e:  # noqa: BLE001 - one bad tensor must not sink the report
                tensors[k] = {"shape": keys[k]["shape"], "dtype": keys[k]["dtype"],
                              "error": f"{type(e).__name__}: {str(e)[:200]}"}
    payload: dict[str, Any] = {
        "worker_version": WORKER_VERSION, "torch_version": torch.__version__, "format": fmt,
        "path": req["weights"], "file_bytes": os.path.getsize(req["weights"]), "metadata": meta,
        "device": be.describe(), "tensors": tensors, "spectral_count": n_svd,
    }
    if before is not None:
        payload["before"] = {"path": req["weights_before"],
                             "only_before": sorted(set(before[0]) - set(keys))[:200],
                             "only_after": sorted(set(keys) - set(before[0]))[:200]}
    nonfinite = sum(1 for s in tensors.values() if s.get("nan") or s.get("inf"))
    if nonfinite:
        ctx.warn(f"{nonfinite} tensor(s) contain NaN/Inf values")
    ctx.progress(100, "done")
    return payload


def main() -> int:
    return run_worker(analyze)


if __name__ == "__main__":
    raise SystemExit(main())

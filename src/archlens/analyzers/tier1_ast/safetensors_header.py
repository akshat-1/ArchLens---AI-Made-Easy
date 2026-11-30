"""Torch-free safetensors header reader/writer (format: u64 LE header length + JSON header + data)."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

DTYPE_SIZES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1,
    "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1,
}
MAX_HEADER = 100 * 1024 * 1024


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dtype: str
    shape: tuple[int, ...]
    offsets: tuple[int, int]

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n


class SafetensorsError(ValueError):
    pass


def read_header(path: Path) -> tuple[dict[str, TensorInfo], dict[str, str]]:
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise SafetensorsError("file too small")
        (n,) = struct.unpack("<Q", raw)
        if n > MAX_HEADER:
            raise SafetensorsError("header too large")
        header = json.loads(f.read(n).decode("utf-8"))
    meta = header.pop("__metadata__", {}) or {}
    tensors = {}
    for k, v in header.items():
        if v["dtype"] not in DTYPE_SIZES:
            raise SafetensorsError(f"unknown dtype {v['dtype']}")
        tensors[k] = TensorInfo(k, v["dtype"], tuple(v["shape"]), tuple(v["data_offsets"]))  # type: ignore[arg-type]
    return tensors, meta


_PACK = {"F32": "f", "F64": "d", "I64": "q", "I32": "i", "F16": "e", "U8": "B", "I8": "b"}


def write_tensors(
    path: Path,
    tensors: dict[str, tuple[str, tuple[int, ...], list[float]]],
    metadata: dict[str, str] | None = None,
) -> None:
    """Write tensors {name: (dtype, shape, flat_values)} deterministically (no torch needed)."""
    header: dict[str, object] = {}
    blobs: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        dtype, shape, values = tensors[name]
        n = 1
        for d in shape:
            n *= d
        if len(values) != n:
            raise SafetensorsError(f"{name}: {len(values)} values for shape {shape}")
        data = struct.pack(f"<{n}{_PACK[dtype]}", *values)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(data)]}
        blobs.append(data)
        offset += len(data)
    if metadata:
        header["__metadata__"] = metadata
    hb = json.dumps(header, separators=(",", ":"), sort_keys=True).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)

"""Deterministic, torch-free generation of micro checkpoints for examples and tests."""

from __future__ import annotations

import math
from pathlib import Path

from archlens.analyzers.tier1_ast.safetensors_header import write_tensors


class _LCG:
    """Tiny deterministic PRNG (numerical recipes LCG) so fixtures are byte-stable."""

    def __init__(self, seed: int):
        self.state = seed & 0xFFFFFFFF

    def uniform(self) -> float:
        self.state = (1664525 * self.state + 1013904223) & 0xFFFFFFFF
        return self.state / 0xFFFFFFFF * 2.0 - 1.0


def _conv(rng: _LCG, cout: int, cin: int, k: int = 3) -> tuple[tuple[int, ...], list[float]]:
    bound = 1.0 / math.sqrt(cin * k * k)
    return (cout, cin, k, k), [round(rng.uniform() * bound, 6) for _ in range(cout * cin * k * k)]


def _bn(prefix: str, n: int, out: dict) -> None:
    out[f"{prefix}.weight"] = ("F32", (n,), [1.0] * n)
    out[f"{prefix}.bias"] = ("F32", (n,), [0.0] * n)
    out[f"{prefix}.running_mean"] = ("F32", (n,), [0.0] * n)
    out[f"{prefix}.running_var"] = ("F32", (n,), [1.0] * n)
    out[f"{prefix}.num_batches_tracked"] = ("I64", (), [100])


def buggy_cnn_state(width: int = 8, num_classes: int = 10) -> dict:
    """A state_dict-shaped mapping for examples/buggy_cnn BuggyCNN(width=8).

    Contains exactly one NaN (stem.conv.weight[0,0,0,0]) and one dead output channel
    (stage2.0.conv2.weight[3] all zeros).
    """
    rng = _LCG(1234)
    t: dict[str, tuple[str, tuple[int, ...], list[float]]] = {}

    def conv(name: str, cout: int, cin: int) -> None:
        shape, vals = _conv(rng, cout, cin)
        t[name] = ("F32", shape, vals)

    conv("stem.conv.weight", width, 3)
    _bn("stem.bn", width, t)
    for stage, ch in (("stage1", width), ("stage2", width * 2)):
        for i in range(2):
            p = f"{stage}.{i}"
            conv(f"{p}.conv1.conv.weight", ch, ch)
            _bn(f"{p}.conv1.bn", ch, t)
            conv(f"{p}.conv2.weight", ch, ch)
            _bn(f"{p}.bn2", ch, t)
        if stage == "stage1":
            conv("down.conv.weight", width * 2, width)
            _bn("down.bn", width * 2, t)
    fc_bound = 1.0 / math.sqrt(width * 2)
    t["head.fc.weight"] = ("F32", (num_classes, width * 2), [round(rng.uniform() * fc_bound, 6) for _ in range(num_classes * width * 2)])
    t["head.fc.bias"] = ("F32", (num_classes,), [0.0] * num_classes)

    # Intentional defects for Tier 3 demos/tests.
    dt, shape, vals = t["stem.conv.weight"]
    vals[0] = float("nan")
    dt, shape, vals = t["stage2.0.conv2.weight"]
    per_out = shape[1] * shape[2] * shape[3]
    for j in range(3 * per_out, 4 * per_out):
        vals[j] = 0.0
    return t


def make_micro_weights(path: Path) -> Path:
    write_tensors(
        Path(path),
        buggy_cnn_state(),
        metadata={"format": "pt", "archlens_fixture": "buggy_cnn", "defects": "1 NaN; 1 dead channel"},
    )
    return Path(path)

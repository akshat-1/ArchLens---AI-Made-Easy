"""Run generated model files in a framework interpreter; compare with the builder's prediction."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from archlens.scratch.model import ModelSpec, check
from archlens.scratch.service import generate

from .designs import RECURRENT, all_designs


def expected_shape(spec: ModelSpec) -> tuple[int, ...]:
    res, plan = check(spec)
    assert res.ok, res.errors
    y = plan[-1][4]
    dims = y.dims
    if y.kind == "image" and spec.framework != "pytorch":
        dims = (dims[1], dims[2], dims[0])
    return (2, *dims)


def run_all(framework: str, python: str, tmp: Path) -> list[str]:
    bad = []
    for name, d in all_designs(framework).items():
        spec = ModelSpec.model_validate({"name": "Net", "framework": framework, **d})
        res, _ = check(spec)
        f = tmp / f"{framework}_{name}.py"
        f.write_text(generate(spec), encoding="utf-8")
        r = subprocess.run([python, str(f)], capture_output=True, text=True, timeout=600)
        m = re.search(r"output: \(([\d, ]+)\) \| parameters: (\d+)", r.stdout)
        if r.returncode or not m:
            bad.append(f"{name}: crashed: {(r.stderr or r.stdout).strip().splitlines()[-1:]}")
            continue
        got = tuple(int(v) for v in m.group(1).replace(" ", "").strip(",").split(","))
        if got != expected_shape(spec):
            bad.append(f"{name}: output {got} != predicted {expected_shape(spec)}")
        n = int(m.group(2))
        exact = framework == "pytorch" or name.split("starter_")[-1] not in RECURRENT | {"lstm", "gpt", "transformer"}
        if exact and n != res.total_params and not (framework != "pytorch" and "BatchNorm" in str(d)):
            bad.append(f"{name}: {n} parameters != predicted {res.total_params}")
    return bad

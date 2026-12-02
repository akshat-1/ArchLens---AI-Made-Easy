"""Builder service: check, generate, save and load designs (used by the API and the CLI)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from archlens.scratch.model import FRAMEWORKS, CheckResult, ModelSpec, check

SPEC_FILE = "archlens_model.json"
REQUIREMENTS = {"pytorch": "torch>=2.1\n", "tensorflow": "tensorflow>=2.16\n", "jax": "jax>=0.4.30\nflax>=0.8\n"}


class SaveError(ValueError):
    pass


def generate(spec: ModelSpec) -> str:
    if spec.framework == "pytorch":
        from archlens.scratch.gen_torch import generate as g
    elif spec.framework == "tensorflow":
        from archlens.scratch.gen_tf import generate as g
    else:
        from archlens.scratch.gen_jax import generate as g
    return g(spec)


def report(spec: ModelSpec) -> dict[str, Any]:
    res: CheckResult
    res, _ = check(spec)
    code = None
    if res.ok:
        try:
            code = generate(spec)
        except ValueError as e:  # pragma: no cover - check() already validated the design
            res.ok, res.errors = False, [str(e)]
    return {
        "ok": res.ok, "errors": res.errors, "input": res.input_shape, "output": res.output,
        "total_params": res.total_params,
        "params_note": None if spec.framework == "pytorch" else "parameter counts follow PyTorch conventions; "
        "Keras/Flax recurrent layers use one bias vector instead of two",
        "layers": [r.__dict__ for r in res.layers], "code": code,
        "file": FRAMEWORKS[spec.framework]["file"],
    }


def _write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def save(spec: ModelSpec, folder: str, overwrite: bool = False) -> dict[str, Any]:
    res, _ = check(spec)
    if not res.ok:
        raise SaveError("fix the design first: " + "; ".join(res.errors))
    d = Path(folder).expanduser()
    if d.exists() and not d.is_dir():
        raise SaveError(f"{d} is a file, not a folder")
    d = d.resolve()
    targets = {FRAMEWORKS[spec.framework]["file"]: generate(spec), SPEC_FILE: json.dumps(
        spec.model_dump(mode="json"), indent=2) + "\n", "requirements.txt": REQUIREMENTS[spec.framework]}
    clash = [n for n in targets if (d / n).exists()]
    if clash and not overwrite:
        # re-saving the same design is fine; anything else needs an explicit overwrite
        same = (d / SPEC_FILE).is_file() and _is_spec(d / SPEC_FILE)
        if not same:
            raise SaveError(f"{d} already contains {', '.join(clash)}; choose another folder or allow overwriting")
    d.mkdir(parents=True, exist_ok=True)
    for name, text in targets.items():
        if name == "requirements.txt" and (d / name).exists():
            continue  # never clobber a project's own requirements
        _write(d / name, text)
    return {"folder": str(d), "files": sorted(targets), "entry": f"{FRAMEWORKS[spec.framework]['file']}:{spec.name}",
            "analyzable": FRAMEWORKS[spec.framework]["analyzable"]}


def _is_spec(path: Path) -> bool:
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("format") == "archlens-scratch"
    except (OSError, ValueError):
        return False


def load(path: str) -> ModelSpec:
    p = Path(path).expanduser()
    if p.is_dir():
        p = p / SPEC_FILE
    if not p.is_file():
        raise SaveError(f"no {SPEC_FILE} found at {path}")
    try:
        return ModelSpec.model_validate(json.loads(p.read_text(encoding="utf-8")))
    except ValueError as e:
        raise SaveError(f"{p} is not a valid ArchLens design: {str(e)[:300]}") from None

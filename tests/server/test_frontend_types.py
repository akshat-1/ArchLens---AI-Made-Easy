"""The committed frontend types must cover every field of the frozen Python contracts."""

import re
from pathlib import Path

import pytest
from pydantic import BaseModel

from archlens.ir import patch_schema, schema

pytestmark = pytest.mark.notorch
GENERATED = Path(__file__).resolve().parents[2] / "frontend" / "src" / "types" / "generated.ts"


def _models(mod):
    return [v for v in vars(mod).values() if isinstance(v, type) and issubclass(v, BaseModel) and v.__module__ == mod.__name__ and not v.__name__.startswith("_")]


def test_generated_types_are_in_sync():
    ts = GENERATED.read_text(encoding="utf-8")
    missing = []
    for mod in (schema, patch_schema):
        for model in _models(mod):
            block = re.search(rf"export interface {model.__name__} \{{(.*?)\n\}}", ts, re.S)
            if block is None:
                missing.append(model.__name__)
                continue
            for name, field in model.model_fields.items():
                if field.exclude:
                    continue
                if not re.search(rf"^\s+{re.escape(name)}\??:", block.group(1), re.M):
                    missing.append(f"{model.__name__}.{name}")
    assert not missing, f"run `cd frontend && npm run gen:types`; missing: {missing}"

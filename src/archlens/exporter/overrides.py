"""Non-destructive figure overrides persisted in `<repo>/.archlens.layout.json`."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

FILE_NAME = ".archlens.layout.json"


class LayoutOverrides(BaseModel):
    version: int = 1
    labels: dict[str, str] = Field(default_factory=dict)
    hidden: list[str] = Field(default_factory=list)
    settings: dict[str, Any] = Field(default_factory=dict)


def load_overrides(repo: Path) -> LayoutOverrides:
    p = Path(repo) / FILE_NAME
    if not p.is_file():
        return LayoutOverrides()
    try:
        return LayoutOverrides.model_validate_json(p.read_text(encoding="utf-8"))
    except Exception:
        return LayoutOverrides()


def save_overrides(repo: Path, ov: LayoutOverrides) -> Path:
    p = Path(repo) / FILE_NAME
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(ov.model_dump(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    return p

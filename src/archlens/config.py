"""Configuration hierarchy.

Precedence: CLI flags > repo-local ``.archlens.toml`` > global ``~/.config/archlens/config.toml``
(``$XDG_CONFIG_HOME`` respected). Writes go through ``tomlkit`` so user comments survive.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Literal

import tomlkit
from pydantic import BaseModel, ConfigDict, Field

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

REPO_CONFIG_NAME = ".archlens.toml"


class _Section(BaseModel):
    model_config = ConfigDict(extra="ignore")


class EnvironmentCfg(_Section):
    mode: Literal["static_only", "auto", "strict"] = "auto"
    python_path: str = ""
    python_path_tf: str = ""  # Tier 2 for TensorFlow / Keras models (else python_path, if it has keras)
    python_path_jax: str = ""  # Tier 2 for JAX / Flax models (else python_path, if it has flax)
    auto_detect_repo_venv: bool = True


class SecurityCfg(_Section):
    allow_unsafe_pickle: bool = False


class DefaultsCfg(_Section):
    device: Literal["auto", "cuda", "mps", "cpu", "rocm"] = "auto"
    paper_theme: Literal["neurips_pastel", "okabe_ito", "grayscale"] = "neurips_pastel"
    cache_dir: str = ".archlens/cache"
    hardware: str = "a100"  # roofline target (see archlens/data/hardware.toml)


class ModelCfg(_Section):
    """Repo-local hints for model discovery / Tier 2 instantiation."""

    entry: str | None = None  # "model.py:ClassName"
    init_kwargs: dict[str, Any] = Field(default_factory=dict)
    input_shapes: dict[str, list[int]] = Field(default_factory=dict)  # "x" or nested "batch.images"
    input_dtypes: dict[str, str] = Field(default_factory=dict)  # e.g. {"tokens": "int64"}
    sweep_sizes: list[int] | None = None  # extra spatial sizes for the Tier 2 alignment sweep
    default_dtype: str | None = None  # e.g. "bfloat16"; auto-detected from torch.set_default_dtype(...)
    tier2_timeout_s: float = 180.0


class Settings(_Section):
    environment: EnvironmentCfg = Field(default_factory=EnvironmentCfg)
    security: SecurityCfg = Field(default_factory=SecurityCfg)
    defaults: DefaultsCfg = Field(default_factory=DefaultsCfg)
    model: ModelCfg = Field(default_factory=ModelCfg)
    # Provenance of the merged settings (not serialized to TOML).
    sources: list[str] = Field(default_factory=list, exclude=True)


def config_home() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        return Path(xdg)
    if os.name == "nt":
        appdata = os.environ.get("APPDATA")
        if appdata:
            return Path(appdata)
    return Path.home() / ".config"


def data_home() -> Path:
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        return Path(xdg)
    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA")
        if local:
            return Path(local)
    return Path.home() / ".local" / "share"


def global_config_path() -> Path:
    return config_home() / "archlens" / "config.toml"


def default_venv_dir() -> Path:
    return data_home() / "archlens" / "venv"


def _read_toml(path: Path) -> dict[str, Any]:
    with open(path, "rb") as f:
        return tomllib.load(f)


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        elif v is not None:
            out[k] = v
    return out


def load_settings(
    repo: Path | None = None, cli_overrides: dict[str, Any] | None = None
) -> Settings:
    merged: dict[str, Any] = {}
    sources: list[str] = []
    gpath = global_config_path()
    if gpath.is_file():
        merged = _deep_merge(merged, _read_toml(gpath))
        sources.append(str(gpath))
    if repo is not None:
        rpath = Path(repo) / REPO_CONFIG_NAME
        if rpath.is_file():
            merged = _deep_merge(merged, _read_toml(rpath))
            sources.append(str(rpath))
    if cli_overrides:
        merged = _deep_merge(merged, cli_overrides)
        sources.append("cli")
    s = Settings.model_validate(merged)
    return s.model_copy(update={"sources": sources})


DEFAULT_GLOBAL_TEMPLATE = """\
# ArchLens global configuration.
# Precedence: CLI flags > repo-local .archlens.toml > this file.

[environment]
mode = "auto"                        # "static_only" | "auto" | "strict"
python_path = ""                     # interpreter used for Tier 2-4 workers
auto_detect_repo_venv = true         # Prefer target repo's own .venv if valid

[security]
allow_unsafe_pickle = false          # Enforce weights_only=True on .pt/.pth/.ckpt

[defaults]
device = "auto"                      # "auto" | "cuda" | "mps" | "cpu"
paper_theme = "neurips_pastel"       # "neurips_pastel" | "okabe_ito" | "grayscale"
cache_dir = ".archlens/cache"
"""


def write_config(path: Path, updates: dict[str, dict[str, Any]]) -> Path:
    """Create or update a TOML config, preserving existing comments and formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        doc = tomlkit.parse(path.read_text(encoding="utf-8"))
    else:
        doc = tomlkit.parse(DEFAULT_GLOBAL_TEMPLATE)
    for section, values in updates.items():
        if section not in doc:
            doc[section] = tomlkit.table()
        tbl = doc[section]
        for k, v in values.items():
            tbl[k] = v
    text = tomlkit.dumps(doc)
    # Validate before writing.
    Settings.model_validate(tomllib.loads(text))
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return path


def write_global_config(updates: dict[str, dict[str, Any]]) -> Path:
    return write_config(global_config_path(), updates)

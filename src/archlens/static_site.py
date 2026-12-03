"""Export report bundles as a static website (``archlens view report.archlens --static site/``).

The dashboard is copied as is; every request its read-only views make is answered now and saved under
``api/`` (the frontend's static mode reads those files instead of calling a server). The result can be
hosted anywhere that serves files, GitHub Pages included, at any sub-path.
"""

from __future__ import annotations

import inspect
import itertools
import json
import re
import shutil
from pathlib import Path
from typing import Any

from fastapi import Response
from fastapi.routing import APIRoute

from archlens.server import WEB_DIST, AppState, ExportRequest, _enclosing_span, create_app

LEVELS, THEMES, FONTS, DIRECTIONS = ("macro", "module", "op"), ("neurips_pastel", "okabe_ito", "grayscale"), \
    ("sans", "serif"), ("TB", "LR")


class StaticExportError(RuntimeError):
    pass


def _routes(state: AppState) -> dict[tuple[str, str], Any]:
    app = create_app(state)
    return {(m, r.path): r.endpoint for r in app.routes if isinstance(r, APIRoute) for m in r.methods}


def _plain(data: Any) -> Any:
    """An endpoint's return value as JSON-able data (endpoints may return a ready Response)."""
    if isinstance(data, Response):
        return json.loads(bytes(data.body))
    return data.model_dump(mode="json") if hasattr(data, "model_dump") else data


def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, Response):
        data = bytes(data.body)
    if isinstance(data, bytes | str):
        path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    else:
        path.write_text(json.dumps(data, default=str), encoding="utf-8")


def _locations(x: Any, out: set[tuple[str, int]]) -> None:
    if isinstance(x, dict):
        if isinstance(x.get("file"), str) and isinstance(x.get("line"), int) and x["line"] >= 1:
            out.add((x["file"], x["line"]))
        for v in x.values():
            _locations(v, out)
    elif isinstance(x, list):
        for v in x:
            _locations(v, out)


def safe_name(s: str) -> str:
    """File name for a source path / hardware key (mirrored in frontend/src/static.ts)."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", s)


def _call(fn: Any, **kw: Any) -> Any:
    accepted = inspect.signature(fn).parameters
    return fn(**{k: v for k, v in kw.items() if k in accepted})


def export_static(state: AppState, out: Path, figures: bool = True) -> list[str]:
    """Write the static site for every project in ``state`` (read-only bundles) to ``out``."""
    if not (WEB_DIST / "index.html").is_file():
        raise StaticExportError("the dashboard bundle (web_dist/) is missing: build the frontend first")
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        if not (out / "api" / "meta.json").is_file():
            raise StaticExportError(f"{out} is not empty and is not an earlier static export; refusing to overwrite")
        shutil.rmtree(out)
    shutil.copytree(WEB_DIST, out)
    index = (out / "index.html").read_text(encoding="utf-8")
    index = re.sub(r'(src|href)="/assets/', r'\1="./assets/', index)  # serve from any sub-path
    index = index.replace("<head>", "<head>\n    <script>window.__ARCHLENS_STATIC__ = true;</script>", 1)
    (out / "index.html").write_text(index, encoding="utf-8")

    r = _routes(state)
    api = out / "api"
    meta = _plain(r[("GET", "/api/meta")]())
    meta["static"] = True
    for p in meta["projects"]:
        p["root"] = None  # local paths stay local
    _write(api / "meta.json", meta)
    notes: list[str] = []
    for proj in state.projects.values():
        pid = proj.id
        d = api / "projects" / pid
        ir_json = _plain(r[("GET", "/api/projects/{pid}/ir")](pid=pid))
        _write(d / "ir.json", ir_json)
        _write(d / "layout-overrides.json", _call(r[("GET", "/api/projects/{pid}/layout-overrides")], pid=pid))
        _write(d / "git.json", {"is_repo": False})  # a report's sources are not a checkout
        for kind in ("weights", "profile"):
            _write(d / "results" / f"{kind}.json", _call(r[("GET", "/api/projects/{pid}/results/{kind}")],
                                                         pid=pid, kind=kind))
        _write(d / "edit" / "history.json", [])

        # click-to-source: every location the IR points at, with its enclosing function / class span
        locs: set[tuple[str, int]] = set()
        _locations(ir_json, locs)
        by_file: dict[str, set[int]] = {}
        for f, line in locs:
            by_file.setdefault(f, set()).add(line)
        for f, lines in sorted(by_file.items()):
            src = proj.root / f
            if not src.is_file() or proj.root.resolve() not in src.resolve().parents:
                continue
            text = src.read_text(encoding="utf-8-sig", errors="replace")
            n = len(text.splitlines())
            spans = {str(ln): [s, min(e, n)] for ln in sorted(lines) for s, e in [_enclosing_span(text, ln)]}
            _write(d / "files" / f"{safe_name(f)}.json", {"lines": text.splitlines(), "spans": spans})

        # roofline: every hardware preset at the traced batch size
        roof = r[("GET", "/api/projects/{pid}/roofline")]
        try:
            default = _plain(_call(roof, pid=pid, hardware=None, batch=None, precision="half"))
            _write(d / "roofline" / "default.json", default)
            for hw in default.get("hardware_options", {}):
                _write(d / "roofline" / f"{safe_name(hw)}.json",
                       _call(roof, pid=pid, hardware=hw, batch=None, precision="half"))
        except Exception as e:  # noqa: BLE001 - no Tier 2: the panel explains that itself
            notes.append(f"{pid}: no roofline ({e})")

        # Paper Studio previews
        if figures:
            exp = r[("POST", "/api/projects/{pid}/export")]
            for level, theme, font, direction, shapes in itertools.product(LEVELS, THEMES, FONTS, DIRECTIONS,
                                                                           (False, True)):
                req = ExportRequest(level=level, theme=theme, font=font, direction=direction, show_shapes=shapes)
                key = "-".join([level, theme, font, direction, "0", "1" if shapes else "0"])
                _write(d / "export" / f"{key}.svg", exp(pid=pid, req=req).body)
    return notes

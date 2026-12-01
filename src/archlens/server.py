"""FastAPI backend for the dashboard + static server for the bundled `web_dist/` frontend."""

from __future__ import annotations

import ast
import subprocess
import threading
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from archlens.analyzers.orchestrator import inspect_repo
from archlens.config import Settings, load_settings
from archlens.exporter.overrides import LayoutOverrides, load_overrides, save_overrides
from archlens.ir.schema import ArchIR
from archlens.version import __version__

WEB_DIST = Path(str(files("archlens"))) / "web_dist"
MAX_SOURCE_LINES = 120


@dataclass
class Project:
    id: str
    name: str
    root: Path
    tier: str = "auto"
    entry: str | None = None
    settings: Settings | None = None
    ir: ArchIR | None = None
    banners: list[str] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def analyze(self, force: bool = False) -> ArchIR:
        with self.lock:
            if self.ir is None or force:
                settings = self.settings or load_settings(self.root)
                res = inspect_repo(self.root, settings, self.tier, self.entry)
                self.ir, self.banners = res.ir, res.banners
            return self.ir


@dataclass
class AppState:
    projects: dict[str, Project]
    read_only: bool = False

    def get(self, pid: str) -> Project:
        p = self.projects.get(pid)
        if p is None:
            raise HTTPException(404, f"unknown project {pid!r}")
        return p


class ExportRequest(BaseModel):
    level: Literal["macro", "module", "op"] = "macro"
    theme: Literal["neurips_pastel", "okabe_ito", "grayscale"] = "neurips_pastel"
    font: Literal["sans", "serif"] = "sans"
    direction: Literal["TB", "LR"] = "TB"
    show_clutter: bool = False
    show_shapes: bool = False
    zoom: str | None = "auto"
    format: Literal["svg", "pdf", "png", "tex"] = "svg"
    dpi: int = Field(300, ge=72, le=1200)


def _safe_path(root: Path, rel: str) -> Path:
    p = (root / rel).resolve()
    try:
        p.relative_to(root.resolve())
    except ValueError:
        raise HTTPException(403, "path escapes the project root") from None
    if not p.is_file():
        raise HTTPException(404, f"no such file: {rel}")
    return p


def _enclosing_span(src: str, line: int) -> tuple[int, int]:
    """Innermost function/class around `line` (1-based, inclusive), capped in size."""
    best = (max(1, line - 8), line + 8)
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return best
    span = None
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            end = getattr(n, "end_lineno", n.lineno) or n.lineno
            start = min([d.lineno for d in n.decorator_list] + [n.lineno])
            if start <= line <= end and (span is None or end - start < span[1] - span[0]):
                span = (start, end)
    if span is None:
        return best
    if span[1] - span[0] + 1 > MAX_SOURCE_LINES:
        half = MAX_SOURCE_LINES // 2
        return max(span[0], line - half), min(span[1], line + half)
    return span


def _git(root: Path, *args: str) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def create_app(state: AppState) -> FastAPI:
    app = FastAPI(title="ArchLens", version=__version__, docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.state.archlens = state

    @app.get("/api/meta")
    def meta() -> dict[str, Any]:
        return {
            "version": __version__,
            "read_only": state.read_only,
            "projects": [{"id": p.id, "name": p.name} for p in state.projects.values()],
            "frontend_built": (WEB_DIST / "index.html").is_file(),
        }

    @app.get("/api/projects/{pid}/ir")
    def get_ir(pid: str) -> JSONResponse:
        p = state.get(pid)
        ir = p.analyze()
        return JSONResponse(ir.model_dump(mode="json"))

    @app.post("/api/projects/{pid}/reanalyze")
    def reanalyze(pid: str) -> JSONResponse:
        p = state.get(pid)
        return JSONResponse(p.analyze(force=True).model_dump(mode="json"))

    @app.get("/api/projects/{pid}/source")
    def source(pid: str, file: str = Query(...), line: int = Query(..., ge=1)) -> dict[str, Any]:
        p = state.get(pid)
        path = _safe_path(p.root, file)
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        lines = text.splitlines()
        start, end = _enclosing_span(text, line)
        end = min(end, len(lines))
        return {"file": file, "start": start, "end": end, "line": line, "lines": lines[start - 1:end]}

    @app.get("/api/projects/{pid}/git")
    def git(pid: str) -> dict[str, Any]:
        p = state.get(pid)
        if _git(p.root, "rev-parse", "--is-inside-work-tree") is None:
            return {"is_repo": False}
        log = _git(p.root, "log", "-n", "20", "--pretty=format:%h%x09%ad%x09%s", "--date=short", "--", ".") or ""
        diff = _git(p.root, "diff", "HEAD", "--", ".") or ""
        return {
            "is_repo": True,
            "branch": (_git(p.root, "rev-parse", "--abbrev-ref", "HEAD") or "").strip(),
            "status": [ln for ln in (_git(p.root, "status", "--porcelain", "--", ".") or "").splitlines() if ln],
            "log": [dict(zip(("hash", "date", "subject"), ln.split("\t", 2), strict=False)) for ln in log.splitlines()],
            "diff": diff[:200_000],
            "diff_truncated": len(diff) > 200_000,
        }

    @app.post("/api/projects/{pid}/export")
    def do_export(pid: str, req: ExportRequest) -> Response:
        from archlens.exporter.api import export
        from archlens.exporter.paper_png import PngUnavailable
        from archlens.exporter.scene import ExportSettings

        p = state.get(pid)
        ir = p.analyze()
        ov = load_overrides(p.root)
        st = ExportSettings(
            level=req.level, theme=req.theme, font=req.font, direction=req.direction,
            show_clutter=req.show_clutter, show_shapes=req.show_shapes, zoom=req.zoom,
        )
        try:
            res = export(ir, st, req.format, ov.labels, ov.hidden, req.dpi)
        except PngUnavailable as e:
            raise HTTPException(501, str(e)) from e
        name = (ir.model_meta.class_name if ir.model_meta else "architecture").lower()
        return Response(
            res.data, media_type=res.media_type,
            headers={"Content-Disposition": f'inline; filename="{name}.{res.ext}"'},
        )

    @app.get("/api/projects/{pid}/layout-overrides")
    def get_overrides(pid: str) -> dict[str, Any]:
        return load_overrides(state.get(pid).root).model_dump()

    @app.put("/api/projects/{pid}/layout-overrides")
    def put_overrides(pid: str, ov: LayoutOverrides) -> dict[str, Any]:
        if state.read_only:
            raise HTTPException(403, "read-only session")
        save_overrides(state.get(pid).root, ov)
        return ov.model_dump()

    # ------------------------------------------------------------ frontend
    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            raise HTTPException(404)
        index = WEB_DIST / "index.html"
        if not index.is_file():
            return HTMLResponse(_NO_FRONTEND, status_code=200)
        target = (WEB_DIST / path).resolve()
        if path and target.is_file() and WEB_DIST.resolve() in target.parents:
            return FileResponse(target)
        return FileResponse(index)

    return app


_NO_FRONTEND = """<!doctype html><html><head><meta charset="utf-8"><title>ArchLens</title></head>
<body style="font-family:system-ui;max-width:40rem;margin:4rem auto;line-height:1.5">
<h1>ArchLens API is running</h1>
<p>The dashboard bundle (<code>web_dist/</code>) was not found. Build it with
<code>cd frontend &amp;&amp; npm ci &amp;&amp; npm run build</code>, or install a released wheel.</p>
<p>API docs: <a href="/api/docs">/api/docs</a></p></body></html>"""


def project_id(name: str, taken: set[str]) -> str:
    import re

    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "project"
    pid, k = base, 2
    while pid in taken:
        pid, k = f"{base}-{k}", k + 1
    return pid


def make_state(roots: list[Path], tier: str = "auto", entry: str | None = None, read_only: bool = False) -> AppState:
    projects: dict[str, Project] = {}
    for r in roots:
        r = Path(r).resolve()
        pid = project_id(r.name, set(projects))
        projects[pid] = Project(pid, r.name, r, tier, entry)
    return AppState(projects, read_only)


def serve(state: AppState, host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    import webbrowser

    import uvicorn

    app = create_app(state)
    url = f"http://{host}:{port}/"
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    print(f"ArchLens dashboard: {url}  (Ctrl+C to stop)")
    uvicorn.run(app, host=host, port=port, log_level="warning")

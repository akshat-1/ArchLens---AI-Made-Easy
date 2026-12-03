"""FastAPI backend for the dashboard + static server for the bundled `web_dist/` frontend."""

from __future__ import annotations

import ast
import hashlib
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
from archlens.ir.patch_schema import EditPatch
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
    effective_tier: int = 1
    worker_python: str | None = None
    read_only: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)
    verified: dict[str, Any] = field(default_factory=dict)  # patch digest -> VerifyResult (full runs)
    tier1: Any = None
    tier2: Any = None
    base_ir: ArchIR | None = None  # Tier 1 (+2) before job overlays
    overlays: dict[str, Any] = field(default_factory=dict)  # "weights" / "profile" -> latest job result
    bundle: dict[str, Any] | None = None  # manifest when the project is a frozen .archlens report

    def cfg(self) -> Settings:
        return self.settings or load_settings(self.root)

    def adopt(self, res: Any) -> None:
        """Take over an analysis done elsewhere (e.g. by the CLI before serving)."""
        self.base_ir, self.banners = res.ir, res.banners
        self.effective_tier, self.worker_python = res.effective_tier, res.worker_python
        self.tier1, self.tier2 = getattr(res, "tier1", None), getattr(res, "tier2", None)
        self._rebuild()

    def analyze(self, force: bool = False) -> ArchIR:
        with self.lock:
            if self.bundle is not None and self.ir is not None:
                return self.ir  # a report bundle is a frozen snapshot: never re-analyzed
            if self.ir is None or force:
                res = inspect_repo(self.root, self.cfg(), self.tier, self.entry, cache=not self.read_only)
                old_hash = self.base_ir.repo_hash if self.base_ir is not None else None
                self.base_ir, self.banners = res.ir, res.banners
                self.effective_tier, self.worker_python = res.effective_tier, res.worker_python
                self.tier1, self.tier2 = res.tier1, res.tier2
                if old_hash is not None and old_hash != res.ir.repo_hash:
                    self.overlays.pop("profile", None)  # measurements describe the old code
                self._rebuild()
            return self.ir  # type: ignore[return-value]

    def job_ctx(self) -> Any:
        from archlens.jobs.tasks import JobContext

        return JobContext(self.root, self.cfg(), self.worker_python, self.tier1, self.base_ir or self.analyze(),
                          self.tier2, cache=not self.read_only)

    def _rebuild(self) -> None:
        if self.base_ir is None or self.bundle is not None:
            return
        if not self.overlays:
            self.ir = self.base_ir
            return
        from archlens.jobs.tasks import apply_overlays

        try:
            self.ir = apply_overlays(self.base_ir, self.job_ctx(), self.overlays)
        except Exception:  # noqa: BLE001 - a stale overlay must never break the dashboard
            self.overlays.clear()
            self.ir = self.base_ir

    def take_result(self, result: dict[str, Any]) -> None:
        from archlens.jobs.tasks import combine_profile

        with self.lock:
            if result["kind"] == "weights":
                self.overlays["weights"] = result
            elif result["kind"] == "profile":
                self.overlays["profile"] = combine_profile(self.overlays.get("profile"), result)
            self._rebuild()


def _digest(patch: EditPatch) -> str:
    return hashlib.sha256(patch.model_dump_json().encode()).hexdigest()


def _verify_payload(res: Any) -> dict[str, Any]:
    return {
        "report": res.report.model_dump(mode="json"),
        "ir": res.ir.model_dump(mode="json") if res.ir is not None else None,
        "shape_issues": [{"edge_id": i.edge_id, "node_id": i.node_id, "message": i.message, "param": i.param,
                          "expected": i.expected, "received": i.received} for i in res.shape_issues],
        "notes": res.notes,
        "shape_tier": res.shape_tier,
        "timings_ms": res.timings_ms,
    }


@dataclass
class AppState:
    projects: dict[str, Project]
    read_only: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)
    jobs: Any = None  # JobManager (created lazily)

    def job_manager(self) -> Any:
        from archlens.jobs.runner import JobManager

        with self.lock:
            if self.jobs is None:
                self.jobs = JobManager(concurrency=1)
            return self.jobs

    def get(self, pid: str) -> Project:
        p = self.projects.get(pid)
        if p is None:
            raise HTTPException(404, f"unknown project {pid!r}")
        return p


class StarterRequest(BaseModel):
    starter: str = "blank"
    name: str = "MyModel"
    framework: Literal["pytorch", "tensorflow", "jax"] = "pytorch"


class SaveRequest(BaseModel):
    spec: dict[str, Any]
    folder: str = Field(..., min_length=1)
    overwrite: bool = False
    open: bool = True


class LoadRequest(BaseModel):
    path: str = Field(..., min_length=1)


class JobRequest(BaseModel):
    kind: Literal["weights", "profile"]
    params: dict[str, Any] = Field(default_factory=dict)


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


class OpenRequest(BaseModel):
    path: str = Field(..., min_length=1, description="a .py model file or a repo directory")
    root: str | None = Field(None, description="repo root (defaults to a guess from the package layout)")
    class_name: str | None = None
    tier: Literal["auto", "1", "2", "3", "4"] = "auto"


def _default_browse_dir(state: AppState) -> Path:
    first = next(iter(state.projects.values()), None)
    return first.root.parent if first is not None else Path.home()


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
            "projects": [{"id": p.id, "name": p.name, "tier": p.effective_tier if p.ir is not None else None,
                          "root": str(p.root) if p.bundle is None else None, "entry": p.entry,
                          "bundle": p.bundle} for p in state.projects.values()],
            "frontend_built": (WEB_DIST / "index.html").is_file(),
        }

    # ------------------------------------------------------------ open model
    def _writable() -> None:
        if state.read_only:
            raise HTTPException(403, "read-only session: opening other folders is disabled")

    @app.get("/api/fs/browse")
    def fs_browse(path: str | None = None, kind: Literal["py", "weights"] = "py") -> dict[str, Any]:
        from archlens.jobs.tasks import WEIGHT_EXTS
        from archlens.open_model import OpenModelError, browse

        _writable()
        try:
            return browse(path or str(_default_browse_dir(state)), WEIGHT_EXTS if kind == "weights" else (".py",))
        except OpenModelError as e:
            raise HTTPException(400, str(e)) from None

    @app.get("/api/fs/model-file")
    def fs_model_file(path: str, root: str | None = None) -> dict[str, Any]:
        from archlens.open_model import OpenModelError, inspect_file

        _writable()
        try:
            return inspect_file(path, root or None)
        except OpenModelError as e:
            raise HTTPException(400, str(e)) from None

    # ------------------------------------------------------------ start from scratch (builder)
    @app.get("/api/scratch/catalog")
    def scratch_catalog(framework: Literal["pytorch", "tensorflow", "jax"] = "pytorch") -> dict[str, Any]:
        from archlens.scratch.model import catalog

        return catalog(framework)

    @app.post("/api/scratch/starter")
    def scratch_starter(req: StarterRequest) -> dict[str, Any]:
        from archlens.scratch.model import starter

        return starter(req.starter, req.name, req.framework).model_dump(mode="json")

    @app.post("/api/scratch/check")
    def scratch_check(spec: dict[str, Any]) -> dict[str, Any]:
        from pydantic import ValidationError

        from archlens.scratch.model import ModelSpec
        from archlens.scratch.service import report

        try:
            return report(ModelSpec.model_validate(spec))
        except ValidationError as e:
            raise HTTPException(422, "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()[:5])) from None

    @app.get("/api/scratch/default-folder")
    def scratch_default_folder(name: str = "MyModel") -> dict[str, str]:
        import re as _re

        slug = _re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_") or "model"
        return {"folder": str(Path.home() / "archlens-models" / slug)}

    @app.post("/api/scratch/save")
    def scratch_save(req: SaveRequest) -> dict[str, Any]:
        from pydantic import ValidationError

        from archlens.scratch.model import ModelSpec
        from archlens.scratch.service import SaveError, save

        _writable()
        try:
            spec = ModelSpec.model_validate(req.spec)
            out = save(spec, req.folder, req.overwrite)
        except (SaveError, ValidationError) as e:
            raise HTTPException(400, str(e)) from None
        except OSError as e:
            raise HTTPException(400, f"could not write to {req.folder}: {e.strerror or e}") from None
        if req.open and out["analyzable"]:
            root = Path(out["folder"])
            with state.lock:
                existing = next((p for p in state.projects.values() if p.root == root), None)
                if existing is not None:
                    existing.entry, existing.ir = out["entry"], None  # re-analyze the new code
                    out["project"] = existing.id
                else:
                    pid = project_id(f"{spec.name} · {root.name}", set(state.projects))
                    state.projects[pid] = Project(pid, f"{spec.name} · {root.name}", root, "auto", out["entry"])
                    out["project"] = pid
        return out

    @app.post("/api/scratch/load")
    def scratch_load(req: LoadRequest) -> dict[str, Any]:
        from archlens.scratch.service import SaveError, load

        _writable()
        try:
            return load(req.path).model_dump(mode="json")
        except SaveError as e:
            raise HTTPException(400, str(e)) from None

    @app.post("/api/projects")
    def open_project(req: OpenRequest) -> dict[str, Any]:
        from archlens.open_model import OpenModelError, resolve_open

        _writable()
        try:
            root, entry = resolve_open(req.path, req.root or None, req.class_name or None)
        except OpenModelError as e:
            raise HTTPException(400, str(e)) from None
        with state.lock:
            for p in state.projects.values():
                if p.root == root and p.entry == entry:
                    return {"id": p.id, "name": p.name, "existing": True}
            name = f"{entry.rpartition(':')[2]} · {root.name}" if entry else root.name
            pid = project_id(name, set(state.projects))
            state.projects[pid] = Project(pid, name, root, req.tier, entry)
        return {"id": pid, "name": name, "existing": False}

    def _analyzed(p: Project, force: bool = False) -> JSONResponse:
        from archlens.analyzers.tier1_ast.analyze import EntryNotFound

        try:
            return JSONResponse(p.analyze(force).model_dump(mode="json"))
        except EntryNotFound as e:
            raise HTTPException(400, str(e)) from None

    # ------------------------------------------------------------ jobs (Tier 3 / Tier 4)
    def _job_titles(req: JobRequest) -> str:
        from archlens.analyzers.tier4_host import TASK_TITLES

        if req.kind == "weights":
            name = Path(str(req.params.get("weights") or "?")).name
            return f"Weights check: {name}" + (" vs earlier checkpoint" if req.params.get("weights_before") else "")
        tasks = req.params.get("tasks") or ["profile"]
        if len(tasks) == 1:
            return TASK_TITLES.get(tasks[0], tasks[0])
        return f"Profile: {len(tasks)} tasks ({', '.join(tasks)})"

    def _require_pytorch(p: Project, what: str) -> None:
        ir = p.analyze()
        fw = ir.model_meta.framework if ir.model_meta is not None else "pytorch"
        if fw != "pytorch":
            label = {"tensorflow": "TensorFlow / Keras", "jax": "JAX / Flax"}.get(fw, fw)
            raise HTTPException(400, f"{what} is PyTorch-only for now; this is a {label} model "
                                     "(its graph, lints and Tier 2 shapes are available).")

    @app.post("/api/projects/{pid}/jobs")
    def submit_job(pid: str, req: JobRequest) -> dict[str, Any]:
        from archlens.jobs import tasks as T

        p = state.get(pid)
        if p.read_only:
            raise HTTPException(403, "read-only session: jobs are disabled")
        _require_pytorch(p, "Weight checks and profiling")
        p.analyze()
        ctx = p.job_ctx()
        run, quick = (T.weights_run, T.weights_quick) if req.kind == "weights" else (T.profile_run, T.profile_quick)
        try:  # validate up front (bad path, unknown inputs) so the user gets a 400, not a failed job
            if req.kind == "weights":
                T._weights_request(ctx, req.params)
            else:
                T._profile_request(ctx, req.params)
        except T.JobError as e:
            raise HTTPException(400, str(e)) from None
        mgr = state.job_manager()
        job = mgr.submit(pid, req.kind, _job_titles(req), req.params,
                         lambda job: run(ctx, req.params, job), quick=lambda job: quick(ctx, req.params))
        return job.public()

    def _on_done(job: Any) -> None:
        if job.status == "done" and job.result:
            proj = state.projects.get(job.project)
            if proj is not None:
                proj.take_result(job.result)

    _on_done.archlens_hook = True  # type: ignore[attr-defined]
    mgr0 = state.job_manager()
    mgr0.on_done[:] = [cb for cb in mgr0.on_done if not getattr(cb, "archlens_hook", False)] + [_on_done]

    @app.get("/api/jobs")
    def list_jobs(project: str | None = None) -> list[dict[str, Any]]:
        return [j.public() for j in state.job_manager().list(project)]

    @app.get("/api/jobs/{jid}")
    def get_job(jid: str) -> dict[str, Any]:
        job = state.job_manager().jobs.get(jid)
        if job is None:
            raise HTTPException(404, f"unknown job {jid!r}")
        return job.public()

    @app.post("/api/jobs/{jid}/cancel")
    def cancel_job(jid: str) -> dict[str, Any]:
        mgr = state.job_manager()
        if jid not in mgr.jobs:
            raise HTTPException(404, f"unknown job {jid!r}")
        return {"cancelled": mgr.cancel(jid), "job": mgr.jobs[jid].public()}

    @app.get("/api/jobs/{jid}/events")
    def job_events(jid: str, after: int = -1):
        from fastapi.responses import StreamingResponse

        job = state.job_manager().jobs.get(jid)
        if job is None:
            raise HTTPException(404, f"unknown job {jid!r}")

        def gen():
            import json as _json

            for ev in job.stream(after):
                if ev is None:
                    yield ": keep-alive\n\n"
                else:
                    yield f"id: {ev['seq']}\ndata: {_json.dumps(ev)}\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/api/projects/{pid}/results/{kind}")
    def job_result(pid: str, kind: Literal["weights", "profile"]) -> dict[str, Any] | None:
        p = state.get(pid)
        res = p.overlays.get(kind)
        if res is None:
            return None  # type: ignore[return-value]  # no results yet (not an error)
        if kind == "weights":
            return {"summary": res["summary"], "remap": res["remap"], "path": res["path"],
                    "tensors": res["payload"].get("tensors", {}), "format": res["payload"].get("format"),
                    "device": res["payload"].get("device"), "before": res["payload"].get("before"),
                    "lite": bool(res["payload"].get("lite"))}
        return {"summary": res["summary"], "payload": res["payload"]}

    @app.get("/api/projects/{pid}/quant-keep-list")
    def quant_keep_list(pid: str, fmt: Literal["json", "yaml"] = "json") -> Response:
        res = state.get(pid).overlays.get("profile")
        q = ((res or {}).get("payload", {}).get("tasks") or {}).get("quant")
        if not q or "keep_list" not in q:
            raise HTTPException(404, "run the quantization sensitivity job first")
        doc = {"threshold_rel_mse": q["threshold"], **q["keep_list"]}
        if fmt == "yaml":
            lines = [f"threshold_rel_mse: {q['threshold']}"]
            for k, v in q["keep_list"].items():
                lines.append(f"{k}:" + ("" if v else " []"))
                lines += [f"  - {x}" for x in v]
            return Response("\n".join(lines) + "\n", media_type="application/x-yaml",
                            headers={"Content-Disposition": "attachment; filename=quant_keep_list.yaml"})
        import json as _json

        return Response(_json.dumps(doc, indent=2), media_type="application/json",
                        headers={"Content-Disposition": "attachment; filename=quant_keep_list.json"})

    @app.get("/api/projects/{pid}/ir")
    def get_ir(pid: str) -> JSONResponse:
        return _analyzed(state.get(pid))

    @app.post("/api/projects/{pid}/reanalyze")
    def reanalyze(pid: str) -> JSONResponse:
        return _analyzed(state.get(pid), force=True)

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
        if state.read_only or state.get(pid).read_only:
            raise HTTPException(403, "read-only session")
        save_overrides(state.get(pid).root, ov)
        return ov.model_dump()

    # ------------------------------------------------------------ Tier 2 extras
    @app.get("/api/projects/{pid}/roofline")
    def get_roofline(pid: str, hardware: str | None = None, batch: int | None = Query(None, ge=1, le=65536),
                     precision: Literal["half", "fp32"] = "half") -> dict[str, Any]:
        from archlens.analyzers.roofline import roofline

        p = state.get(pid)
        ir = p.analyze()
        if 2 not in ir.active_tiers:
            raise HTTPException(409, "the roofline needs Tier 2 shapes and FLOPs (configure a torch environment)")
        return roofline(ir, hardware or p.cfg().defaults.hardware, batch, precision)

    # ------------------------------------------------------------ edit page
    @app.get("/api/projects/{pid}/edit/palette")
    def get_palette(pid: str) -> dict[str, Any]:
        from archlens.editor.palette import palette

        _require_pytorch(state.get(pid), "The Edit page")
        return palette(state.get(pid).analyze())

    def _verify(p: Project, patch: EditPatch, quick: bool):
        from archlens.editor.verifier import verify

        base = p.analyze()
        shadow_parent = None if p.read_only else p.root / ".archlens" / "shadow"
        if shadow_parent is not None:
            from archlens.jobs.cache import ensure_state_dir

            ensure_state_dir(p.root)
        return verify(p.root, patch, p.cfg(), base_ir=p.base_ir or base, python=p.worker_python,
                      run_tier2=not quick, shadow_parent=shadow_parent, entry=p.entry,
                      base_tier1=p.tier1, base_tier2=p.tier2)

    @app.post("/api/projects/{pid}/edit/verify")
    def edit_verify(pid: str, patch: EditPatch, quick: bool = False) -> dict[str, Any]:
        p = state.get(pid)
        _require_pytorch(p, "The Edit page")
        res = _verify(p, patch, quick)
        if not quick and res.report.ok:
            p.verified = {_digest(patch): res}  # keep only the latest full verification
        return _verify_payload(res)

    @app.post("/api/projects/{pid}/edit/apply")
    def edit_apply(pid: str, patch: EditPatch) -> JSONResponse:
        from archlens.editor import EditError
        from archlens.editor.verifier import StaleBaseError, apply_patch

        if state.read_only:
            raise HTTPException(403, "read-only session")
        p = state.get(pid)
        _require_pytorch(p, "The Edit page")
        res = p.verified.pop(_digest(patch), None) or _verify(p, patch, quick=False)
        if not res.report.ok:
            return JSONResponse({"applied": False, **_verify_payload(res)}, status_code=422)
        try:
            entry = apply_patch(p.root, res, patch)
        except StaleBaseError as e:
            raise HTTPException(409, str(e)) from e
        except EditError as e:
            raise HTTPException(422, str(e)) from e
        ir = p.analyze(force=True)
        return JSONResponse({"applied": True, "history_id": entry.id, "report": res.report.model_dump(mode="json"),
                             "ir": ir.model_dump(mode="json")})

    @app.post("/api/projects/{pid}/edit/revert")
    def edit_revert(pid: str, force: bool = False) -> dict[str, Any]:
        from archlens.editor import EditError
        from archlens.editor.history import StaleFileError, revert_last

        if state.read_only:
            raise HTTPException(403, "read-only session")
        p = state.get(pid)
        try:
            e = revert_last(p.root, force=force)
        except StaleFileError as err:
            raise HTTPException(409, str(err)) from err
        except EditError as err:
            raise HTTPException(404, str(err)) from err
        ir = p.analyze(force=True)
        return {"reverted": e.id, "files": [f["file"] for f in e.manifest["files"]], "ir": ir.model_dump(mode="json")}

    @app.get("/api/projects/{pid}/edit/history")
    def edit_history(pid: str) -> list[dict[str, Any]]:
        from archlens.editor.history import entries

        return [{**e.manifest, "files": [f["file"] for f in e.manifest["files"]]} for e in entries(state.get(pid).root)][:50]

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
        projects[pid] = Project(pid, r.name, r, tier, entry, read_only=read_only)
    return AppState(projects, read_only)


def add_bundle(state: AppState, path: Path, extract_to: Path) -> Project:
    """Add a frozen, read-only project from an ``.archlens`` bundle (no repo, no torch needed)."""
    from archlens.bundle import extract_sources, read_bundle

    b = read_bundle(path)
    root = extract_sources(b, extract_to)
    man = dict(b.manifest)
    man.pop("entries", None)
    man["file"] = Path(path).name
    name = f"{(man.get('model') or {}).get('class') or man.get('repo') or 'report'} · {Path(path).name}"
    with state.lock:
        pid = project_id(name, set(state.projects))
        p = Project(pid, name, root, read_only=True)
        p.ir = p.base_ir = b.ir
        p.bundle = man
        p.effective_tier = max(b.ir.active_tiers or [1])
        p.overlays = {k: v for k, v in b.results.items() if k in ("weights", "profile")}
        state.projects[pid] = p
    return p


def serve(state: AppState, host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    import webbrowser

    import uvicorn

    app = create_app(state)
    url = f"http://{host}:{port}/"
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    print(f"ArchLens dashboard: {url}  (Ctrl+C to stop)")
    uvicorn.run(app, host=host, port=port, log_level="warning")

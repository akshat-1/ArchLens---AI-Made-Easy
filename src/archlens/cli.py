"""ArchLens command-line interface."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

import typer

from archlens.version import __version__

app = typer.Typer(
    name="archlens",
    help="Local-first visual analyzer, profiler and editor for PyTorch architectures.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
schema_app = typer.Typer(help="Data-contract utilities.", no_args_is_help=True)
app.add_typer(schema_app, name="schema")

TIER_CHOICES = ("auto", "1", "2", "3", "4")


def _version_cb(value: bool) -> None:
    if value:
        typer.echo(f"archlens {__version__}")
        raise typer.Exit()


@app.callback()
def _root(
    version: Annotated[
        bool, typer.Option("--version", callback=_version_cb, is_eager=True, help="Show version.")
    ] = False,
) -> None:
    pass


# ----------------------------------------------------------------------- init
@app.command()
def init(
    non_interactive: Annotated[bool, typer.Option("--non-interactive", help="Never prompt.")] = False,
    tier: Annotated[str | None, typer.Option("--tier", help="'1' = static-only (no torch).")] = None,
    venv: Annotated[str | None, typer.Option("--venv", help="Link this Python interpreter.")] = None,
) -> None:
    """Interactive environment onboarding wizard."""
    from archlens.init_wizard import configure_link, configure_static_only, run_wizard

    if venv:
        path, probe = configure_link(venv)
        typer.echo(f"Linked {probe.python} (torch {probe.torch}, device {probe.best_device}) -> {path}")
        return
    if tier == "1" or non_interactive:
        if non_interactive and tier not in (None, "1"):
            raise typer.BadParameter("--non-interactive supports --tier 1 or --venv PATH")
        path = configure_static_only()
        typer.echo(f"Static-only (Tier 1) configuration written to {path}")
        return
    run_wizard(Path.cwd())


@app.command()
def config(
    venv: Annotated[str | None, typer.Option("--venv", help="Set the worker interpreter.")] = None,
    static_only: Annotated[bool, typer.Option("--static-only", help="Disable Tiers 2-4.")] = False,
    show: Annotated[bool, typer.Option("--show", help="Print the merged configuration.")] = False,
    repo: Annotated[Path | None, typer.Option("--repo", help="Repo for .archlens.toml merge.")] = None,
) -> None:
    """View or update the global configuration."""
    from archlens.config import global_config_path, load_settings
    from archlens.init_wizard import configure_link, configure_static_only

    if venv:
        path, probe = configure_link(venv)
        typer.echo(f"Worker interpreter set: {probe.python} (torch {probe.torch}, {probe.best_device}) -> {path}")
    elif static_only:
        typer.echo(f"Static-only mode -> {configure_static_only()}")
    if show or not (venv or static_only):
        s = load_settings(repo)
        typer.echo(f"# global config: {global_config_path()}")
        typer.echo(f"# sources: {', '.join(s.sources) or '(defaults)'}")
        typer.echo(json.dumps(s.model_dump(), indent=2))


# -------------------------------------------------------------------- inspect
def _maybe_onboard(tier: str, interactive: bool) -> None:
    from archlens.init_wizard import needs_onboarding, run_wizard

    if tier == "1" or not interactive or not needs_onboarding():
        return
    if sys.stdin.isatty() and sys.stdout.isatty():
        typer.echo("No ArchLens configuration found; starting first-run setup.\n")
        run_wizard(Path.cwd())


def _print_summary(result) -> None:
    ir = result.ir
    meta = ir.model_meta
    if meta:
        params = f"{meta.total_params:,}" if meta.total_params is not None else "unknown"
        typer.echo(f"Model: {meta.class_name} ({meta.file_path}:{meta.line_span[0]})  params≈{params}")
    tiers = "+".join(str(t) for t in (ir.active_tiers or [result.effective_tier]))
    typer.echo(f"Graph: {len(ir.nodes)} nodes, {len(ir.edges)} edges   tier {tiers}")
    rec = ir.training_recipe
    for o in rec.optimizers:
        lr = o.args.get("lr")
        typer.echo(f"Optimizer: {o.name} lr={lr.value if lr else '?'} ({o.file}:{o.line})")
    for s in rec.schedulers:
        typer.echo(f"Scheduler: {s.name} ({s.file}:{s.line})")
    if ir.diagnostics:
        typer.echo(f"\nDiagnostics ({len(ir.diagnostics)}):")
        for d in ir.diagnostics:
            loc = f"{d.file}:{d.line}" if d.file else "-"
            typer.echo(f"  {d.severity.upper():7s} {d.code:26s} {loc:22s} {d.message}")


@app.command()
def inspect(
    repo_path: Annotated[Path, typer.Argument(exists=True, help="Repo folder, or a model .py file to analyze.")],
    entry: Annotated[str | None, typer.Option("--entry", help="model.py:ClassName")] = None,
    weights: Annotated[Path | None, typer.Option("--weights")] = None,
    weights_before: Annotated[Path | None, typer.Option("--weights-before")] = None,
    tier: Annotated[str, typer.Option("--tier", help="auto|1|2|3|4")] = "auto",
    port: Annotated[int, typer.Option("--port")] = 8765,
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    json_out: Annotated[str | None, typer.Option("--json", help="Write IR JSON to PATH ('-' = stdout) and exit.")] = None,
    no_browser: Annotated[bool, typer.Option("--no-browser", help="Do not open a browser tab.")] = False,
    no_serve: Annotated[bool, typer.Option("--no-serve", help="Print the summary only.")] = False,
    non_interactive: Annotated[bool, typer.Option("--non-interactive")] = False,
    allow_unsafe_pickle: Annotated[bool, typer.Option(
        "--allow-unsafe-pickle", help="Load .pt checkpoints that contain arbitrary pickled objects (runs code!)."
    )] = False,
    profile_tasks: Annotated[str, typer.Option(
        "--profile", help="Tier 4 tasks: profile,batch,stress,quant,compile,erf (or 'all')."
    )] = "profile,batch,stress",
) -> None:
    """Analyze a repo and open the local dashboard (use --json for headless output)."""
    from archlens.analyzers.orchestrator import inspect_repo
    from archlens.analyzers.tier1_ast.analyze import EntryNotFound
    from archlens.config import load_settings

    if tier not in TIER_CHOICES:
        raise typer.BadParameter(f"--tier must be one of {', '.join(TIER_CHOICES)}")
    _maybe_onboard(tier, not non_interactive and json_out != "-")
    if repo_path.is_file():
        from archlens.open_model import OpenModelError, resolve_open

        cls = entry.rpartition(":")[2] if entry else None
        try:
            repo_path, entry = resolve_open(str(repo_path), None, cls)
        except OpenModelError as e:
            typer.echo(f"error: {e}", err=True)
            raise typer.Exit(2) from e
        typer.echo(f"Repo root: {repo_path}   entry: {entry}", err=json_out == "-")
    settings = load_settings(repo_path)
    try:
        result = inspect_repo(repo_path, settings, tier, entry)
    except EntryNotFound as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(2) from e
    result = _run_jobs(result, repo_path, settings, tier, weights, weights_before, allow_unsafe_pickle, profile_tasks)
    payload = result.ir.model_dump_json(indent=2)
    if json_out == "-":
        sys.stdout.write(payload + "\n")
        return
    if json_out:
        Path(json_out).write_text(payload, encoding="utf-8")
        typer.echo(f"Wrote {json_out}")
    _print_summary(result)
    if json_out or no_serve:
        return
    from archlens.server import make_state, serve

    state = make_state([repo_path], tier, entry)
    proj = next(iter(state.projects.values()))
    proj.settings = settings
    proj.adopt(result)
    for kind, res in getattr(result, "job_results", {}).items():
        proj.overlays[kind] = res
    proj._rebuild()
    serve(state, host, port, open_browser=not no_browser)


def _run_jobs(result, repo_path: Path, settings, tier: str, weights: Path | None, weights_before: Path | None,
              allow_unsafe: bool, profile_tasks: str):
    """Tier 3 (--weights) and Tier 4 (--tier 4) run synchronously in headless mode."""
    from archlens.analyzers.orchestrator import _with_banners
    from archlens.jobs.tasks import JobContext, JobError, apply_overlays, profile_run, weights_run

    weights = weights.expanduser().resolve() if weights else None  # CLI paths are relative to the cwd
    weights_before = weights_before.expanduser().resolve() if weights_before else None
    want3 = weights is not None
    want4 = tier == "4"
    result.job_results = {}
    if not (want3 or want4):
        return result
    ctx = JobContext(repo_path.resolve(), settings, result.worker_python, result.tier1, result.ir, result.tier2)
    banners: list[tuple[str, str, str]] = []
    if tier == "3" and not want3:
        banners.append(("TIER_UNAVAILABLE", "info", "Tier 3 checks weights: pass --weights path/to/checkpoint."))
    if want3:
        params = {"weights": str(weights), "weights_before": str(weights_before) if weights_before else None,
                  "allow_unsafe_pickle": allow_unsafe}
        typer.echo(f"Tier 3: checking {weights.name}…", err=True)
        try:
            result.job_results["weights"] = weights_run(ctx, params)
        except JobError as e:
            banners.append(("TIER3_UNAVAILABLE", "warning", f"Tier 3 failed: {e}"))
    if want4:
        tasks = list(("profile", "batch", "stress", "quant", "compile", "erf")) if profile_tasks == "all" else \
            [t.strip() for t in profile_tasks.split(",") if t.strip()]
        typer.echo(f"Tier 4: running {', '.join(tasks)}…", err=True)
        p4 = {"tasks": tasks}
        if want3 and "weights" in result.job_results:
            p4.update(weights=str(weights), weights_transform=result.job_results["weights"]["transform"],
                      allow_unsafe_pickle=allow_unsafe)
        try:
            result.job_results["profile"] = profile_run(ctx, p4)
        except JobError as e:
            banners.append(("TIER4_UNAVAILABLE", "warning", f"Tier 4 failed: {e}"))
    ir = apply_overlays(result.ir, ctx, result.job_results)
    result.ir = _with_banners(ir, banners)
    result.banners = [*result.banners, *[b[2] for b in banners]]
    return result


# --------------------------------------------------------------------- schema
@schema_app.command("dump")
def schema_dump(
    out: Annotated[Path | None, typer.Option("--out", help="Directory for JSON Schema files.")] = None,
) -> None:
    """Emit JSON Schemas for the frozen IR and Patch contracts (frontend type generation)."""
    from archlens.ir.patch_schema import EditPatch, VerificationReport
    from archlens.ir.schema import ArchIR

    schemas = {
        "arch_ir.schema.json": ArchIR.model_json_schema(),
        "edit_patch.schema.json": EditPatch.model_json_schema(),
        "verification_report.schema.json": VerificationReport.model_json_schema(),
    }
    if out is None:
        sys.stdout.write(json.dumps(schemas, indent=2, sort_keys=True) + "\n")
        return
    out.mkdir(parents=True, exist_ok=True)
    for name, sch in schemas.items():
        (out / name).write_text(json.dumps(sch, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    typer.echo(f"Wrote {len(schemas)} schemas to {out}")


# ------------------------------------------------------- later milestones
def _later(name: str, milestone: str) -> None:
    typer.echo(f"`archlens {name}` is not implemented yet (planned for {milestone}).", err=True)
    raise typer.Exit(2)


@app.command(hidden=True)
def analyze() -> None:
    """Headless analysis to a portable bundle (v1.0)."""
    _later("analyze", "v1.0")


@app.command(hidden=True)
def view() -> None:
    """Open a portable .archlens bundle (v1.0)."""
    _later("view", "v1.0")


@app.command()
def export(
    repo_path: Annotated[Path, typer.Argument(exists=True, help="Repo folder, or a model .py file to analyze.")],
    output: Annotated[Path, typer.Option("-o", "--output", help="Output file (format from suffix).")],
    preset: Annotated[str, typer.Option("--preset", help="neurips_pastel|okabe_ito|grayscale")] = "",
    fmt: Annotated[str | None, typer.Option("--format", help="pdf|svg|png|tex (default: from -o suffix)")] = None,
    level: Annotated[str, typer.Option("--level", help="macro|module|op")] = "macro",
    font: Annotated[str, typer.Option("--font", help="sans|serif")] = "sans",
    direction: Annotated[str, typer.Option("--direction", help="TB|LR")] = "TB",
    zoom: Annotated[str | None, typer.Option("--zoom", help="node id to expand in a callout ('auto', 'none')")] = "auto",
    show_clutter: Annotated[bool, typer.Option("--show-clutter", help="Keep Dropout/Identity/Reshape nodes.")] = False,
    show_shapes: Annotated[bool, typer.Option("--shapes", help="Label edges with tensor shapes (Tier 2).")] = False,
    dpi: Annotated[int, typer.Option("--dpi", help="PNG resolution (300 or 600).")] = 300,
    entry: Annotated[str | None, typer.Option("--entry")] = None,
) -> None:
    """Headless research-paper figure / table export."""
    from archlens.analyzers.orchestrator import inspect_repo
    from archlens.config import load_settings
    from archlens.exporter.api import export as do_export
    from archlens.exporter.overrides import load_overrides
    from archlens.exporter.paper_png import PngUnavailable
    from archlens.exporter.scene import ExportSettings

    fmt = (fmt or output.suffix.lstrip(".")).lower()
    if fmt not in ("pdf", "svg", "png", "tex"):
        raise typer.BadParameter("--format must be pdf, svg, png or tex")
    if level not in ("macro", "module", "op") or font not in ("sans", "serif") or direction not in ("TB", "LR"):
        raise typer.BadParameter("invalid --level/--font/--direction")
    settings = load_settings(repo_path)
    theme = preset or settings.defaults.paper_theme
    result = inspect_repo(repo_path, settings, "1", entry)
    ov = load_overrides(repo_path)
    st = ExportSettings(level=level, theme=theme, font=font, direction=direction,
                        show_clutter=show_clutter, show_shapes=show_shapes,
                        zoom=None if zoom in (None, "none") else zoom)
    try:
        res = do_export(result.ir, st, fmt, ov.labels, ov.hidden, dpi)  # type: ignore[arg-type]
    except PngUnavailable as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(2) from e
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    output.write_bytes(res.data)
    size = f" ({res.width:.0f}x{res.height:.0f} pt)" if res.width else ""
    typer.echo(f"Wrote {output}{size}")


def examples_dir() -> Path:
    from importlib.resources import files

    bundled = Path(str(files("archlens"))) / "examples"
    if bundled.is_dir():
        return bundled
    return Path(__file__).resolve().parents[2] / "examples"


@app.command()
def demo(
    port: Annotated[int, typer.Option("--port")] = 8765,
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    no_browser: Annotated[bool, typer.Option("--no-browser")] = False,
) -> None:
    """Open the dashboard preloaded with the bundled example repos."""
    from archlens.server import make_state, serve

    ex = examples_dir()
    roots = [ex / name for name in ("mini_dit", "buggy_cnn") if (ex / name).is_dir()]
    if not roots:
        typer.echo(f"error: bundled examples not found at {ex}", err=True)
        raise typer.Exit(2)
    state = make_state(roots, "1", read_only=True)
    for p in state.projects.values():
        p.analyze()
    serve(state, host, port, open_browser=not no_browser)


@app.command("ci-diff", hidden=True)
def ci_diff() -> None:
    """Architecture diff for PR comments (v1.0)."""
    _later("ci-diff", "v1.0")


def main() -> None:
    app()


if __name__ == "__main__":
    main()

"""Single entry point used by the CLI (`archlens export`) and the dashboard API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from archlens.exporter.latex_table import latex_table
from archlens.exporter.paper_pdf import render_pdf
from archlens.exporter.paper_png import render_png
from archlens.exporter.paper_svg import render_svg
from archlens.exporter.scene import ExportSettings, build_scene
from archlens.ir.schema import ArchIR

Format = Literal["svg", "pdf", "png", "tex"]
MEDIA = {"svg": "image/svg+xml", "pdf": "application/pdf", "png": "image/png", "tex": "application/x-tex"}


@dataclass
class ExportResult:
    data: bytes
    media_type: str
    ext: str
    width: float | None = None
    height: float | None = None


def export(
    ir: ArchIR,
    settings: ExportSettings,
    fmt: Format = "svg",
    labels: dict[str, str] | None = None,
    hidden: list[str] | None = None,
    dpi: int = 300,
) -> ExportResult:
    if fmt == "tex":
        return ExportResult(latex_table(ir, labels).encode(), MEDIA["tex"], "tex")
    sc, _, _ = build_scene(ir, settings, labels, frozenset(hidden or ()))
    title = ir.model_meta.class_name if ir.model_meta else "Architecture"
    if fmt == "pdf":
        data = render_pdf(sc, title)
    else:
        svg = render_svg(sc, title)
        data = render_png(svg, sc, dpi) if fmt == "png" else svg.encode()
    return ExportResult(data, MEDIA[fmt], fmt, sc.width, sc.height)

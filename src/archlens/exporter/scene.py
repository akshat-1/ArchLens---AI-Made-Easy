"""Layout + theme -> backend-neutral drawing primitives (consumed by the SVG and PDF writers)."""

from __future__ import annotations

from dataclasses import dataclass, field

from archlens.exporter.abstraction import FigureGraph, FigureOptions, build_figure
from archlens.exporter.layout import Box, Layout, LayoutStyle, layout_figure
from archlens.exporter.themes import Theme, category, get_theme
from archlens.ir.schema import ArchIR

ARROW = 4.2


@dataclass
class Rect:
    x: float
    y: float
    w: float
    h: float
    fill: str | None
    stroke: str | None
    sw: float = 0.8
    rx: float = 0.0
    dash: tuple[float, ...] | None = None
    hatch: str | None = None


@dataclass
class Circle:
    cx: float
    cy: float
    r: float
    fill: str | None
    stroke: str | None
    sw: float = 0.8


@dataclass
class Polyline:
    points: list[tuple[float, float]]
    stroke: str
    sw: float = 0.8
    dash: tuple[float, ...] | None = None


@dataclass
class Polygon:
    points: list[tuple[float, float]]
    fill: str


@dataclass
class Text:
    x: float
    y: float  # baseline
    text: str
    size: float
    family: str
    bold: bool
    anchor: str  # "middle" | "start" | "end"
    color: str


Prim = Rect | Circle | Polyline | Polygon | Text


@dataclass
class Item:
    prim: Prim
    node_id: str | None = None


@dataclass
class Scene:
    width: float
    height: float
    items: list[Item] = field(default_factory=list)
    theme: Theme | None = None

    def add(self, prim: Prim, node_id: str | None = None) -> None:
        self.items.append(Item(prim, node_id))


@dataclass
class ExportSettings:
    level: str = "macro"
    theme: str = "neurips_pastel"
    font: str = "sans"  # sans | serif
    direction: str = "TB"
    show_clutter: bool = False
    show_shapes: bool = False
    zoom: str | None = "auto"
    font_size: float = 9.0


def _baseline(cy: float, size: float) -> float:
    return cy + size * 0.35


def _arrow(pts: list[tuple[float, float]]) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    (x0, y0), (x1, y1) = pts[-2], pts[-1]
    dx, dy = x1 - x0, y1 - y0
    length = max(1e-6, (dx * dx + dy * dy) ** 0.5)
    ux, uy = dx / length, dy / length
    a = min(ARROW, length * 0.9)
    bx, by = x1 - ux * a, y1 - uy * a
    px, py = -uy * a * 0.45, ux * a * 0.45
    head = [(x1, y1), (bx + px, by + py), (bx - px, by - py)]
    return [*pts[:-1], (bx, by)], head


def _draw_layout(sc: Scene, fig: FigureGraph, lay: Layout, th: Theme, st: ExportSettings) -> None:
    fs = st.font_size
    for fr in lay.frames:
        b = fr.box
        sc.add(Rect(b.x, b.y, b.w, b.h, None, th.frame, 0.7, 4.0, (3.0, 2.0)), fr.id)
        sc.add(Text(b.x + 5, b.y + fs * 0.95 + 1, fr.label, fs * 0.85, st.font, True, "start", th.frame), fr.id)
    for e in lay.edges:
        color = th.skip if e.kind == "skip" else th.edge
        line, head = _arrow(e.points)
        sc.add(Polyline(line, color, th.edge_width, (2.5, 1.6) if e.kind == "skip" else None))
        sc.add(Polygon(head, color))
        if e.label and len(e.points) >= 2:
            (x0, y0), (x1, y1) = e.points[-2], e.points[-1]
            sc.add(Text((x0 + x1) / 2 + 3, (y0 + y1) / 2, e.label, fs * 0.75, st.font, False, "start", th.text))
    for nid, b in lay.boxes.items():
        _draw_node(sc, fig, nid, b, th, st)


def _draw_node(sc: Scene, fig: FigureGraph, nid: str, b: Box, th: Theme, st: ExportSettings) -> None:
    n = fig.nodes[nid]
    fs = st.font_size
    cat = "io" if n.kind == "io" else category(n.op_type)
    if n.kind == "merge":
        r = b.w / 2
        sc.add(Circle(b.cx, b.cy, r, th.fill("merge"), th.stroke, th.stroke_width), nid)
        k = r * 0.55
        if n.label == "+":
            sc.add(Polyline([(b.cx - k, b.cy), (b.cx + k, b.cy)], th.stroke, 0.9), nid)
            sc.add(Polyline([(b.cx, b.cy - k), (b.cx, b.cy + k)], th.stroke, 0.9), nid)
        elif n.label == "×":
            d = k * 0.75
            sc.add(Polyline([(b.cx - d, b.cy - d), (b.cx + d, b.cy + d)], th.stroke, 0.9), nid)
            sc.add(Polyline([(b.cx - d, b.cy + d), (b.cx + d, b.cy - d)], th.stroke, 0.9), nid)
        else:
            sc.add(Text(b.cx, _baseline(b.cy, fs * 0.9), n.label, fs * 0.9, st.font, True, "middle", th.text), nid)
        return
    if n.kind in ("io", "param"):
        sc.add(Rect(b.x, b.y, b.w, b.h, th.fill(cat), th.stroke, th.stroke_width, b.h / 2), nid)
        sc.add(Text(b.cx, _baseline(b.cy, fs), n.label, fs, st.font, False, "middle", th.text), nid)
        return
    fill = th.fill(cat)
    hatch = th.hatches.get(cat)
    if n.repeat > 1:  # stacked plates behind repeated blocks
        for k in (2, 1):
            off = 2.2 * k
            sc.add(Rect(b.x + off, b.y - off, b.w, b.h, fill, th.stroke, th.stroke_width * 0.8, 3.0), nid)
    sc.add(Rect(b.x, b.y, b.w, b.h, fill, th.stroke, th.stroke_width, 3.0, None, hatch), nid)
    label = n.label + (f" ×{n.repeat}" if n.repeat > 1 else "")
    if hatch:  # white backing keeps labels legible over hatching
        from archlens.exporter.fonts import text_width

        tw = text_width(label, fs, st.font, True)
        sc.add(Rect(b.cx - tw / 2 - 3, b.cy - fs * 0.62, tw + 6, fs * 1.24, "#FFFFFF", None, 0, 2.0), nid)
    sc.add(Text(b.cx, _baseline(b.cy, fs), label, fs, st.font, True, "middle", th.text), nid)


def build_scene(ir: ArchIR, st: ExportSettings, labels: dict[str, str] | None = None,
                hidden: frozenset[str] = frozenset()) -> tuple[Scene, Layout, FigureGraph]:
    from archlens.exporter.abstraction import DEFAULT_CLUTTER

    opts = FigureOptions(
        level=st.level,  # type: ignore[arg-type]
        hide_types=frozenset() if st.show_clutter else DEFAULT_CLUTTER,
        hidden_ids=hidden,
        labels=labels or {},
        show_shapes=st.show_shapes,
        zoom=st.zoom if st.level == "macro" else None,
    )
    fig = build_figure(ir, opts)
    style = LayoutStyle(font=st.font, font_size=st.font_size)
    lay = layout_figure(fig, st.direction, style)  # type: ignore[arg-type]
    th = get_theme(st.theme)
    sc = Scene(lay.width, lay.height, theme=th)
    if lay.zoom is not None and lay.zoom_frame is not None and fig.zoom is not None:
        for seg in lay.callout:
            sc.add(Polyline(seg, th.callout, 0.6, (2.0, 2.0)))
        zb = lay.zoom_frame.box
        sc.add(Rect(zb.x, zb.y, zb.w, zb.h, "#FFFFFF", th.callout, 0.7, 5.0, (3.0, 2.0)))
        sc.add(Text(zb.x + 6, zb.y + st.font_size + 2, lay.zoom_frame.label, st.font_size * 0.9, st.font, True, "start", th.frame))
        _draw_layout(sc, fig.zoom, lay.zoom, th, st)
    _draw_layout(sc, fig, lay, th, st)
    crop(sc)
    return sc, lay, fig


def prim_bounds(p: Prim) -> tuple[float, float, float, float]:
    from archlens.exporter.fonts import text_width

    if isinstance(p, Rect):
        h = p.sw / 2
        return p.x - h, p.y - h, p.x + p.w + h, p.y + p.h + h
    if isinstance(p, Circle):
        r = p.r + p.sw / 2
        return p.cx - r, p.cy - r, p.cx + r, p.cy + r
    if isinstance(p, Polyline | Polygon):
        xs = [x for x, _ in p.points]
        ys = [y for _, y in p.points]
        h = getattr(p, "sw", 0.0) / 2
        return min(xs) - h, min(ys) - h, max(xs) + h, max(ys) + h
    w = text_width(p.text, p.size, p.family, p.bold)
    x0 = p.x - (w / 2 if p.anchor == "middle" else (w if p.anchor == "end" else 0))
    return x0, p.y - p.size * 0.75, x0 + w, p.y + p.size * 0.22


def crop(sc: Scene, margin: float = 4.0) -> Scene:
    """Translate so the drawing is tight-cropped with a uniform margin."""
    if not sc.items:
        return sc
    bs = [prim_bounds(i.prim) for i in sc.items]
    x0, y0 = min(b[0] for b in bs), min(b[1] for b in bs)
    x1, y1 = max(b[2] for b in bs), max(b[3] for b in bs)
    dx, dy = margin - x0, margin - y0
    for it in sc.items:
        p = it.prim
        if isinstance(p, Rect):
            p.x += dx
            p.y += dy
        elif isinstance(p, Circle):
            p.cx += dx
            p.cy += dy
        elif isinstance(p, Polyline | Polygon):
            p.points = [(x + dx, y + dy) for x, y in p.points]
        else:
            p.x += dx
            p.y += dy
    sc.width = round(x1 - x0 + 2 * margin, 2)
    sc.height = round(y1 - y0 + 2 * margin, 2)
    return sc

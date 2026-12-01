"""Clean, editable vector SVG (one <g data-node-id> per node for the Paper Studio)."""

from __future__ import annotations

from xml.sax.saxutils import escape, quoteattr

from archlens.exporter.fonts import SVG_FAMILY
from archlens.exporter.scene import Circle, Polygon, Polyline, Rect, Scene, Text

HATCH_PATHS = {
    "diag": "M-1,1 l2,-2 M0,6 l6,-6 M5,7 l2,-2",
    "back": "M-1,5 l2,2 M0,0 l6,6 M5,-1 l2,2",
    "cross": "M-1,1 l2,-2 M0,6 l6,-6 M5,7 l2,-2 M-1,5 l2,2 M0,0 l6,6 M5,-1 l2,2",
    "horiz": "M0,3 h6",
    "vert": "M3,0 v6",
}


def _n(v: float) -> str:
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _pts(points) -> str:
    return " ".join(f"{_n(x)},{_n(y)}" for x, y in points)


def _dash(d) -> str:
    return f' stroke-dasharray="{" ".join(_n(v) for v in d)}"' if d else ""


def render_svg(sc: Scene, title: str = "Architecture") -> str:
    hatches = sorted({i.prim.hatch for i in sc.items if isinstance(i.prim, Rect) and i.prim.hatch})
    out = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{_n(sc.width)}pt" height="{_n(sc.height)}pt" '
        f'viewBox="0 0 {_n(sc.width)} {_n(sc.height)}" font-family={quoteattr(SVG_FAMILY["sans"])}>',
        f"<title>{escape(title)}</title>",
    ]
    if hatches:
        out.append("<defs>")
        for h in hatches:
            out.append(
                f'<pattern id="hatch-{h}" patternUnits="userSpaceOnUse" width="6" height="6">'
                f'<path d="{HATCH_PATHS[h]}" stroke="#555" stroke-width="0.4" fill="none"/></pattern>'
            )
        out.append("</defs>")
    current: str | None = None
    for it in sc.items:
        if it.node_id != current:
            if current is not None:
                out.append("</g>")
            if it.node_id is not None:
                out.append(f"<g data-node-id={quoteattr(it.node_id)} class=\"node\">")
            current = it.node_id
        p = it.prim
        if isinstance(p, Rect):
            fill = p.fill or "none"
            stroke = p.stroke or "none"
            rx = f' rx="{_n(p.rx)}"' if p.rx else ""
            out.append(
                f'<rect x="{_n(p.x)}" y="{_n(p.y)}" width="{_n(p.w)}" height="{_n(p.h)}"{rx} '
                f'fill="{fill}" stroke="{stroke}" stroke-width="{_n(p.sw)}"{_dash(p.dash)}/>'
            )
            if p.hatch:
                out.append(
                    f'<rect x="{_n(p.x)}" y="{_n(p.y)}" width="{_n(p.w)}" height="{_n(p.h)}"{rx} '
                    f'fill="url(#hatch-{p.hatch})" stroke="none"/>'
                )
        elif isinstance(p, Circle):
            out.append(
                f'<circle cx="{_n(p.cx)}" cy="{_n(p.cy)}" r="{_n(p.r)}" fill="{p.fill or "none"}" '
                f'stroke="{p.stroke or "none"}" stroke-width="{_n(p.sw)}"/>'
            )
        elif isinstance(p, Polyline):
            out.append(
                f'<polyline points="{_pts(p.points)}" fill="none" stroke="{p.stroke}" '
                f'stroke-width="{_n(p.sw)}" stroke-linejoin="round"{_dash(p.dash)}/>'
            )
        elif isinstance(p, Polygon):
            out.append(f'<polygon points="{_pts(p.points)}" fill="{p.fill}"/>')
        elif isinstance(p, Text):
            weight = ' font-weight="bold"' if p.bold else ""
            fam = f" font-family={quoteattr(SVG_FAMILY[p.family])}" if p.family != "sans" else ""
            out.append(
                f'<text x="{_n(p.x)}" y="{_n(p.y)}" font-size="{_n(p.size)}" text-anchor="{p.anchor}" '
                f'fill="{p.color}"{weight}{fam}>{escape(p.text)}</text>'
            )
    if current is not None:
        out.append("</g>")
    out.append("</svg>")
    return "\n".join(out) + "\n"

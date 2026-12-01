"""Dependency-free PDF 1.4 writer (base-14 fonts, vector paths, tight MediaBox)."""

from __future__ import annotations

import zlib

from archlens.exporter.fonts import pdf_font_name, text_width
from archlens.exporter.scene import Circle, Polygon, Polyline, Rect, Scene, Text

_K = 0.5522847498  # circle bezier constant


def _rgb(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))  # type: ignore[return-value]


def _f(v: float) -> str:
    s = f"{v:.3f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _esc(text: str) -> bytes:
    raw = text.encode("cp1252", errors="replace")
    return raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


class _Canvas:
    def __init__(self, height: float):
        self.h = height
        self.ops: list[bytes] = []

    def y(self, v: float) -> float:
        return self.h - v

    def op(self, s: str) -> None:
        self.ops.append(s.encode("latin-1"))

    def color(self, fill: str | None, stroke: str | None) -> None:
        if fill:
            self.op("{} {} {} rg".format(*map(_f, _rgb(fill))))
        if stroke:
            self.op("{} {} {} RG".format(*map(_f, _rgb(stroke))))

    def rrect(self, x: float, y: float, w: float, h: float, r: float) -> None:
        r = min(r, w / 2, h / 2)
        if r <= 0:
            self.op(f"{_f(x)} {_f(self.y(y + h))} {_f(w)} {_f(h)} re")
            return
        k = r * _K
        x0, x1, ya, yb = x, x + w, self.y(y), self.y(y + h)
        self.op(f"{_f(x0 + r)} {_f(ya)} m")
        self.op(f"{_f(x1 - r)} {_f(ya)} l")
        self.op(f"{_f(x1 - r + k)} {_f(ya)} {_f(x1)} {_f(ya - r + k)} {_f(x1)} {_f(ya - r)} c")
        self.op(f"{_f(x1)} {_f(yb + r)} l")
        self.op(f"{_f(x1)} {_f(yb + r - k)} {_f(x1 - r + k)} {_f(yb)} {_f(x1 - r)} {_f(yb)} c")
        self.op(f"{_f(x0 + r)} {_f(yb)} l")
        self.op(f"{_f(x0 + r - k)} {_f(yb)} {_f(x0)} {_f(yb + r - k)} {_f(x0)} {_f(yb + r)} c")
        self.op(f"{_f(x0)} {_f(ya - r)} l")
        self.op(f"{_f(x0)} {_f(ya - r + k)} {_f(x0 + r - k)} {_f(ya)} {_f(x0 + r)} {_f(ya)} c h")

    def circle(self, cx: float, cy: float, r: float) -> None:
        cy = self.y(cy)
        k = r * _K
        self.op(f"{_f(cx + r)} {_f(cy)} m")
        self.op(f"{_f(cx + r)} {_f(cy + k)} {_f(cx + k)} {_f(cy + r)} {_f(cx)} {_f(cy + r)} c")
        self.op(f"{_f(cx - k)} {_f(cy + r)} {_f(cx - r)} {_f(cy + k)} {_f(cx - r)} {_f(cy)} c")
        self.op(f"{_f(cx - r)} {_f(cy - k)} {_f(cx - k)} {_f(cy - r)} {_f(cx)} {_f(cy - r)} c")
        self.op(f"{_f(cx + k)} {_f(cy - r)} {_f(cx + r)} {_f(cy - k)} {_f(cx + r)} {_f(cy)} c h")

    def hatch(self, p: Rect) -> None:
        self.op("q")
        self.rrect(p.x, p.y, p.w, p.h, p.rx)
        self.op("W n 0.333 0.333 0.333 RG 0.4 w")
        step = 6.0
        lines: list[tuple[float, float, float, float]] = []
        x0, y0, x1, y1 = p.x, p.y, p.x + p.w, p.y + p.h
        span = p.w + p.h
        if p.hatch in ("diag", "cross"):
            t = 0.0
            while t <= span:
                lines.append((x0 + t, y0, x0 + t - p.h, y1))
                t += step
        if p.hatch in ("back", "cross"):
            t = 0.0
            while t <= span:
                lines.append((x1 - t, y0, x1 - t + p.h, y1))
                t += step
        if p.hatch == "horiz":
            yy = y0 + step / 2
            while yy < y1:
                lines.append((x0, yy, x1, yy))
                yy += step
        if p.hatch == "vert":
            xx = x0 + step / 2
            while xx < x1:
                lines.append((xx, y0, xx, y1))
                xx += step
        for a, b, c, d in lines:
            self.op(f"{_f(a)} {_f(self.y(b))} m {_f(c)} {_f(self.y(d))} l S")
        self.op("Q")


def render_pdf(sc: Scene, title: str = "Architecture") -> bytes:
    cv = _Canvas(sc.height)
    fonts: dict[str, str] = {}
    for it in sc.items:
        p = it.prim
        if isinstance(p, Rect):
            cv.op("q")
            cv.color(p.fill, p.stroke)
            cv.op(f"{_f(p.sw)} w")
            cv.op(f"[{' '.join(_f(v) for v in p.dash)}] 0 d" if p.dash else "[] 0 d")
            cv.rrect(p.x, p.y, p.w, p.h, p.rx)
            cv.op("B" if p.fill and p.stroke else ("f" if p.fill else "S"))
            cv.op("Q")
            if p.hatch:
                cv.hatch(p)
        elif isinstance(p, Circle):
            cv.op("q")
            cv.color(p.fill, p.stroke)
            cv.op(f"{_f(p.sw)} w")
            cv.circle(p.cx, p.cy, p.r)
            cv.op("B" if p.fill and p.stroke else ("f" if p.fill else "S"))
            cv.op("Q")
        elif isinstance(p, Polyline):
            cv.op("q")
            cv.color(None, p.stroke)
            cv.op(f"{_f(p.sw)} w 1 j")
            cv.op(f"[{' '.join(_f(v) for v in p.dash)}] 0 d" if p.dash else "[] 0 d")
            (x0, y0), *rest = p.points
            cv.op(f"{_f(x0)} {_f(cv.y(y0))} m " + " ".join(f"{_f(x)} {_f(cv.y(y))} l" for x, y in rest) + " S")
            cv.op("Q")
        elif isinstance(p, Polygon):
            cv.op("q")
            cv.color(p.fill, None)
            (x0, y0), *rest = p.points
            cv.op(f"{_f(x0)} {_f(cv.y(y0))} m " + " ".join(f"{_f(x)} {_f(cv.y(y))} l" for x, y in rest) + " h f")
            cv.op("Q")
        elif isinstance(p, Text):
            name = pdf_font_name(p.family, p.bold)
            key = fonts.setdefault(name, f"F{len(fonts) + 1}")
            w = text_width(p.text, p.size, p.family, p.bold)
            x = p.x - (w / 2 if p.anchor == "middle" else (w if p.anchor == "end" else 0))
            cv.op("q")
            cv.color(p.color, None)
            cv.ops.append(
                f"BT /{key} {_f(p.size)} Tf {_f(x)} {_f(cv.y(p.y))} Td (".encode("latin-1")
                + _esc(p.text) + b") Tj ET"
            )
            cv.op("Q")
    content = zlib.compress(b"\n".join(cv.ops), 9)

    objs: list[bytes] = []
    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objs.append(b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>")
    font_refs = " ".join(f"/{k} {5 + i} 0 R" for i, k in enumerate(fonts.values()))
    objs.append(
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {_f(sc.width)} {_f(sc.height)}] "
        f"/Resources << /Font << {font_refs} >> >> /Contents 4 0 R >>".encode()
    )
    objs.append(f"<< /Length {len(content)} /Filter /FlateDecode >>\nstream\n".encode() + content + b"\nendstream")
    for name in fonts:
        objs.append(f"<< /Type /Font /Subtype /Type1 /BaseFont /{name} /Encoding /WinAnsiEncoding >>".encode())
    info_idx = len(objs) + 1
    safe_title = title.replace("\\", "").replace("(", "").replace(")", "")
    objs.append(f"<< /Title ({safe_title}) /Producer (ArchLens) >>".encode("latin-1", "replace"))

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R /Info {info_idx} 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n"
    ).encode()
    return bytes(out)

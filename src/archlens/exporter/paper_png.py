"""PNG export at 300/600 DPI via resvg (optional extra: `pip install archlens-ml[png]`)."""

from __future__ import annotations

from archlens.exporter.scene import Scene


class PngUnavailable(RuntimeError):
    pass


def render_png(svg: str, sc: Scene, dpi: int = 300) -> bytes:
    try:
        import resvg_py
    except ImportError as e:  # pragma: no cover - depends on optional extra
        raise PngUnavailable(
            "PNG export needs the optional renderer: pip install 'archlens-ml[png]' "
            "(or export SVG/PDF; the dashboard can also rasterize in the browser)."
        ) from e
    # Scene units are points (1/72 in).
    # Scene units are points (1/72 in); resvg wants unitless sizes, so render 1 unit = 1 px at
    # zoom dpi/72.
    from archlens.exporter.paper_svg import _n

    unitless = svg.replace(f'width="{_n(sc.width)}pt"', f'width="{_n(sc.width)}"', 1).replace(
        f'height="{_n(sc.height)}pt"', f'height="{_n(sc.height)}"', 1
    )
    data = resvg_py.svg_to_bytes(svg_string=unitless, zoom=dpi / 72.0, background="white")
    return bytes(data)

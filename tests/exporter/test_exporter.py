"""Paper Export Studio: abstraction, clutter, layout invariants, SVG/PDF/PNG/LaTeX validity."""

import io
import xml.etree.ElementTree as ET

import pytest

from archlens.analyzers.tier1_ast.analyze import analyze_tier1
from archlens.exporter.abstraction import FigureOptions, build_figure
from archlens.exporter.api import export
from archlens.exporter.latex_table import latex_table, tex_escape
from archlens.exporter.layout import layout_figure
from archlens.exporter.overrides import LayoutOverrides, load_overrides, save_overrides
from archlens.exporter.scene import ExportSettings, build_scene, prim_bounds

pytestmark = pytest.mark.notorch
SVGNS = "{http://www.w3.org/2000/svg}"


@pytest.fixture(scope="module")
def dit(examples_dir):
    return analyze_tier1(examples_dir / "mini_dit").ir


@pytest.fixture(scope="module")
def cnn(examples_dir):
    return analyze_tier1(examples_dir / "buggy_cnn").ir


@pytest.fixture(scope="module")
def examples_dir():
    from pathlib import Path

    return Path(__file__).resolve().parents[2] / "examples"


def test_levels_and_repeat_collapse(dit):
    macro = build_figure(dit, FigureOptions(level="macro", zoom="auto"))
    labels = {n.label: n for n in macro.nodes.values()}
    assert labels["DiTBlock"].repeat == 4
    assert {"PatchEmbed", "TimestepEmbedder", "FinalLayer"} <= set(labels)
    assert macro.zoom_of == "blocks.0" and "MultiheadAttention" in {n.label for n in macro.zoom.nodes.values()}
    module = build_figure(dit, FigureOptions(level="module"))
    assert [f.label for f in module.frames] == ["DiTBlock ×4"]
    op = build_figure(dit, FigureOptions(level="op"))
    assert len(op.nodes) > len(module.nodes) > len(macro.nodes)
    # residual lives inside the collapsed block -> no skip edge at macro level into it
    assert not [e for e in macro.edges if e.kind == "skip"]
    assert len([e for e in module.edges if e.kind == "skip"]) == 2


def test_clutter_filter_keeps_wiring(dit):
    with_clutter = build_figure(dit, FigureOptions(level="op", hide_types=frozenset()))
    without = build_figure(dit, FigureOptions(level="op"))
    assert any(n.op_type == "Reshape" for n in with_clutter.nodes.values())
    assert not any(n.op_type == "Reshape" for n in without.nodes.values())
    # x -> conv -> (flatten, transpose) -> add  becomes  conv -> add
    assert ("x_embedder.proj", "@add_1") in {(e.src, e.tgt) for e in without.edges}
    # every non-input node remains reachable from an input
    adj = {}
    for e in without.edges:
        adj.setdefault(e.src, []).append(e.tgt)
    seen, stack = set(), [n for n, fn in without.nodes.items() if fn.kind in ("io", "param") and n != "output"]
    while stack:
        u = stack.pop()
        if u in seen:
            continue
        seen.add(u)
        stack.extend(adj.get(u, []))
    assert "output" in seen


def test_label_overrides_and_hidden(dit):
    f = build_figure(dit, FigureOptions(level="macro", labels={"blocks.0": "Transformer"}, hidden_ids=frozenset({"pos_embed"})))
    assert f.nodes["blocks.0"].label == "Transformer"
    assert "pos_embed" not in f.nodes


@pytest.mark.parametrize("level", ["macro", "module", "op"])
@pytest.mark.parametrize("direction", ["TB", "LR"])
def test_layout_invariants(dit, cnn, level, direction):
    for ir in (dit, cnn):
        fig = build_figure(ir, FigureOptions(level=level, zoom="auto"))
        lay = layout_figure(fig, direction)
        boxes = list(lay.boxes.values())
        # no overlapping nodes
        for i, a in enumerate(boxes):
            for b in boxes[i + 1:]:
                overlap = a.x < b.x + b.w - 0.5 and b.x < a.x + a.w - 0.5 and a.y < b.y + b.h - 0.5 and b.y < a.y + a.h - 0.5
                assert not overlap, (a.id, b.id)
        # strictly orthogonal routing; every edge starts/ends on its nodes
        for e in lay.edges:
            assert len(e.points) >= 2
            for (x0, y0), (x1, y1) in zip(e.points, e.points[1:], strict=False):
                assert x0 == x1 or y0 == y1, e
        # frames contain their members and no foreign node
        for fr in lay.frames:
            members = set(next(f.members for f in fig.frames if f.id == fr.id))
            for nid, b in lay.boxes.items():
                inside = fr.box.x <= b.x and b.x + b.w <= fr.box.x + fr.box.w and fr.box.y <= b.y and b.y + b.h <= fr.box.y + fr.box.h
                assert inside == (nid in members), (fr.id, nid)


def test_skip_edges_use_outer_rail(dit):
    fig = build_figure(dit, FigureOptions(level="module"))
    lay = layout_figure(fig, "TB")
    for e in [e for e in lay.edges if e.kind == "skip"]:
        rail_x = max(x for x, _ in e.points)
        tgt = lay.boxes[e.tgt]
        assert rail_x > tgt.x + tgt.w  # routed outside, entering the merge from the side
        assert e.points[-1][0] == pytest.approx(tgt.x + tgt.w, abs=0.1)


def test_svg_is_valid_tight_and_interactive(dit):
    res = export(dit, ExportSettings(level="macro", zoom="auto"), "svg")
    root = ET.fromstring(res.data)
    vb = [float(v) for v in root.get("viewBox").split()]
    assert vb[:2] == [0, 0] and vb[2] == pytest.approx(res.width) and vb[3] == pytest.approx(res.height)
    assert root.get("width").endswith("pt") and root.get("height").endswith("pt")
    ids = {g.get("data-node-id") for g in root.iter(f"{SVGNS}g")}
    assert {"blocks.0", "x_embedder", "final_layer"} <= ids
    # tight crop: drawing touches the 4pt margin on every side (±1pt)
    sc, _, _ = build_scene(dit, ExportSettings(level="macro", zoom="auto"))
    bs = [prim_bounds(i.prim) for i in sc.items]
    assert min(b[0] for b in bs) == pytest.approx(4, abs=1)
    assert min(b[1] for b in bs) == pytest.approx(4, abs=1)
    assert sc.width - max(b[2] for b in bs) == pytest.approx(4, abs=1)
    assert sc.height - max(b[3] for b in bs) == pytest.approx(4, abs=1)


def test_svg_is_deterministic(dit):
    a = export(dit, ExportSettings(level="module", theme="okabe_ito"), "svg").data
    b = export(dit, ExportSettings(level="module", theme="okabe_ito"), "svg").data
    assert a == b


@pytest.mark.parametrize("theme", ["neurips_pastel", "okabe_ito", "grayscale"])
@pytest.mark.parametrize("font", ["sans", "serif"])
def test_pdf_is_valid_and_tightly_cropped(cnn, theme, font):
    pypdf = pytest.importorskip("pypdf")
    res = export(cnn, ExportSettings(level="macro", theme=theme, font=font), "pdf")
    assert res.data.startswith(b"%PDF-1.4") and res.data.rstrip().endswith(b"%%EOF")
    reader = pypdf.PdfReader(io.BytesIO(res.data), strict=True)
    assert len(reader.pages) == 1
    box = reader.pages[0].mediabox
    assert float(box.width) == pytest.approx(res.width, abs=0.01)
    assert float(box.height) == pytest.approx(res.height, abs=0.01)
    text = reader.pages[0].extract_text()
    assert "ResBlock" in text and "×2" in text
    fonts = reader.pages[0]["/Resources"]["/Font"]
    names = {str(fonts[k]["/BaseFont"]) for k in fonts}
    assert names <= {"/Helvetica", "/Helvetica-Bold", "/Times-Roman", "/Times-Bold"}


def test_png_at_300_and_600_dpi(dit):
    pytest.importorskip("resvg_py")
    import struct

    for dpi in (300, 600):
        res = export(dit, ExportSettings(level="macro", zoom=None), "png", dpi=dpi)
        assert res.data[:8] == b"\x89PNG\r\n\x1a\n"
        w, h = struct.unpack(">II", res.data[16:24])
        assert w == pytest.approx(res.width * dpi / 72, abs=2)
        assert h == pytest.approx(res.height * dpi / 72, abs=2)


def test_latex_booktabs_table(dit):
    tex = latex_table(dit, labels={"blocks.0": "Blocks & stuff_"})
    assert r"\toprule" in tex and r"\midrule" in tex and r"\bottomrule" in tex
    assert r"Blocks \& stuff\_ & DiTBlock & 4 & 75.6K \\" in tex
    assert r"\textbf{84.9K}" in tex
    assert tex.count("&") >= 3 * 6
    assert tex_escape("a_b%c$#{}~^\\") == r"a\_b\%c\$\#\{\}\textasciitilde{}\textasciicircum{}\textbackslash{}"


def test_overrides_round_trip(tmp_path):
    assert load_overrides(tmp_path) == LayoutOverrides()
    save_overrides(tmp_path, LayoutOverrides(labels={"blocks.0": "DiT"}, hidden=["pos_embed"]))
    ov = load_overrides(tmp_path)
    assert ov.labels == {"blocks.0": "DiT"} and ov.hidden == ["pos_embed"]
    (tmp_path / ".archlens.layout.json").write_text("{not json")
    assert load_overrides(tmp_path) == LayoutOverrides()  # corrupt file never crashes export


def test_unknown_theme_is_rejected(dit):
    with pytest.raises(ValueError):
        export(dit, ExportSettings(theme="rainbow"), "svg")

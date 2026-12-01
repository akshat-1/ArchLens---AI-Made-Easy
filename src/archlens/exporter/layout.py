"""Academic layout engine: layered placement + strict orthogonal (Manhattan) routing.

* Layering by longest path; sources (inputs/params) are sunk next to their first consumer.
* Ordering by barycenter sweeps; cross coordinates align single-input chains on a straight spine.
* Edges between adjacent layers use dedicated tracks in the inter-layer channel.
* Longer edges are routed on outer rails: residual/skip edges on the right rail entering the
  merge node from the side, other long data edges on the left rail.
Everything is computed in (main, cross) coordinates and mapped to x/y for TB or LR flow.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from archlens.exporter.abstraction import FigureGraph
from archlens.exporter.fonts import text_width

Direction = Literal["TB", "LR"]


@dataclass
class LayoutStyle:
    font: str = "sans"
    font_size: float = 9.0
    pad_x: float = 9.0
    node_h: float = 22.0
    merge_d: float = 15.0
    layer_gap: float = 26.0
    node_gap: float = 14.0
    rail_gap: float = 7.0
    rail_margin: float = 12.0
    frame_pad: float = 8.0
    frame_header: float = 13.0
    zoom_gap: float = 46.0
    margin: float = 4.0


@dataclass
class Box:
    id: str
    x: float
    y: float
    w: float
    h: float

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2


@dataclass
class RoutedEdge:
    src: str
    tgt: str
    kind: str
    points: list[tuple[float, float]]
    label: str | None = None


@dataclass
class FrameBox:
    id: str
    label: str
    box: Box


@dataclass
class Layout:
    direction: Direction
    boxes: dict[str, Box] = field(default_factory=dict)
    edges: list[RoutedEdge] = field(default_factory=list)
    frames: list[FrameBox] = field(default_factory=list)
    zoom: Layout | None = None
    zoom_frame: FrameBox | None = None
    callout: list[list[tuple[float, float]]] = field(default_factory=list)
    width: float = 0.0
    height: float = 0.0


# ----------------------------------------------------------------- sizing
def node_size(fig: FigureGraph, nid: str, st: LayoutStyle) -> tuple[float, float]:
    n = fig.nodes[nid]
    if n.kind == "merge":
        return st.merge_d, st.merge_d
    label = n.label + (f" ×{n.repeat}" if n.repeat > 1 else "")
    w = text_width(label, st.font_size, st.font, bold=n.kind == "block") + 2 * st.pad_x
    if n.kind in ("io", "param"):
        return max(w, 26.0), st.node_h - 4
    return max(w, 48.0), st.node_h


# ----------------------------------------------------------------- layering
def _layers(fig: FigureGraph) -> dict[str, int]:
    ids = list(fig.nodes)
    succ: dict[str, list[str]] = {i: [] for i in ids}
    pred: dict[str, list[str]] = {i: [] for i in ids}
    for e in fig.edges:
        succ[e.src].append(e.tgt)
        pred[e.tgt].append(e.src)
    # cycle-safe longest path via DFS ordering (back edges ignored)
    state: dict[str, int] = {}
    order: list[str] = []

    def dfs(u: str) -> None:
        stack = [(u, iter(succ[u]))]
        state[u] = 1
        while stack:
            v, it = stack[-1]
            nxt = next(it, None)
            if nxt is None:
                state[v] = 2
                order.append(v)
                stack.pop()
            elif state.get(nxt) is None:
                state[nxt] = 1
                stack.append((nxt, iter(succ[nxt])))

    for i in ids:
        if not pred[i] and i not in state:
            dfs(i)
    for i in ids:
        if i not in state:
            dfs(i)
    topo = list(reversed(order))
    pos = {n: k for k, n in enumerate(topo)}
    layer = {i: 0 for i in ids}
    for u in topo:
        for v in succ[u]:
            if pos[v] > pos[u]:
                layer[v] = max(layer[v], layer[u] + 1)
    # sink sources next to their first consumer
    for u in ids:
        if not pred[u] and succ[u]:
            fwd = [layer[v] for v in succ[u] if pos[v] > pos[u]]
            if fwd:
                layer[u] = max(layer[u], min(fwd) - 1)
    _frame_adjust(fig, layer, topo, succ, pred, pos)
    return layer


def _frame_adjust(fig, layer, topo, succ, pred, pos) -> None:
    """Keep ×N frames contiguous: a frame starts after all its external inputs, and side
    branches that only feed nodes after the frame are placed after it (ALAP)."""
    if not fig.frames:
        return

    def propagate() -> None:
        for u in topo:
            for v in succ[u]:
                if pos[v] > pos[u]:
                    layer[v] = max(layer[v], layer[u] + 1)

    for _ in range(3):
        for fr in fig.frames:
            members = set(fr.members)
            ext = [layer[p] for m in members for p in pred[m] if p not in members and pos[p] < pos[m]]
            if ext:
                start = max(ext) + 1
                for m in members:
                    if layer[m] < start:
                        layer[m] = start
            propagate()
        for fr in fig.frames:
            members = set(fr.members)
            fs = min(layer[m] for m in members)
            fe = max(layer[m] for m in members)
            for u in reversed(topo):
                if u in members or not (fs <= layer[u] <= fe):
                    continue
                fwd = [layer[v] for v in succ[u] if pos[v] > pos[u]]
                if fwd and min(fwd) > fe:
                    layer[u] = min(fwd) - 1
            propagate()


# ----------------------------------------------------------------- core
def layout_figure(fig: FigureGraph, direction: Direction = "TB", style: LayoutStyle | None = None) -> Layout:
    st = style or LayoutStyle()
    main_lay = _layout_one(fig, direction, st)
    if fig.zoom is not None and fig.zoom_of in main_lay.boxes:
        z = _layout_one(fig.zoom, direction, st)
        anchor = main_lay.boxes[fig.zoom_of]
        _attach_zoom(main_lay, z, anchor, fig, st)
    _normalize(main_lay, st)
    return main_lay


def _layout_one(fig: FigureGraph, direction: Direction, st: LayoutStyle) -> Layout:
    lay = Layout(direction)
    if not fig.nodes:
        return lay
    tb = direction == "TB"
    layer = _layers(fig)
    n_layers = max(layer.values()) + 1
    rows: list[list[str]] = [[] for _ in range(n_layers)]
    for nid in fig.nodes:  # insertion order = IR order (stable)
        rows[layer[nid]].append(nid)
    size = {nid: node_size(fig, nid, st) for nid in fig.nodes}
    cross_sz = {n: (w if tb else h) for n, (w, h) in size.items()}
    main_sz = {n: (h if tb else w) for n, (w, h) in size.items()}

    preds: dict[str, list[str]] = {n: [] for n in fig.nodes}
    succs: dict[str, list[str]] = {n: [] for n in fig.nodes}
    for e in fig.edges:
        if e.kind == "skip":
            continue  # skips go on rails; they must not bend the spine
        preds[e.tgt].append(e.src)
        succs[e.src].append(e.tgt)

    # ---- ordering (barycenter sweeps)
    index = {n: i for r in rows for i, n in enumerate(r)}
    for sweep in range(8):
        rng = range(1, n_layers) if sweep % 2 == 0 else range(n_layers - 2, -1, -1)
        for li in rng:
            nb = preds if sweep % 2 == 0 else succs

            def bc(n: str, nb=nb) -> float:
                vs = [index[m] for m in nb[n]]
                return sum(vs) / len(vs) if vs else index[n]

            rows[li].sort(key=lambda n: (bc(n), index[n]))
            for i, n in enumerate(rows[li]):
                index[n] = i

    # ---- frames: extra spacing around framed (×N) regions
    frame_of: dict[str, str] = {}
    for fr in fig.frames:
        for m in fr.members:
            frame_of.setdefault(m, fr.id)

    # ---- cross coordinates
    cross: dict[str, float] = {}

    def pack(row: list[str], desired: dict[str, float]) -> None:
        if not row:
            return
        pos = [desired[n] for n in row]
        for i in range(1, len(row)):
            gap = st.node_gap + (2 * st.frame_pad if frame_of.get(row[i]) != frame_of.get(row[i - 1]) else 0)
            lo = pos[i - 1] + (cross_sz[row[i - 1]] + cross_sz[row[i]]) / 2 + gap
            pos[i] = max(pos[i], lo)
        shift = sum(desired[n] - p for n, p in zip(row, pos, strict=True)) / len(row)
        # keep order constraints after shifting
        for n, p in zip(row, pos, strict=True):
            cross[n] = p + shift

    for li, row in enumerate(rows):
        acc = 0.0
        tmp = {}
        for n in row:
            tmp[n] = acc + cross_sz[n] / 2
            acc += cross_sz[n] + st.node_gap
        off = acc / 2
        pack(row, {n: v - off for n, v in tmp.items()})
        del li
    for it in range(6):
        down = it % 2 == 0
        rng = range(1, n_layers) if down else range(n_layers - 2, -1, -1)
        for li in rng:
            nb = preds if down else succs
            desired = {}
            for n in rows[li]:
                vs = [cross[m] for m in nb[n] if m in cross]
                desired[n] = (sorted(vs)[len(vs) // 2] if len(vs) % 2 else sum(sorted(vs)[len(vs) // 2 - 1: len(vs) // 2 + 1]) / 2) if vs else cross[n]
            pack(rows[li], desired)

    # ---- keep non-members out of frame columns
    for fr in fig.frames:
        members = [m for m in fr.members if m in cross]
        if not members:
            continue
        fs = min(layer[m] for m in members)
        fe = max(layer[m] for m in members)
        c0 = min(cross[m] - cross_sz[m] / 2 for m in members) - st.frame_pad
        c1 = max(cross[m] + cross_sz[m] / 2 for m in members) + st.frame_pad
        mid = (c0 + c1) / 2
        mset = set(members)
        for li in range(fs, fe + 1):
            row = rows[li]
            for n in row:
                if n in mset:
                    continue
                lo, hi = cross[n] - cross_sz[n] / 2, cross[n] + cross_sz[n] / 2
                if hi > c0 - st.node_gap and lo < c1 + st.node_gap:
                    cross[n] = (c1 + st.node_gap + cross_sz[n] / 2) if cross[n] >= mid else (c0 - st.node_gap - cross_sz[n] / 2)
            row.sort(key=lambda n: cross[n])
            # resolve overlaps created by the move (push outward from the frame)
            for i in range(1, len(row)):
                a, b = row[i - 1], row[i]
                need = cross[a] + (cross_sz[a] + cross_sz[b]) / 2 + st.node_gap
                if cross[b] < need:
                    if b in mset or cross[b] >= mid:
                        cross[b] = need
                    else:
                        cross[a] = cross[b] - (cross_sz[a] + cross_sz[b]) / 2 - st.node_gap

    # ---- main coordinates (rows), with room for frame headers/padding
    row_main: list[float] = []
    cur = 0.0
    starts = {li for fr in fig.frames for li in [min(layer[m] for m in fr.members)]}
    ends = {li for fr in fig.frames for li in [max(layer[m] for m in fr.members)]}
    row_extent = []
    for li, row in enumerate(rows):
        if li in starts:
            cur += st.frame_header + st.frame_pad
        ext = max((main_sz[n] for n in row), default=0.0)
        row_main.append(cur)
        row_extent.append(ext)
        cur += ext + st.layer_gap
        if li in ends:
            cur += st.frame_pad
    main: dict[str, float] = {}
    for li, row in enumerate(rows):
        for n in row:
            main[n] = row_main[li] + (row_extent[li] - main_sz[n]) / 2

    def to_box(n: str) -> Box:
        w, h = size[n]
        if tb:
            return Box(n, cross[n] - w / 2, main[n], w, h)
        return Box(n, main[n], cross[n] - h / 2, w, h)

    lay.boxes = {n: to_box(n) for n in fig.nodes}

    # ---- frames
    for fr in fig.frames:
        bs = [lay.boxes[m] for m in fr.members if m in lay.boxes]
        if not bs:
            continue
        x0 = min(b.x for b in bs) - st.frame_pad
        y0 = min(b.y for b in bs) - st.frame_pad - (st.frame_header if tb else 0)
        x1 = max(b.x + b.w for b in bs) + st.frame_pad
        y1 = max(b.y + b.h for b in bs) + st.frame_pad
        if not tb:
            y0 -= st.frame_header
        lay.frames.append(FrameBox(fr.id, fr.label, Box(fr.id, x0, y0, x1 - x0, y1 - y0)))

    # ---- routing
    _route(fig, lay, layer, rows, row_main, row_extent, cross, cross_sz, st, tb)
    return lay


def _route(fig, lay, layer, rows, row_main, row_extent, cross, cross_sz, st: LayoutStyle, tb: bool) -> None:
    def P(m: float, c: float) -> tuple[float, float]:
        return (c, m) if tb else (m, c)

    box = lay.boxes

    def exit_main(n: str) -> float:
        b = box[n]
        return (b.y + b.h) if tb else (b.x + b.w)

    def entry_main(n: str) -> float:
        b = box[n]
        return b.y if tb else b.x

    def center_main(n: str) -> float:
        b = box[n]
        return b.cy if tb else b.cx

    def half_cross(n: str) -> float:
        return cross_sz[n] / 2

    adjacent = [e for e in fig.edges if layer[e.tgt] - layer[e.src] == 1 and e.kind != "skip"]
    long_edges = [e for e in fig.edges if e not in adjacent]

    # ports: spread inputs/outputs along the entry/exit side
    def ports(key_fn, group: dict[str, list]) -> dict[int, float]:
        out: dict[int, float] = {}
        for n, es in group.items():
            es = sorted(es, key=key_fn)
            k = len(es)
            span = min(cross_sz[n] * 0.6, 10.0 * (k - 1)) if fig.nodes[n].kind != "merge" else 0.0
            for i, e in enumerate(es):
                out[id(e)] = cross[n] + (-span / 2 + span * i / (k - 1) if k > 1 else 0.0)
        return out

    top_entries: dict[str, list] = {}
    bottom_exits: dict[str, list] = {}
    for e in fig.edges:
        if e.kind == "skip" and fig.nodes[e.tgt].kind == "merge":
            pass  # side entry
        else:
            top_entries.setdefault(e.tgt, []).append(e)
        bottom_exits.setdefault(e.src, []).append(e)
    in_port = ports(lambda e: cross[e.src], top_entries)
    out_port = ports(lambda e: cross[e.tgt], bottom_exits)

    # channel tracks (below each layer)
    channel_tracks: dict[int, list[int]] = {}

    def channel_main(li: int, track: int, n_tracks: int) -> float:
        top = row_main[li] + row_extent[li]
        gap = st.layer_gap
        if li + 1 < len(row_main):
            gap = row_main[li + 1] - top
        step = min(4.0, gap / (n_tracks + 1))
        return top + gap / 2 + (track - (n_tracks - 1) / 2) * step

    uses: dict[int, list] = {}
    for e in fig.edges:
        uses.setdefault(layer[e.src], []).append(e)
        if layer[e.tgt] - layer[e.src] > 1 and not (e.kind == "skip" and fig.nodes[e.tgt].kind == "merge"):
            uses.setdefault(layer[e.tgt] - 1, []).append(("in", e))
    track_of: dict[tuple, int] = {}
    for li, items in uses.items():
        bent = []
        for it in items:
            e = it[1] if isinstance(it, tuple) else it
            key = (id(e), "in" if isinstance(it, tuple) else "out")
            bent.append((key, e))
        bent.sort(key=lambda ke: (cross[ke[1].src], cross[ke[1].tgt]))
        for t, (key, _e) in enumerate(bent):
            track_of[key] = t
        channel_tracks[li] = list(range(len(bent)))

    def track_main(li: int, key: tuple) -> float:
        return channel_main(li, track_of.get(key, 0), max(1, len(channel_tracks.get(li, [0]))))

    # rails: lanes per side by interval overlap
    def extent_between(a: int, b: int, side: int) -> float:
        vals = []
        for li in range(a, b + 1):
            for n in rows[li]:
                vals.append(cross[n] + side * half_cross(n))
        for fr in lay.frames:
            bb = fr.box
            vals.append((bb.x + bb.w if side > 0 else bb.x) if tb else (bb.y + bb.h if side > 0 else bb.y))
        return (max(vals) if side > 0 else min(vals)) if vals else 0.0

    def side_of(e) -> int:
        if e.kind == "skip":
            return 1
        a, b = sorted((layer[e.src], layer[e.tgt]))
        spanned = [cross[n] for li in range(a, b + 1) for n in rows[li]]
        center = sum(spanned) / len(spanned) if spanned else 0.0
        return -1 if cross[e.src] <= center else 1

    side_by_edge = {id(e): side_of(e) for e in long_edges}
    # Bus lanes: long edges from one source on one side share a lane (drawn as a single bus).
    groups: dict[tuple[str, int], list] = {}
    for e in long_edges:
        groups.setdefault((e.src, side_by_edge[id(e)]), []).append(e)
    assigned: dict[int, list[tuple[int, int, int]]] = {1: [], -1: []}
    lane_of: dict[int, int] = {}
    for (_src, side), es in sorted(groups.items(), key=lambda kv: (
        max(abs(layer[e.tgt] - layer[e.src]) for e in kv[1]), layer[kv[0][0]], kv[0][0])):
        a = min(min(layer[e.src], layer[e.tgt]) for e in es)
        b = max(max(layer[e.src], layer[e.tgt]) for e in es)
        lane = 0
        while any(lo <= b and a <= hi and ln == lane for lo, hi, ln in assigned[side]):
            lane += 1
        assigned[side].append((a, b, lane))
        for e in es:
            lane_of[id(e)] = lane

    for e in fig.edges:
        s, t = e.src, e.tgt
        sp = out_port.get(id(e), cross[s])
        if e in adjacent:
            m0 = exit_main(s)
            m3 = entry_main(t)
            tp = in_port.get(id(e), cross[t])
            if abs(sp - tp) < 0.5:
                pts = [P(m0, sp), P(m3, sp)]
            else:
                mm = track_main(layer[s], (id(e), "out"))
                pts = [P(m0, sp), P(mm, sp), P(mm, tp), P(m3, tp)]
        else:
            side = side_by_edge[id(e)]
            a, b = layer[s], layer[t]
            grp = groups[(s, side)]
            ga = min(min(layer[x.src], layer[x.tgt]) for x in grp)
            gb = max(max(layer[x.src], layer[x.tgt]) for x in grp)
            rail = extent_between(ga, gb, side) + side * (st.rail_margin + lane_of[id(e)] * st.rail_gap)
            m0 = exit_main(s)
            sp = cross[s]  # bus leaves from the node center
            ms = track_main(a, (id(grp[0]), "out"))
            pts = [P(m0, sp), P(ms, sp), P(ms, rail)]
            if e.kind == "skip" and fig.nodes[t].kind == "merge":
                mc = center_main(t)
                side_entry = cross[t] + side * half_cross(t)
                pts += [P(mc, rail), P(mc, side_entry)]
            else:
                tp = in_port.get(id(e), cross[t])
                mt = track_main(b - 1, (id(e), "in")) if b - 1 >= 0 else entry_main(t) - st.layer_gap / 2
                pts += [P(mt, rail), P(mt, tp), P(entry_main(t), tp)]
        lay.edges.append(RoutedEdge(s, t, e.kind, _dedupe(pts), e.label))


def _dedupe(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for p in pts:
        p = (round(p[0], 2), round(p[1], 2))
        if not out or p != out[-1]:
            out.append(p)
    # drop collinear midpoints
    res = [out[0]]
    for i in range(1, len(out) - 1):
        a, b, c = res[-1], out[i], out[i + 1]
        if (a[0] == b[0] == c[0]) or (a[1] == b[1] == c[1]):
            continue
        res.append(b)
    if len(out) > 1:
        res.append(out[-1])
    return res


# ----------------------------------------------------------------- zoom callout
def _bbox(lay: Layout) -> tuple[float, float, float, float]:
    xs0 = [b.x for b in lay.boxes.values()] + [f.box.x for f in lay.frames]
    ys0 = [b.y for b in lay.boxes.values()] + [f.box.y for f in lay.frames]
    xs1 = [b.x + b.w for b in lay.boxes.values()] + [f.box.x + f.box.w for f in lay.frames]
    ys1 = [b.y + b.h for b in lay.boxes.values()] + [f.box.y + f.box.h for f in lay.frames]
    for e in lay.edges:
        for x, y in e.points:
            xs0.append(x)
            xs1.append(x)
            ys0.append(y)
            ys1.append(y)
    if lay.zoom_frame is not None:
        f = lay.zoom_frame.box
        xs0.append(f.x)
        ys0.append(f.y)
        xs1.append(f.x + f.w)
        ys1.append(f.y + f.h)
    if not xs0:
        return 0, 0, 0, 0
    return min(xs0), min(ys0), max(xs1), max(ys1)


def _shift(lay: Layout, dx: float, dy: float) -> None:
    for b in lay.boxes.values():
        b.x += dx
        b.y += dy
    for f in lay.frames:
        f.box.x += dx
        f.box.y += dy
    for e in lay.edges:
        e.points = [(x + dx, y + dy) for x, y in e.points]
    if lay.zoom is not None:
        _shift(lay.zoom, dx, dy)
    if lay.zoom_frame is not None:
        lay.zoom_frame.box.x += dx
        lay.zoom_frame.box.y += dy
    lay.callout = [[(x + dx, y + dy) for x, y in seg] for seg in lay.callout]


def _attach_zoom(main: Layout, z: Layout, anchor: Box, fig: FigureGraph, st: LayoutStyle) -> None:
    mx0, my0, mx1, my1 = _bbox(main)
    zx0, zy0, zx1, zy1 = _bbox(z)
    pad = st.frame_pad + 2
    head = st.frame_header
    if main.direction == "TB":
        dx = mx1 + st.zoom_gap + pad - zx0
        dy = anchor.cy - (zy0 + zy1) / 2
    else:
        dx = anchor.cx - (zx0 + zx1) / 2
        dy = my1 + st.zoom_gap + pad + head - zy0
    _shift(z, dx, dy)
    zx0, zy0, zx1, zy1 = _bbox(z)
    node = fig.nodes[fig.zoom_of]  # type: ignore[index]
    title = f"{node.label} (one of ×{node.repeat})" if node.repeat > 1 else node.label
    fb = Box("zoom", zx0 - pad, zy0 - pad - head, zx1 - zx0 + 2 * pad, zy1 - zy0 + 2 * pad + head)
    main.zoom = z
    main.zoom_frame = FrameBox("zoom", title, fb)
    if main.direction == "TB":
        main.callout = [
            [(anchor.x + anchor.w, anchor.y), (fb.x, fb.y)],
            [(anchor.x + anchor.w, anchor.y + anchor.h), (fb.x, fb.y + fb.h)],
        ]
    else:
        main.callout = [
            [(anchor.x, anchor.y + anchor.h), (fb.x, fb.y)],
            [(anchor.x + anchor.w, anchor.y + anchor.h), (fb.x + fb.w, fb.y)],
        ]


def _normalize(lay: Layout, st: LayoutStyle) -> None:
    x0, y0, x1, y1 = _bbox(lay)
    _shift(lay, st.margin - x0, st.margin - y0)
    lay.width = round(x1 - x0 + 2 * st.margin, 2)
    lay.height = round(y1 - y0 + 2 * st.margin, 2)

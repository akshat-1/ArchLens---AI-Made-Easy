import { useEffect, useMemo, useState } from "react";
import { Background, Controls, MarkerType, MiniMap, ReactFlow, ReactFlowProvider, useReactFlow, type Edge, type Node } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { buildGraph, collapsibleIds, defaultCollapsed, indexIR, type VisNodeData } from "../graph";
import { CATEGORIES, COLOR_MODES, metricOf } from "../colors";
import { useTheme } from "../theme";
import { useStore } from "../store";
import type { ArchIR } from "../types/ir";
import { edgeTypes, nodeTypes } from "./nodes";
import { GraphContext } from "./graphCtx";

/** Readable initial viewport: fit when possible, otherwise top-anchored at a legible zoom;
 *  when a node is selected (e.g. deep link / diagnostic click) center on it. */
function Fit({ token, focus }: { token: number; focus: string | null }) {
  const rf = useReactFlow();
  useEffect(() => {
    const t = setTimeout(() => {
      const wrap = document.querySelector(".rf-wrap")?.getBoundingClientRect();
      const nodes = rf.getNodes();
      if (!wrap || !nodes.length) return;
      const target = focus ? rf.getInternalNode(focus) : undefined;
      if (target) {
        const { x, y } = target.internals.positionAbsolute;
        const w = target.measured.width ?? 100, h = target.measured.height ?? 40;
        rf.setCenter(x + w / 2, y + h / 2, { zoom: 1, duration: 300 });
        return;
      }
      const b = rf.getNodesBounds(nodes);
      const pad = 24;
      const zoom = Math.max(0.55, Math.min(1.1, (wrap.width - 2 * pad) / b.width, (wrap.height - 2 * pad) / b.height));
      const x = (wrap.width - b.width * zoom) / 2 - b.x * zoom;
      const fitsH = b.height * zoom <= wrap.height - 2 * pad;
      const y = fitsH ? (wrap.height - b.height * zoom) / 2 - b.y * zoom : pad - b.y * zoom;
      rf.setViewport({ x, y, zoom }, { duration: 250 });
    }, 40);
    return () => clearTimeout(t);
  }, [token, rf]); // eslint-disable-line react-hooks/exhaustive-deps
  return null;
}

/** Edit-mode overlay: decorations + interactions layered on the shared canvas. */
export interface EditDeco {
  badEdges: Set<string>; // IR edge ids
  badNodes: Set<string>;
  changed: Map<string, "added" | "modified">;
  pickedEdge: string | null; // visible (aggregated) edge id
  onEdgeClick: (visId: string, irEdges: string[]) => void;
  onDropOnEdge: (visId: string, irEdges: string[], payload: string) => void;
}

function edgeUnder(x: number, y: number): string | null {
  for (const el of document.elementsFromPoint(x, y)) {
    const g = (el as Element).closest?.(".react-flow__edge");
    const id = g?.getAttribute("data-id");
    if (id) return id;
  }
  return null;
}

export function GraphCanvas({ ir, edit }: { ir: ArchIR; edit?: EditDeco }) {
  const themeMode = useTheme((s) => s.resolved);
  const ix = useMemo(() => indexIR(ir), [ir]);
  const defaults = useMemo(() => defaultCollapsed(ix), [ix]);
  const collapsedState = useStore((s) => s.collapsed);
  const collapsed = collapsedState ?? defaults;
  const toggleCollapsed = useStore((s) => s.toggleCollapsed);
  const select = useStore((s) => s.select);
  const selected = useStore((s) => s.selected);
  const wantColor = useStore((s) => s.colorBy);
  const setColorBy = useStore((s) => s.setColorBy);
  const tiersHere = new Set((ir.active_tiers as number[] | undefined) ?? [1]);
  // A mode whose tier is missing in this graph (e.g. the static Edit draft) falls back to layer type.
  const colorBy = (COLOR_MODES.find((m) => m.id === wantColor)?.tier ?? 1) > 1
    && !tiersHere.has(COLOR_MODES.find((m) => m.id === wantColor)!.tier) ? "type" : wantColor;
  const setAll = (mode: "expand" | "collapse") => useStore.setState({ collapsed: mode === "expand" ? new Set() : collapsibleIds(ix) });
  const [direction, setDirection] = useState<"DOWN" | "RIGHT">("DOWN");
  const [graph, setGraph] = useState<{ nodes: Node<VisNodeData>[]; edges: Edge[] } | null>(null);
  const [layoutToken, setLayoutToken] = useState(0);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    buildGraph(ir, ix, collapsed, direction)
      .then((g) => { if (alive) { setGraph(g); setLayoutToken((t) => t + 1); setErr(null); } })
      .catch((e) => alive && setErr(String(e)));
    return () => { alive = false; };
  }, [ir, ix, collapsed, direction]);

  const activeTiers = new Set((ir.active_tiers as number[] | undefined) ?? [1]);
  const range = useMemo<[number, number] | null>(() => {
    const vals = (ir.nodes ?? []).map((n) => metricOf(n, colorBy)).filter((v): v is number => v != null);
    return vals.length ? [Math.min(...vals), Math.max(...vals)] : null;
  }, [ir, colorBy]);

  const [dropEdge, setDropEdge] = useState<string | null>(null);
  const nodes = useMemo(() => graph?.nodes.map((n) => {
    if (!edit) return { ...n, selected: n.id === selected };
    const inner = [...(edit.changed.keys())].filter((c) => c === n.id || c.startsWith(n.id + ".") || c.startsWith(n.id + "@"));
    const change = edit.changed.get(n.id) ?? (n.data.collapsed && inner.length ? "modified" : undefined);
    const bad = edit.badNodes.has(n.id) || (n.data.collapsed && [...edit.badNodes].some((b) => b.startsWith(n.id + ".")));
    return { ...n, selected: n.id === selected, data: { ...n.data, change, bad } };
  }) ?? [], [graph, selected, edit]);
  const edges = useMemo(() => graph?.edges.map((e) => {
    const d = e.data as { skip?: boolean; irEdges?: string[] };
    const bad = !!edit && (d.irEdges ?? []).some((x) => edit.badEdges.has(x));
    const picked = !!edit && edit.pickedEdge === e.id;
    const color = bad ? "var(--error)" : picked || dropEdge === e.id ? "var(--accent)" : d.skip ? "var(--skip)" : "var(--edge)";
    return { ...e, data: { ...d, bad, picked, drop: dropEdge === e.id }, markerEnd: { type: MarkerType.ArrowClosed, width: 14, height: 14, color } };
  }) ?? [], [graph, edit, dropEdge]);
  const irEdgesOf = (visId: string) => ((graph?.edges.find((e) => e.id === visId)?.data as { irEdges?: string[] } | undefined)?.irEdges ?? []);
  const mode = COLOR_MODES.find((m) => m.id === colorBy)!;

  return (
    <GraphContext.Provider value={{ range, toggle: (id) => toggleCollapsed(id, defaults), direction, editing: !!edit, colorBy }}>
      <div className="canvas">
        <div className="toolbar">
          <label className="legend">Color by
            <select className="select" value={colorBy} onChange={(e) => setColorBy(e.target.value as typeof colorBy)}>
              {COLOR_MODES.map((m) => (
                <option key={m.id} value={m.id} disabled={!activeTiers.has(m.tier) && m.tier > 1}>
                  {m.label}{!activeTiers.has(m.tier) && m.tier > 1 ? ` (needs Tier ${m.tier})` : ""}
                </option>
              ))}
            </select>
          </label>
          <div className="seg" style={{ width: 120 }}>
            <button className={direction === "DOWN" ? "active" : ""} onClick={() => setDirection("DOWN")}>↓ TB</button>
            <button className={direction === "RIGHT" ? "active" : ""} onClick={() => setDirection("RIGHT")}>→ LR</button>
          </div>
          <button className="btn" onClick={() => setAll("expand")}>Expand all</button>
          <button className="btn" onClick={() => setAll("collapse")}>Collapse all</button>
          {colorBy === "type" && (
            <span className="legend">{CATEGORIES.map(([k, l]) => <span key={k}><i className="swatch" style={{ background: `var(--c-${k})` }} />{l}</span>)}</span>
          )}
          {colorBy === "health" && (
            <span className="legend">
              <span><i className="swatch" style={{ background: "color-mix(in srgb, var(--error) 30%, var(--panel))" }} />error</span>
              <span><i className="swatch" style={{ background: "color-mix(in srgb, var(--warning) 30%, var(--panel))" }} />warning</span>
              <span><i className="swatch" style={{ background: "color-mix(in srgb, var(--ok) 14%, var(--panel))" }} />clean</span>
            </span>
          )}
          {mode.tier > 1 && mode.id !== "bound" && range && <span className="legend">{range[0].toPrecision(3)} → {range[1].toPrecision(3)}</span>}
          {colorBy === "bound" && (
            <span className="legend">
              <span><i className="swatch" style={{ background: "var(--c-attention)" }} />compute-bound</span>
              <span><i className="swatch" style={{ background: "var(--c-linear)" }} />memory-bound</span>
            </span>
          )}
        </div>
        <div className="rf-wrap"
          onDragOver={edit ? (ev) => {
            if (!ev.dataTransfer.types.includes("application/x-archlens-block")) return;
            ev.preventDefault(); ev.dataTransfer.dropEffect = "copy";
            const id = edgeUnder(ev.clientX, ev.clientY);
            if (id !== dropEdge) setDropEdge(id);
          } : undefined}
          onDragLeave={edit ? () => setDropEdge(null) : undefined}
          onDrop={edit ? (ev) => {
            ev.preventDefault();
            const id = edgeUnder(ev.clientX, ev.clientY);
            setDropEdge(null);
            const payload = ev.dataTransfer.getData("application/x-archlens-block");
            if (id && payload) edit.onDropOnEdge(id, irEdgesOf(id), payload);
          } : undefined}>
        {err && <div className="banner">Layout failed: {err}</div>}
        <ReactFlowProvider>
          <ReactFlow
            colorMode={themeMode}
            nodes={nodes} edges={edges} nodeTypes={nodeTypes} edgeTypes={edgeTypes}
            onNodeClick={(_, n) => select(n.id)}
            onNodeDoubleClick={(_, n) => { if ((n.data as VisNodeData).isGroup || (n.data as VisNodeData).collapsed) toggleCollapsed(n.id, defaults); }}
            onPaneClick={() => select(null)}
            onEdgeClick={edit ? (_, e) => edit.onEdgeClick(e.id, irEdgesOf(e.id)) : undefined}
            minZoom={0.05} maxZoom={2.5} proOptions={{ hideAttribution: true }}
            nodesDraggable={false} nodesConnectable={false} elementsSelectable
          >
            <Fit token={edit ? Math.min(layoutToken, 1) : layoutToken} focus={edit ? null : selected} />
            <Background gap={20} size={1} color="var(--border)" />
            <Controls showInteractive={false} />
            <MiniMap pannable zoomable nodeColor={() => "var(--border-strong)"} maskColor="color-mix(in srgb, var(--bg) 60%, transparent)" />
          </ReactFlow>
        </ReactFlowProvider>
        </div>
      </div>
    </GraphContext.Provider>
  );
}

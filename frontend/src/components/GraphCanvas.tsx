import { useEffect, useMemo, useState } from "react";
import { Background, Controls, MarkerType, MiniMap, ReactFlow, ReactFlowProvider, useReactFlow, type Edge, type Node } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { buildGraph, collapsibleIds, defaultCollapsed, indexIR, type VisNodeData } from "../graph";
import { CATEGORIES, COLOR_MODES, metricOf } from "../colors";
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

export function GraphCanvas({ ir }: { ir: ArchIR }) {
  const ix = useMemo(() => indexIR(ir), [ir]);
  const defaults = useMemo(() => defaultCollapsed(ix), [ix]);
  const collapsedState = useStore((s) => s.collapsed);
  const collapsed = collapsedState ?? defaults;
  const toggleCollapsed = useStore((s) => s.toggleCollapsed);
  const select = useStore((s) => s.select);
  const selected = useStore((s) => s.selected);
  const colorBy = useStore((s) => s.colorBy);
  const setColorBy = useStore((s) => s.setColorBy);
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

  const nodes = useMemo(() => graph?.nodes.map((n) => ({ ...n, selected: n.id === selected })) ?? [], [graph, selected]);
  const edges = useMemo(() => graph?.edges.map((e) => ({ ...e, markerEnd: { type: MarkerType.ArrowClosed, width: 14, height: 14, color: (e.data as { skip?: boolean })?.skip ? "var(--skip)" : "var(--edge)" } })) ?? [], [graph]);
  const mode = COLOR_MODES.find((m) => m.id === colorBy)!;

  return (
    <GraphContext.Provider value={{ range, toggle: (id) => toggleCollapsed(id, defaults), direction }}>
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
          {mode.tier > 1 && range && <span className="legend">{range[0].toPrecision(3)} → {range[1].toPrecision(3)}</span>}
        </div>
        <div className="rf-wrap">
        {err && <div className="banner">Layout failed: {err}</div>}
        <ReactFlowProvider>
          <ReactFlow
            nodes={nodes} edges={edges} nodeTypes={nodeTypes} edgeTypes={edgeTypes}
            onNodeClick={(_, n) => select(n.id)}
            onNodeDoubleClick={(_, n) => { if ((n.data as VisNodeData).isGroup || (n.data as VisNodeData).collapsed) toggleCollapsed(n.id, defaults); }}
            onPaneClick={() => select(null)}
            minZoom={0.05} maxZoom={2.5} proOptions={{ hideAttribution: true }}
            nodesDraggable={false} nodesConnectable={false} elementsSelectable
          >
            <Fit token={layoutToken} focus={selected} />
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

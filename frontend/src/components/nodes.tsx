import { memo } from "react";
import { BaseEdge, EdgeLabelRenderer, Handle, Position, getSmoothStepPath, type EdgeProps, type NodeProps, type Node } from "@xyflow/react";
import type { VisNodeData } from "../graph";
import { nodeFill } from "../colors";
import { useStore } from "../store";
import { useGraphCtx } from "./graphCtx";

type N = Node<VisNodeData>;

function Handles() {
  const dir = useGraphCtx().direction;
  return (
    <>
      <Handle type="target" position={dir === "DOWN" ? Position.Top : Position.Left} />
      <Handle type="source" position={dir === "DOWN" ? Position.Bottom : Position.Right} />
    </>
  );
}

function DiagDot({ d }: { d?: VisNodeData["diag"] }) {
  if (!d) return null;
  const cls = d.errors ? "error" : d.warnings ? "warning" : "info";
  const n = d.errors + d.warnings + d.infos;
  return <span className={`n-dot ${cls}`} title={`${n} diagnostic(s)`} />;
}

const pv = (d: VisNodeData, k: string) => {
  const v = (d.ir.params_spec as Record<string, { value?: unknown }> | undefined)?.[k]?.value;
  return v === null || v === undefined ? "?" : Array.isArray(v) ? v.join("×") : String(v);
};
/** One-line shape summary for well-known layers (falls back to the op type). */
function summary(d: VisNodeData): string {
  const ps = (d.ir.params_spec ?? {}) as Record<string, unknown>;
  const has = (k: string) => k in ps;
  if (has("in_features") || has("out_features")) return `${pv(d, "in_features")}→${pv(d, "out_features")}`;
  if (has("in_channels")) return `${pv(d, "in_channels")}→${pv(d, "out_channels")}${has("kernel_size") ? ` · k${pv(d, "kernel_size")}` : ""}${has("stride") ? ` s${pv(d, "stride")}` : ""}`;
  if (has("embed_dim")) return `d=${pv(d, "embed_dim")} · h=${pv(d, "num_heads")}`;
  if (has("d_model")) return `d=${pv(d, "d_model")} · h=${pv(d, "nhead")}`;
  if (has("normalized_shape")) return `${pv(d, "normalized_shape")}`;
  if (has("num_features")) return `${pv(d, "num_features")}`;
  if (has("num_embeddings")) return `${pv(d, "num_embeddings")}×${pv(d, "embedding_dim")}`;
  if (has("p")) return `p=${pv(d, "p")}`;
  return d.ir.op_type !== d.label ? d.ir.op_type : "";
}

export const LayerNode = memo(function LayerNode({ data, id }: NodeProps<N>) {
  const colorBy = useStore((s) => s.colorBy);
  const { range, toggle } = useGraphCtx();
  const f = nodeFill(data.ir, colorBy, range, data.diag);
  const sub = data.collapsed ? `module · ${data.childCount} inside` : summary(data);
  return (
    <div className={`n-layer${data.repeat > 1 ? " stacked" : ""}`} style={{ background: f.bg, color: f.fg }}
      title={`${id}\n${data.ir.class_ref ?? data.ir.op_type}`}>
      <Handles />
      {data.collapsed && (
        <button className="expand" title="Expand" onClick={(e) => { e.stopPropagation(); toggle(id); }}>+</button>
      )}
      <div className="lbl">{data.label}</div>
      {sub && <div className="sub">{sub}</div>}
      {data.repeat > 1 && <span className="rep">×{data.repeat}</span>}
      <DiagDot d={data.diag} />
    </div>
  );
});

const SYM: Record<string, string> = { Add: "+", Mul: "×", Concat: "C", Sub: "−", Div: "÷" };
export const MergeNode = memo(function MergeNode({ data }: NodeProps<N>) {
  return (
    <div className="n-merge" title={`${data.ir.op_type} (${data.ir.id})`}>
      <Handles />{SYM[data.ir.op_type] ?? "•"}
    </div>
  );
});

export const IoNode = memo(function IoNode({ data }: NodeProps<N>) {
  return (
    <div className={`n-io${data.ir.kind === "param" ? " param" : ""}`} title={data.ir.id}>
      <Handles />{data.label}
    </div>
  );
});

export const GroupNode = memo(function GroupNode({ data, id }: NodeProps<N>) {
  const { toggle } = useGraphCtx();
  return (
    <div className="n-group">
      <Handles />
      <div className="ghead">
        <button title="Collapse" onClick={(e) => { e.stopPropagation(); toggle(id); }}>−</button>
        <span>{id}</span>
        <span style={{ fontWeight: 500 }}>{data.label}</span>
        {data.repeat > 1 && <span className="badge accent">×{data.repeat}</span>}
        <DiagDot d={data.diag} />
      </div>
    </div>
  );
});

export const nodeTypes = { layer: LayerNode, merge: MergeNode, io: IoNode, group: GroupNode };

export function ArchEdge(props: EdgeProps) {
  const { sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, data, markerEnd } = props;
  const [path, lx, ly] = getSmoothStepPath({ sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, borderRadius: 6 });
  const skip = Boolean((data as { skip?: boolean } | undefined)?.skip);
  const shape = (data as { shape?: string } | undefined)?.shape;
  return (
    <>
      <BaseEdge path={path} markerEnd={markerEnd}
        style={{ stroke: skip ? "var(--skip)" : "var(--edge)", strokeWidth: 1.3, strokeDasharray: skip ? "5 3" : undefined }} />
      {shape && (
        <EdgeLabelRenderer>
          <div className="edge-label" style={{ transform: `translate(-50%,-50%) translate(${lx}px,${ly}px)` }}>{shape}</div>
        </EdgeLabelRenderer>
      )}
    </>
  );
}
export const edgeTypes = { arch: ArchEdge };

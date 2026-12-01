// Client-side feature-width inference (mirrors archlens/editor/shape_rules.py) used to auto-fill
// the upstream dimension when a block is dropped onto an edge.
import type { ArchIR, IRNode } from "./types/ir";

type Layout = "last" | "chan";
const PASS = new Set(["Activation", "Dropout", "Identity", "Norm", "BatchNorm", "Add", "Sub", "Mul", "Div"]);

export function pval(n: IRNode, ...keys: string[]): unknown {
  const ps = (n.params_spec ?? {}) as Record<string, { value?: unknown }>;
  for (const k of keys) {
    const v = ps[k]?.value;
    if (v !== undefined && v !== null) return v;
  }
  return undefined;
}

const asInt = (v: unknown): number | null =>
  typeof v === "number" && Number.isInteger(v) ? v : Array.isArray(v) && typeof v[v.length - 1] === "number" ? (v[v.length - 1] as number) : null;

export function outWidth(n: IRNode): [number, Layout] | null {
  const pick = (k: string, l: Layout): [number, Layout] | null => { const v = asInt(pval(n, k)); return v ? [v, l] : null; };
  switch (n.op_type) {
    case "Linear": return pick("out_features", "last");
    case "Conv": case "ConvTranspose": return pick("out_channels", "chan");
    case "Embedding": return pick("embedding_dim", "last");
    case "Attention": return pick("embed_dim", "last");
    case "Norm": return pick("normalized_shape", "last") ?? pick("num_channels", "chan");
    case "BatchNorm": return pick("num_features", "chan");
  }
  return null;
}

/** Width flowing along an IR edge: Tier 2 shape if known, else static propagation upstream. */
export function edgeWidth(ir: ArchIR, edgeId: string, layout: Layout = "last"): number | null {
  const e = (ir.edges ?? []).find((x) => x.id === edgeId);
  if (!e) return null;
  const shape = e.tensor_shape as (number | string)[] | null | undefined;
  if (shape && shape.length) {
    const v = layout === "chan" && shape.length >= 3 ? shape[1] : shape[shape.length - 1];
    if (typeof v === "number") return v;
  }
  const byId = new Map((ir.nodes ?? []).map((n) => [n.id, n]));
  const ins = new Map<string, string[]>();
  for (const x of ir.edges ?? []) ins.set(x.target, [...(ins.get(x.target) ?? []), x.source]);
  let cur: string | undefined = e.source;
  for (let i = 0; i < 16 && cur; i++) {
    const n = byId.get(cur);
    if (!n) return null;
    const w = outWidth(n);
    if (w) return w[0];
    if (!PASS.has(n.op_type)) return null;
    cur = ins.get(cur)?.[0];
  }
  return null;
}

const DIM_KEYS = new Set(["dim", "channels", "normalized_shape", "embed_dim", "num_features", "num_channels",
  "in_features", "out_features", "in_channels", "out_channels", "hidden_size", "d_model"]);

/** Prefill a palette item's params with the upstream width (shape-preserving insert). */
export function autofill(params: Record<string, unknown>, dimIn: string | null | undefined,
  dimOut: string | null | undefined, width: number | null): Record<string, unknown> {
  const out: Record<string, unknown> = { ...params };
  if (width == null) return out;
  for (const [k, v] of Object.entries(out)) {
    if (v !== null) continue;
    if (k === dimIn || k === dimOut || DIM_KEYS.has(k)) out[k] = width;
  }
  return out;
}

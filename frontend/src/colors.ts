import type { IRNode } from "./types/ir";
import type { ColorBy } from "./store";

const CATEGORY: Record<string, string> = {
  Attention: "attention", TransformerLayer: "attention", TransformerStack: "attention", RNN: "attention",
  Linear: "linear", MatMul: "linear", Conv: "conv", ConvTranspose: "conv", Norm: "norm", BatchNorm: "norm",
  Activation: "act", Softmax: "act", Embedding: "embed", Parameter: "embed", Buffer: "embed",
  Pool: "pool", Upsample: "pool", Reshape: "pool", Pad: "pool", Dropout: "reg", Identity: "reg",
};
export const CATEGORIES: [string, string][] = [
  ["attention", "Attention"], ["linear", "Linear"], ["conv", "Conv"], ["norm", "Norm"], ["act", "Activation"],
  ["embed", "Embedding"], ["pool", "Pool/Reshape"], ["block", "Module"],
];
export const category = (op: string) => CATEGORY[op] ?? "block";

export const COLOR_MODES: { id: ColorBy; label: string; tier: number }[] = [
  { id: "type", label: "Layer type", tier: 1 },
  { id: "health", label: "Health (lints)", tier: 1 },
  { id: "flops", label: "FLOPs", tier: 2 },
  { id: "params", label: "Parameters", tier: 2 },
  { id: "act_mem", label: "Activation memory", tier: 2 },
  { id: "bound", label: "Roofline bound", tier: 2 },
  { id: "weight_norm", label: "Weight norm", tier: 3 },
  { id: "spectral", label: "Spectral norm", tier: 3 },
  { id: "drift", label: "Checkpoint drift", tier: 3 },
  { id: "latency", label: "Measured latency", tier: 4 },
  { id: "vram", label: "Activation memory (measured)", tier: 4 },
  { id: "grad", label: "Gradient flow", tier: 4 },
  { id: "dead", label: "Dead activations", tier: 4 },
  { id: "amp", label: "Mixed-precision drift", tier: 4 },
  { id: "quant", label: "INT8 sensitivity", tier: 4 },
];

function heat(t: number): string {
  // perceptually ordered light->dark (viridis-like endpoints, readable with dark text at low end)
  const stops = [[253, 231, 37], [94, 201, 98], [33, 145, 140], [59, 82, 139], [68, 1, 84]];
  const x = Math.min(0.999, Math.max(0, t)) * (stops.length - 1);
  const i = Math.floor(x), f = x - i;
  const c = stops[i].map((v, k) => Math.round(v + (stops[i + 1][k] - v) * f));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

export function metricOf(n: IRNode, mode: ColorBy): number | null {
  const t2 = n.tier2_metrics, t3 = n.tier3_weights, t4 = n.tier4_profile;
  const rep = (n.repeat_count as number | undefined) ?? 1;
  switch (mode) {
    case "flops": return t2?.flops != null ? (t2.flops as number) * rep : null;
    case "params": return t2?.param_count != null ? (t2.param_count as number) * rep : null;
    case "act_mem": return t2?.activation_bytes_fp16 != null ? (t2.activation_bytes_fp16 as number) * rep : null;
    case "weight_norm": return (t3?.l2_norm as number | null | undefined) ?? null;
    case "drift": return (t3?.checkpoint_drift_rel as number | null | undefined) ?? null;
    case "latency": return t4?.fwd_ms != null ? (t4.fwd_ms as number) * rep : null;  // time spent in all instances
    case "vram": return t4?.peak_vram_bytes != null ? (t4.peak_vram_bytes as number) * rep : null;
    case "spectral": return (t3?.spectral_norm as number | null | undefined) ?? null;
    case "dead": return (t4?.dead_activation_pct as number | null | undefined) ?? null;
    case "quant": return (t4?.quant_int8_mse as number | null | undefined) ?? null;
    case "amp": return t4?.fp16_cosine_vs_fp32 != null ? 1 - (t4.fp16_cosine_vs_fp32 as number) : null;
    case "grad": return (t4?.grad_l2_norm as number | null | undefined) ?? null;
    default: return null;
  }
}

export function nodeFill(n: IRNode, mode: ColorBy, range: [number, number] | null,
  diag?: { errors: number; warnings: number }): { bg: string; fg?: string } {
  if (mode === "type") return { bg: `var(--c-${category(n.op_type)})` };
  if (mode === "health") {
    const t3 = n.tier3_weights;
    if ((t3?.nan_count as number) || (t3?.inf_count as number)) return { bg: "color-mix(in srgb, var(--error) 45%, var(--panel))" };
    if (diag?.errors) return { bg: "color-mix(in srgb, var(--error) 30%, var(--panel))" };
    if (diag?.warnings) return { bg: "color-mix(in srgb, var(--warning) 30%, var(--panel))" };
    return { bg: "color-mix(in srgb, var(--ok) 14%, var(--panel))" };
  }
  if (mode === "bound") {
    const b = n.tier2_metrics?.bound as string | null | undefined;
    return { bg: b === "compute" ? "var(--c-attention)" : b === "memory" ? "var(--c-linear)" : "var(--panel-2)" };
  }
  const v = metricOf(n, mode);
  if (v == null || !range) return { bg: "var(--panel-2)" };
  const t = range[1] > range[0] ? (v - range[0]) / (range[1] - range[0]) : 0.5;
  return { bg: heat(t), fg: t > 0.55 ? "#fff" : "#111" };
}

import type { ArchIR } from "./types/generated";
import type { VerificationReport } from "./types/ir";

export interface ProjectRef { id: string; name: string; tier?: number | null; root?: string; entry?: string | null }
export interface FsEntry { name: string; kind: "dir" | "py"; package?: boolean; size?: number }
export interface FsListing { path: string; parent: string | null; home: string; entries: FsEntry[]; truncated: boolean }
export interface ClassChoice { name: string; line: number; is_module: boolean; bases: string[]; lines: number; doc: string }
export interface ModelFile { file: string; root: string; rel: string; classes: ClassChoice[]; suggested: string | null }
export interface OpenReq { path: string; root?: string | null; class_name?: string | null; tier?: "auto" | "1" | "2" }
export interface Meta { version: string; read_only: boolean; projects: ProjectRef[]; frontend_built: boolean }
export interface SourceSlice { file: string; start: number; end: number; line: number; lines: string[] }
export interface GitInfo {
  is_repo: boolean; branch?: string; status?: string[];
  log?: { hash: string; date: string; subject: string }[]; diff?: string; diff_truncated?: boolean;
}
export interface Overrides { version: number; labels: Record<string, string>; hidden: string[]; settings: Record<string, unknown> }
export interface ExportReq {
  level: "macro" | "module" | "op"; theme: "neurips_pastel" | "okabe_ito" | "grayscale";
  font: "sans" | "serif"; direction: "TB" | "LR"; show_clutter: boolean; show_shapes: boolean;
  zoom: string | null; format: "svg" | "pdf" | "png" | "tex"; dpi?: number;
}

/** Client mirror of archlens.ir.patch_schema operations (validated server-side by Pydantic). */
export type EditOp =
  | { op: "UPDATE_PARAM"; node_id: string; param: string; value: unknown; scope?: "config_global" | "detach_literal" | "literal" }
  | { op: "INSERT_BLOCK_ON_EDGE"; edge_id: string; block_type: string; attr_name?: string | null; params?: Record<string, unknown>; wrap_residual?: boolean }
  | { op: "DELETE_BLOCK"; node_id: string; rewire_bypass?: boolean }
  | { op: "REORDER_CONTAINER"; container_node_id: string; child_order: string[] };
export interface PatchReq { base_repo_hash: string; operations: EditOp[]; run_empirical_benchmark?: boolean }
export interface ShapeIssue { edge_id: string | null; node_id: string; message: string; param: string | null; expected: number | null; received: number | null }
export interface VerifyResponse {
  report: VerificationReport; ir: ArchIR | null; shape_issues: ShapeIssue[]; notes: string[];
  shape_tier: number; timings_ms: Record<string, number>;
}
export interface ApplyResponse { applied: boolean; history_id?: string; report: VerificationReport; ir: ArchIR | null }
export interface PaletteItem {
  type: string; label: string; params: Record<string, unknown>; dim_in?: string | null; dim_out?: string | null;
  layout?: string; hint?: string; routing?: string; disabled?: boolean;
}
export interface Palette { primitives: PaletteItem[]; templates: PaletteItem[]; routing: PaletteItem[]; repo: PaletteItem[] }
export interface HistoryEntry { id: string; created: number; summary: string; files: string[]; reverted: boolean }

async function j<T>(r: Response): Promise<T> {
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try { msg = (await r.json()).detail ?? msg; } catch { /* not json */ }
    throw new Error(msg);
  }
  return r.json() as Promise<T>;
}

const p = (pid: string) => `/api/projects/${encodeURIComponent(pid)}`;

export const api = {
  meta: () => fetch("/api/meta").then(j<Meta>),
  browse: (path?: string) => fetch(`/api/fs/browse${path ? `?path=${encodeURIComponent(path)}` : ""}`).then(j<FsListing>),
  modelFile: (path: string, root?: string) =>
    fetch(`/api/fs/model-file?${new URLSearchParams({ path, ...(root ? { root } : {}) })}`).then(j<ModelFile>),
  openProject: (req: OpenReq) =>
    fetch("/api/projects", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(req) })
      .then(j<{ id: string; name: string; existing: boolean }>),
  ir: (pid: string) => fetch(`${p(pid)}/ir`).then(j<ArchIR>),
  reanalyze: (pid: string) => fetch(`${p(pid)}/reanalyze`, { method: "POST" }).then(j<ArchIR>),
  source: (pid: string, file: string, line: number) =>
    fetch(`${p(pid)}/source?file=${encodeURIComponent(file)}&line=${line}`).then(j<SourceSlice>),
  git: (pid: string) => fetch(`${p(pid)}/git`).then(j<GitInfo>),
  overrides: (pid: string) => fetch(`${p(pid)}/layout-overrides`).then(j<Overrides>),
  saveOverrides: (pid: string, ov: Overrides) =>
    fetch(`${p(pid)}/layout-overrides`, {
      method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(ov),
    }).then(j<Overrides>),
  palette: (pid: string) => fetch(`${p(pid)}/edit/palette`).then(j<Palette>),
  verify: (pid: string, patch: PatchReq, quick: boolean) =>
    fetch(`${p(pid)}/edit/verify?quick=${quick}`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(patch),
    }).then(j<VerifyResponse>),
  apply: async (pid: string, patch: PatchReq): Promise<ApplyResponse> => {
    const r = await fetch(`${p(pid)}/edit/apply`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(patch),
    });
    if (r.status === 422) {
      const body = await r.json();
      if (body.report) return body as ApplyResponse;
      throw new Error(body.detail ?? "edit rejected");
    }
    return j<ApplyResponse>(r);
  },
  revert: (pid: string) => fetch(`${p(pid)}/edit/revert`, { method: "POST" }).then(j<{ reverted: string; files: string[]; ir: ArchIR }>),
  history: (pid: string) => fetch(`${p(pid)}/edit/history`).then(j<HistoryEntry[]>),
  roofline: (pid: string, hardware?: string, batch?: number) =>
    fetch(`${p(pid)}/roofline?${new URLSearchParams({ ...(hardware ? { hardware } : {}), ...(batch ? { batch: String(batch) } : {}) })}`)
      .then(j<Roofline>),
  export: async (pid: string, req: ExportReq): Promise<Blob> => {
    const r = await fetch(`${p(pid)}/export`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(req),
    });
    if (!r.ok) {
      let msg = `${r.status}`;
      try { msg = (await r.json()).detail ?? msg; } catch { /* binary */ }
      throw new Error(msg);
    }
    return r.blob();
  },
};

export function download(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export interface RoofBlock { id: string; label: string; op_type: string; instances: number; flops: number; bytes: number; intensity: number; bound: string; est_us: number }
export interface Roofline {
  hardware: { key: string; name: string; half_tflops: number; fp32_tflops: number; bandwidth_gbs: number; memory_gb: number };
  hardware_options: Record<string, string>; precision: string; batch: number; traced_batch: number;
  ridge_flops_per_byte: number; blocks: RoofBlock[]; est_forward_ms: number; activation_bytes_total: number;
  checkpointing: { id: string; label: string; instances: number; activation_bytes: number; saved_bytes: number; recompute_flops: number }[];
}

import type { ArchIR } from "./types/generated";
import type { VerificationReport } from "./types/ir";

export interface BundleInfo {
  file: string; repo: string; archlens_version: string; tiers: number[]; torch_version?: string | null; framework_version?: string | null;
  device?: { label: string; name: string } | null; weights_file?: string | null; model?: { class: string; total_params: number | null } | null;
}
export interface ProjectRef { id: string; name: string; tier?: number | null; root?: string | null; entry?: string | null; bundle?: BundleInfo | null }
export type FrameworkId = "pytorch" | "tensorflow" | "jax";
export type InputKind = "image" | "seq" | "tokens" | "vec" | "nodes";
export interface ScratchLayer { id: string; type: string; params: Record<string, unknown>; residual?: boolean; repeat?: number; name?: string | null }
export interface ScratchSpec {
  format?: "archlens-scratch"; version?: number; name: string; framework: FrameworkId;
  input: { kind: InputKind; dims: number[]; vocab_size?: number | null }; layers: ScratchLayer[];
}
export interface ScratchParam { name: string; kind: "int" | "float" | "bool" | "choice"; default: unknown; choices: string[]; min: number | null; help: string }
export interface ScratchBlock { type: string; label: string; group: string; help: string; accepts: InputKind[]; params: ScratchParam[] }
export interface ScratchCatalog {
  frameworks: { id: FrameworkId; label: string; note: string; analyzable: boolean; file: string }[];
  kinds: { id: InputKind; label: string }[]; blocks: ScratchBlock[];
  starters: { id: string; label: string; help: string; input: ScratchSpec["input"] }[];
}
export interface ScratchLayerReport { id: string; type: string; label: string; out: string | null; out_kind: InputKind | null; params: number | null; error: string | null; attr: string }
export interface ScratchReport {
  ok: boolean; errors: string[]; input: string; output: string | null; total_params: number | null;
  params_note: string | null; layers: ScratchLayerReport[]; code: string | null; file: string;
}
export interface ScratchSaved { folder: string; files: string[]; entry: string; analyzable: boolean; project?: string }

export interface FsEntry { name: string; kind: "dir" | "py" | "file"; package?: boolean; size?: number }
export type JobStatus = "queued" | "running" | "done" | "failed" | "cancelled";
export interface Job {
  id: string; project: string; kind: "weights" | "profile"; title: string; params: Record<string, unknown>;
  status: JobStatus; pct: number; msg: string; created: number; started: number | null; finished: number | null;
  pid: number | null; cached: boolean; error: string | null; summary: Record<string, unknown>; duration_s: number | null;
}
export interface JobEvent { event: "progress" | "log" | "status" | "done"; seq: number; t: number; pct?: number; msg?: string; status?: JobStatus; error?: string | null }
export interface RemapEntry { ckpt_key: string | null; model_key: string | null; status: "exact" | "prefix_drift" | "shape_mismatch" | "missing" | "orphan"; ckpt_shape: number[] | null; model_shape: number[] | null; fix: string | null }
export interface TensorStat {
  shape: number[]; dtype?: string; numel?: number; nan?: number; inf?: number; zero?: number; sparsity_pct?: number; l2?: number;
  outlier_ratio?: number | null; dead_units?: number; dead_unit_pct?: number; dead_idx?: number[]; spectral_norm?: number;
  condition_number?: number | null; effective_rank_ratio?: number; esd_alpha?: number | null; drift_rel?: number | null; cosine?: number | null; error?: string;
}
export interface WeightsResult {
  summary: Record<string, unknown>; path: string; format: string; lite: boolean; device?: { label: string } | null;
  remap: { transform: Record<string, string>; counts: Record<string, number>; code: string; source: string; entries: RemapEntry[] };
  tensors: Record<string, TensorStat>; before?: { path: string; only_before: string[]; only_after: string[] } | null;
}
export interface ProfileResult { summary: Record<string, unknown>; payload: { device: { label: string; name: string; kind: string }; params: number; batch: number | null; tasks: Record<string, any> } }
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
export const keepListUrl = (pid: string, fmt: "json" | "yaml") => `/api/projects/${encodeURIComponent(pid)}/quant-keep-list?fmt=${fmt}`;
export interface ShapeIssue { edge_id: string | null; node_id: string; message: string; param: string | null; expected: number | null; received: number | null }
export interface VerifyResponse {
  report: VerificationReport; ir: ArchIR | null; shape_issues: ShapeIssue[]; notes: string[];
  shape_tier: number; timings_ms: Record<string, number>;
}
export interface ApplyResponse { applied: boolean; history_id?: string; report: VerificationReport; ir: ArchIR | null }
export interface PaletteItem {
  type: string; label: string; group?: string; params: Record<string, unknown>; dim_in?: string | null; dim_out?: string | null;
  expects?: { rank: number; desc: string } | null;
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
  scratchCatalog: (framework: FrameworkId) => fetch(`/api/scratch/catalog?framework=${framework}`).then(j<ScratchCatalog>),
  scratchStarter: (starter: string, name: string, framework: FrameworkId) =>
    fetch("/api/scratch/starter", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ starter, name, framework }) }).then(j<ScratchSpec>),
  scratchCheck: (spec: ScratchSpec, signal?: AbortSignal) =>
    fetch("/api/scratch/check", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(spec), signal })
      .then(j<ScratchReport>),
  scratchDefaultFolder: (name: string) => fetch(`/api/scratch/default-folder?name=${encodeURIComponent(name)}`).then(j<{ folder: string }>),
  scratchSave: (spec: ScratchSpec, folder: string, overwrite: boolean, open: boolean) =>
    fetch("/api/scratch/save", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ spec, folder, overwrite, open }) }).then(j<ScratchSaved>),
  scratchLoad: (path: string) =>
    fetch("/api/scratch/load", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ path }) })
      .then(j<ScratchSpec>),
  browse: (path?: string, kind: "py" | "weights" = "py") =>
    fetch(`/api/fs/browse?${new URLSearchParams({ ...(path ? { path } : {}), kind })}`).then(j<FsListing>),
  submitJob: (pid: string, kind: "weights" | "profile", params: Record<string, unknown>) =>
    fetch(`${p(pid)}/jobs`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ kind, params }) }).then(j<Job>),
  jobs: (pid?: string) => fetch(`/api/jobs${pid ? `?project=${encodeURIComponent(pid)}` : ""}`).then(j<Job[]>),
  job: (id: string) => fetch(`/api/jobs/${id}`).then(j<Job>),
  cancelJob: (id: string) => fetch(`/api/jobs/${id}/cancel`, { method: "POST" }).then(j<{ cancelled: boolean; job: Job }>),
  weightsResult: (pid: string) => fetch(`${p(pid)}/results/weights`).then(j<WeightsResult | null>),
  profileResult: (pid: string) => fetch(`${p(pid)}/results/profile`).then(j<ProfileResult | null>),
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

import type { ArchIR } from "./types/generated";

export interface ProjectRef { id: string; name: string }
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

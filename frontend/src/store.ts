import { create } from "zustand";
import type { ArchIR } from "./types/ir";
import { api, type Meta } from "./api";

export type Tab = "inspect" | "paper" | "edit";
export type SideTab = "node" | "recipe" | "diagnostics" | "git" | "roofline";
export type ColorBy = "type" | "health" | "flops" | "params" | "act_mem" | "bound" | "latency" | "vram" | "weight_norm" | "grad" | "drift";

interface State {
  meta: Meta | null;
  project: string | null;
  ir: ArchIR | null;
  loading: boolean;
  error: string | null;
  tab: Tab;
  sideTab: SideTab;
  selected: string | null;
  collapsed: Set<string> | null; // null = use default collapse policy
  colorBy: ColorBy;
  sourceRequest: { file: string; line: number } | null;
  init: () => Promise<void>;
  setProject: (pid: string) => Promise<void>;
  reanalyze: () => Promise<void>;
  setTab: (t: Tab) => void;
  setSideTab: (t: SideTab) => void;
  select: (id: string | null) => void;
  toggleCollapsed: (id: string, defaults: Set<string>) => void;
  setColorBy: (c: ColorBy) => void;
  openSource: (file: string, line: number) => void;
}

function readHash(): { tab?: Tab; project?: string; sel?: string } {
  const h = new URLSearchParams(window.location.hash.slice(1));
  const tab = h.get("tab") as Tab | null;
  return { tab: tab ?? undefined, project: h.get("p") ?? undefined, sel: h.get("sel") ?? undefined };
}
function writeHash(tab: Tab, project: string | null, sel: string | null = null) {
  const h = new URLSearchParams();
  h.set("tab", tab);
  if (project) h.set("p", project);
  if (sel) h.set("sel", sel);
  history.replaceState(null, "", `#${h.toString()}`);
}

export const useStore = create<State>((set, get) => ({
  meta: null, project: null, ir: null, loading: false, error: null,
  tab: readHash().tab ?? "inspect", sideTab: "node", selected: null, collapsed: null,
  colorBy: "type", sourceRequest: null,
  init: async () => {
    try {
      const meta = await api.meta();
      set({ meta });
      const want = readHash().project;
      const pid = meta.projects.find((p) => p.id === want)?.id ?? meta.projects[0]?.id;
      if (pid) await get().setProject(pid);
    } catch (e) {
      set({ error: String(e) });
    }
  },
  setProject: async (pid) => {
    set({ project: pid, loading: true, error: null, selected: null, collapsed: null, sourceRequest: null });
    try {
      const ir = await api.ir(pid);
      const sel = readHash().sel;
      const keep = sel && (ir.nodes ?? []).some((n) => n.id === sel) ? sel : null;
      set({ ir, loading: false, selected: keep });
      if (keep) writeHash(get().tab, pid, keep);
    } catch (e) {
      set({ error: String(e), loading: false });
    }
  },
  reanalyze: async () => {
    const pid = get().project;
    if (!pid) return;
    set({ loading: true });
    try {
      set({ ir: await api.reanalyze(pid), loading: false });
    } catch (e) {
      set({ error: String(e), loading: false });
    }
  },
  setTab: (tab) => { set({ tab }); writeHash(tab, get().project, get().selected); },
  setSideTab: (sideTab) => set({ sideTab }),
  select: (selected) => { set({ selected, sideTab: selected ? "node" : get().sideTab }); writeHash(get().tab, get().project, selected); },
  toggleCollapsed: (id, defaults) => {
    const cur = new Set(get().collapsed ?? defaults);
    if (cur.has(id)) cur.delete(id); else cur.add(id);
    set({ collapsed: cur });
  },
  setColorBy: (colorBy) => set({ colorBy }),
  openSource: (file, line) => set({ sourceRequest: { file, line } }),
}));

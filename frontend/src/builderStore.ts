// Start-from-scratch builder: the design (framework-neutral), live check, undo/redo, draft autosave.
import { create } from "zustand";
import { api, type FrameworkId, type ScratchCatalog, type ScratchLayer, type ScratchReport, type ScratchSpec } from "./api";

const DRAFT = "archlens.builder.draft";

interface BuilderState {
  spec: ScratchSpec | null;
  report: ScratchReport | null;
  catalog: ScratchCatalog | null;
  selected: string | null; // layer id, or "input"
  past: ScratchSpec[];
  future: ScratchSpec[];
  checking: boolean;
  error: string | null;
  start: (spec: ScratchSpec) => Promise<void>;
  change: (fn: (s: ScratchSpec) => ScratchSpec, select?: string | null) => void;
  undo: () => void;
  redo: () => void;
  select: (id: string | null) => void;
  addBlock: (type: string, at?: number) => void;
  updateLayer: (id: string, patch: Partial<ScratchLayer>) => void;
  setParam: (id: string, name: string, value: unknown) => void;
  move: (id: string, to: number) => void;
  remove: (id: string) => void;
  duplicate: (id: string) => void;
  setFramework: (fw: FrameworkId) => Promise<void>;
  restoreDraft: () => boolean;
  clear: () => void;
}

let timer: ReturnType<typeof setTimeout> | undefined;
let inflight: AbortController | undefined;
const newId = () => `l${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`;

function persist(spec: ScratchSpec | null) {
  try {
    if (spec) localStorage.setItem(DRAFT, JSON.stringify(spec));
    else localStorage.removeItem(DRAFT);
  } catch { /* drafts just won't survive a reload */ }
}

export const useBuilder = create<BuilderState>((set, get) => {
  const runCheck = () => {
    clearTimeout(timer);
    timer = setTimeout(async () => {
      const spec = get().spec;
      if (!spec) return;
      inflight?.abort();
      inflight = new AbortController();
      set({ checking: true });
      try {
        const report = await api.scratchCheck(spec, inflight.signal);
        if (get().spec === spec) set({ report, checking: false, error: null });
      } catch (e) {
        if ((e as Error).name !== "AbortError") set({ checking: false, error: e instanceof Error ? e.message : String(e) });
      }
    }, 150);
  };

  return {
    spec: null, report: null, catalog: null, selected: null, past: [], future: [], checking: false, error: null,
    start: async (spec) => {
      set({ spec, past: [], future: [], selected: spec.layers[0]?.id ?? "input", report: null });
      persist(spec);
      set({ catalog: await api.scratchCatalog(spec.framework) });
      runCheck();
    },
    change: (fn, select) => {
      const cur = get().spec;
      if (!cur) return;
      const next = fn(structuredClone(cur));
      set({ spec: next, past: [...get().past.slice(-99), cur], future: [], ...(select !== undefined ? { selected: select } : {}) });
      persist(next);
      runCheck();
    },
    undo: () => {
      const { past, spec, future } = get();
      if (!past.length || !spec) return;
      const prev = past[past.length - 1];
      set({ spec: prev, past: past.slice(0, -1), future: [spec, ...future] });
      persist(prev);
      runCheck();
    },
    redo: () => {
      const { past, spec, future } = get();
      if (!future.length || !spec) return;
      set({ spec: future[0], past: [...past, spec], future: future.slice(1) });
      persist(future[0]);
      runCheck();
    },
    select: (selected) => set({ selected }),
    addBlock: (type, at) => {
      const block = get().catalog?.blocks.find((b) => b.type === type);
      if (!block) return;
      const params = Object.fromEntries(block.params.map((p) => [p.name, p.default]));
      const id = newId();
      get().change((s) => {
        const sel = s.layers.findIndex((l) => l.id === get().selected);
        const pos = at ?? (sel >= 0 ? sel + 1 : get().selected === "input" ? 0 : s.layers.length);
        s.layers.splice(pos, 0, { id, type, params, residual: false, repeat: 1 });
        return s;
      }, id);
    },
    updateLayer: (id, patch) => get().change((s) => {
      const l = s.layers.find((x) => x.id === id);
      if (l) Object.assign(l, patch);
      return s;
    }),
    setParam: (id, name, value) => get().change((s) => {
      const l = s.layers.find((x) => x.id === id);
      if (l) l.params = { ...l.params, [name]: value };
      return s;
    }),
    move: (id, to) => get().change((s) => {
      const from = s.layers.findIndex((l) => l.id === id);
      if (from < 0) return s;
      const [l] = s.layers.splice(from, 1);
      s.layers.splice(Math.max(0, Math.min(to > from ? to - 1 : to, s.layers.length)), 0, l);
      return s;
    }),
    remove: (id) => {
      const layers = get().spec?.layers ?? [];
      const i = layers.findIndex((l) => l.id === id);
      const next = layers[i + 1]?.id ?? layers[i - 1]?.id ?? "input";
      get().change((s) => ({ ...s, layers: s.layers.filter((l) => l.id !== id) }), next);
    },
    duplicate: (id) => {
      const nid = newId();
      get().change((s) => {
        const i = s.layers.findIndex((l) => l.id === id);
        if (i >= 0) s.layers.splice(i + 1, 0, { ...structuredClone(s.layers[i]), id: nid, name: null });
        return s;
      }, nid);
    },
    setFramework: async (fw) => {
      get().change((s) => ({ ...s, framework: fw }));
      set({ catalog: await api.scratchCatalog(fw) });
    },
    restoreDraft: () => {
      try {
        const raw = localStorage.getItem(DRAFT);
        if (!raw) return false;
        void get().start(JSON.parse(raw) as ScratchSpec);
        return true;
      } catch {
        return false;
      }
    },
    clear: () => { persist(null); set({ spec: null, report: null, past: [], future: [], selected: null }); },
  };
});

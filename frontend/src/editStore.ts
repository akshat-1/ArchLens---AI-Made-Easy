// Edit-mode draft state: an ordered list of declarative operations (never Python), with undo/redo.
// Every change re-runs a quick server verification on a shadow copy; the canvas shows the
// re-analyzed draft graph that comes back.
import { create } from "zustand";
import { api, type EditOp, type HistoryEntry, type PaletteItem, type VerifyResponse } from "./api";
import type { ArchIR } from "./types/ir";
import { useStore } from "./store";

export interface PendingInsert { item: PaletteItem; visEdge: string; irEdges: string[]; residual: boolean }
export interface PendingScope { nodeId: string; param: string; value: unknown; configKey: string; ref: string; shared: number }

interface EditState {
  pid: string | null;
  base: ArchIR | null;
  ops: EditOp[];
  redoStack: EditOp[];
  draft: VerifyResponse | null;
  lastGood: ArchIR | null;
  verifying: boolean;
  error: string | null;
  seq: number;
  picked: { vis: string; ir: string[] } | null;
  pendingInsert: PendingInsert | null;
  pendingScope: PendingScope | null;
  modal: VerifyResponse | null;
  modalBusy: boolean;
  toast: string | null;
  history: HistoryEntry[];
  residualArmed: boolean;
  begin: (pid: string, ir: ArchIR) => void;
  push: (...ops: EditOp[]) => void;
  undo: () => void;
  redo: () => void;
  discard: () => void;
  refresh: () => void;
  pick: (p: { vis: string; ir: string[] } | null) => void;
  set: (s: Partial<EditState>) => void;
  openDiff: (bench?: boolean) => Promise<void>;
  bench: boolean;
  apply: () => Promise<void>;
  revertLast: () => Promise<void>;
  loadHistory: () => Promise<void>;
}

let timer: ReturnType<typeof setTimeout> | undefined;

export const useEdit = create<EditState>((set, get) => ({
  pid: null, base: null, ops: [], redoStack: [], draft: null, lastGood: null, verifying: false, error: null,
  seq: 0, picked: null, pendingInsert: null, pendingScope: null, modal: null, modalBusy: false, toast: null,
  history: [], residualArmed: false, bench: false,

  begin: (pid, ir) => {
    const s = get();
    if (s.pid === pid && s.base?.repo_hash === ir.repo_hash) return;
    set({ pid, base: ir, ops: [], redoStack: [], draft: null, lastGood: ir, error: null, picked: null, modal: null });
    get().loadHistory();
  },
  push: (...ops) => { set({ ops: [...get().ops, ...ops], redoStack: [], picked: null }); get().refresh(); },
  undo: () => {
    const { ops, redoStack } = get();
    if (!ops.length) return;
    set({ ops: ops.slice(0, -1), redoStack: [...redoStack, ops[ops.length - 1]] });
    get().refresh();
  },
  redo: () => {
    const { ops, redoStack } = get();
    if (!redoStack.length) return;
    set({ ops: [...ops, redoStack[redoStack.length - 1]], redoStack: redoStack.slice(0, -1) });
    get().refresh();
  },
  discard: () => { set({ ops: [], redoStack: [], draft: null, lastGood: get().base, error: null }); },
  refresh: () => {
    clearTimeout(timer);
    const { ops, base, pid } = get();
    if (!pid || !base) return;
    if (!ops.length) { set({ draft: null, lastGood: base, error: null, verifying: false }); return; }
    const seq = get().seq + 1;
    set({ seq, verifying: true });
    timer = setTimeout(async () => {
      try {
        const res = await api.verify(pid, { base_repo_hash: base.repo_hash, operations: ops }, true);
        if (get().seq !== seq) return;
        set({ draft: res, verifying: false, error: null, lastGood: res.ir ?? get().lastGood });
      } catch (e) {
        if (get().seq === seq) set({ verifying: false, error: String(e) });
      }
    }, 220);
  },
  pick: (picked) => set({ picked }),
  set: (s) => set(s),
  openDiff: async (bench = false) => {
    const { ops, base, pid } = get();
    if (!pid || !base || !ops.length) return;
    set({ modalBusy: true, modal: null, bench });
    try {
      const res = await api.verify(pid, { base_repo_hash: base.repo_hash, operations: ops, run_empirical_benchmark: bench }, false);
      set({ modal: res, modalBusy: false });
    } catch (e) {
      set({ modalBusy: false, error: String(e) });
    }
  },
  apply: async () => {
    const { ops, base, pid } = get();
    if (!pid || !base) return;
    set({ modalBusy: true });
    try {
      const res = await api.apply(pid, { base_repo_hash: base.repo_hash, operations: ops, run_empirical_benchmark: get().bench });
      if (!res.applied || !res.ir) {
        set({ modalBusy: false, modal: { ...(get().modal as VerifyResponse), report: res.report } });
        return;
      }
      useStore.setState({ ir: res.ir });
      const files = res.report.diffs?.length ?? 0;
      set({ modal: null, modalBusy: false, pid: null, toast: `Saved: ${files} file(s) written atomically. Snapshot ${res.history_id}.` });
      get().begin(pid, res.ir);
    } catch (e) {
      set({ modalBusy: false, error: String(e) });
    }
  },
  revertLast: async () => {
    const { pid } = get();
    if (!pid) return;
    try {
      const res = await api.revert(pid);
      useStore.setState({ ir: res.ir });
      set({ pid: null, toast: `Reverted ${res.files.join(", ")} to the exact pre-edit bytes.` });
      get().begin(pid, res.ir);
    } catch (e) {
      set({ error: String(e) });
    }
  },
  loadHistory: async () => {
    const pid = get().pid;
    if (!pid) return;
    try { set({ history: await api.history(pid) }); } catch { /* read-only or no history */ }
  },
}));

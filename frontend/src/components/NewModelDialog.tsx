// "New model…": start a design from scratch (or a starter) in PyTorch, TensorFlow or JAX.
import { useEffect, useState } from "react";
import { api, type FrameworkId, type InputKind, type ScratchCatalog, type ScratchSpec } from "../api";
import { useBuilder } from "../builderStore";
import { useStore } from "../store";

const DIM_LABELS: Record<InputKind, string[]> = {
  image: ["channels", "height", "width"], seq: ["length T", "features D"], tokens: ["length T"],
  vec: ["features D"], nodes: ["nodes N", "features D"],
};
const DIM_DEFAULT: Record<InputKind, number[]> = { image: [3, 32, 32], seq: [50, 16], tokens: [128], vec: [784], nodes: [100, 32] };

export function NewModelDialog({ onClose }: { onClose: () => void }) {
  const setTab = useStore((s) => s.setTab);
  const start = useBuilder((s) => s.start);
  const [cat, setCat] = useState<ScratchCatalog | null>(null);
  const [name, setName] = useState("MyModel");
  const [fw, setFw] = useState<FrameworkId>("pytorch");
  const [starter, setStarter] = useState("blank");
  const [kind, setKind] = useState<InputKind>("image");
  const [dims, setDims] = useState<number[]>(DIM_DEFAULT.image);
  const [vocab, setVocab] = useState(10000);
  const [loadPath, setLoadPath] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => { api.scratchCatalog("pytorch").then(setCat).catch((e) => setErr(String(e))); }, []);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") onClose(); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const pickStarter = (id: string) => {
    setStarter(id);
    const s = cat?.starters.find((x) => x.id === id);
    if (s && id !== "blank") {
      setKind(s.input.kind);
      setDims(s.input.dims);
      if (s.input.vocab_size) setVocab(s.input.vocab_size);
    }
  };
  const pickKind = (k: InputKind) => { setKind(k); setDims(DIM_DEFAULT[k]); setStarter("blank"); };

  const create = async () => {
    setBusy(true);
    setErr(null);
    try {
      const spec: ScratchSpec = await api.scratchStarter(starter, name, fw);
      if (starter === "blank") spec.input = { kind, dims, vocab_size: kind === "tokens" ? vocab : null };
      else spec.input = { ...spec.input, dims, vocab_size: kind === "tokens" ? vocab : null };
      await start(spec);
      setTab("build");
      onClose();
    } catch (e) {
      setErr(String(e instanceof Error ? e.message : e));
    } finally {
      setBusy(false);
    }
  };

  const load = async () => {
    setBusy(true);
    setErr(null);
    try {
      await start(await api.scratchLoad(loadPath.trim()));
      setTab("build");
      onClose();
    } catch (e) {
      setErr(String(e instanceof Error ? e.message : e));
    } finally {
      setBusy(false);
    }
  };

  const fwInfo = cat?.frameworks.find((f) => f.id === fw);
  return (
    <div className="modal-back" role="dialog" aria-modal="true" aria-label="New model" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <div className="modal wide new-model">
        <div className="modal-head">
          <b>New model</b>
          <span className="hint">Build an architecture block by block; saving writes the Python code.</span>
          <span className="spacer" />
          <button className="btn" onClick={onClose}>Close</button>
        </div>
        <div className="modal-body nm-body">
          <label className="row">Model name
            <input value={name} onChange={(e) => setName(e.target.value)} spellCheck={false} aria-label="Model name" />
          </label>
          <div className="row"><span className="lbl">Framework</span>
            <div className="nm-cards" role="radiogroup" aria-label="Framework">
              {cat?.frameworks.map((f) => (
                <button key={f.id} role="radio" aria-checked={fw === f.id} className={`nm-card${fw === f.id ? " sel" : ""}`} onClick={() => setFw(f.id)}>
                  <b>{f.label}</b>
                  <span className="hint">{f.id === "pytorch" ? "full ArchLens analysis" : f.analyzable ? "graph, lints and shapes" : "code generation"}</span>
                </button>
              ))}
            </div>
            {fwInfo && <span className="hint">{fwInfo.note}</span>}
          </div>
          <div className="row"><span className="lbl">Start from</span>
            <div className="nm-cards starters" role="radiogroup" aria-label="Starter">
              {cat?.starters.map((s) => (
                <button key={s.id} role="radio" aria-checked={starter === s.id} className={`nm-card${starter === s.id ? " sel" : ""}`} onClick={() => pickStarter(s.id)}>
                  <b>{s.label}</b><span className="hint">{s.help}</span>
                </button>
              ))}
            </div>
          </div>
          <div className="row"><span className="lbl">Input</span>
            <div className="nm-input">
              <select className="select" value={kind} onChange={(e) => pickKind(e.target.value as InputKind)} aria-label="Input kind" disabled={starter !== "blank"}>
                {cat?.kinds.map((k) => <option key={k.id} value={k.id}>{k.label}</option>)}
              </select>
              {DIM_LABELS[kind].map((lbl, i) => (
                <label key={lbl} className="nm-dim">{lbl}
                  <input type="number" min={1} value={dims[i] ?? 1} aria-label={lbl}
                    onChange={(e) => setDims(dims.map((d, j) => (j === i ? Math.max(1, Number(e.target.value) || 1) : d)))} />
                </label>
              ))}
              {kind === "tokens" && (
                <label className="nm-dim">vocabulary
                  <input type="number" min={1} value={vocab} aria-label="vocabulary size" onChange={(e) => setVocab(Math.max(1, Number(e.target.value) || 1))} />
                </label>
              )}
            </div>
            <span className="hint">Sizes are per sample; the batch dimension is added automatically.{kind === "nodes" ? " Graph models also take an adjacency matrix (N × N)." : ""}</span>
          </div>
          <details className="nm-load">
            <summary>Or reopen a saved design</summary>
            <div className="nm-input">
              <input value={loadPath} onChange={(e) => setLoadPath(e.target.value)} spellCheck={false} placeholder="/path/to/folder (containing archlens_model.json)"
                onKeyDown={(e) => { if (e.key === "Enter" && loadPath.trim()) load(); }} aria-label="Saved design path" />
              <button className="btn" disabled={!loadPath.trim() || busy} onClick={load}>Open design</button>
            </div>
          </details>
          {err && <div className="err">{err}</div>}
        </div>
        <div className="modal-foot">
          <span className="spacer" />
          <button className="btn" onClick={onClose}>Cancel</button>
          <button className="btn primary" disabled={!cat || !name.trim() || busy} onClick={create}>{busy ? "Creating…" : "Start building"}</button>
        </div>
      </div>
    </div>
  );
}

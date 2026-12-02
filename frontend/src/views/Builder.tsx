// Start-from-scratch builder: block palette | layer stack with live shapes | settings + generated code.
import { useEffect, useMemo, useState } from "react";
import { api, type FrameworkId, type InputKind, type ScratchBlock, type ScratchSaved } from "../api";
import { useBuilder } from "../builderStore";
import { useStore } from "../store";

const fmt = (n: number | null | undefined) =>
  n == null ? "–" : n >= 1e9 ? `${(n / 1e9).toFixed(2)}B` : n >= 1e6 ? `${(n / 1e6).toFixed(2)}M` : n >= 1e4 ? `${(n / 1e3).toFixed(1)}K` : n.toLocaleString();
const KIND_SHORT: Record<InputKind, string> = { image: "image", seq: "sequence", tokens: "token ids", vec: "vector", nodes: "graph nodes" };

export function Builder() {
  const { spec, report, catalog, selected, past, future, checking, error } = useBuilder();
  const b = useBuilder.getState();
  const setNewOpen = useStore((s) => s.setNewOpen);
  const [saveOpen, setSaveOpen] = useState(false);
  const [restored, setRestored] = useState(false);

  useEffect(() => {
    if (!spec && !restored) { setRestored(true); b.restoreDraft(); }
  }, [spec, restored, b]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (t.closest("input, textarea, select")) return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") { e.preventDefault(); if (e.shiftKey) b.redo(); else b.undo(); }
      else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") { e.preventDefault(); b.redo(); }
      else if ((e.key === "Delete" || e.key === "Backspace") && selected && selected !== "input") b.remove(selected);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [selected, b]);

  if (!spec) {
    return (
      <div className="centered">
        <div className="bld-empty">
          <h3>Start from scratch</h3>
          <p className="hint">Build a model block by block in PyTorch, TensorFlow / Keras or JAX / Flax. Saving writes a runnable <code>model.py</code>.</p>
          <button className="btn primary" onClick={() => setNewOpen(true)}>New model…</button>
        </div>
      </div>
    );
  }

  const repById = new Map((report?.layers ?? []).map((r) => [r.id, r]));
  const selIdx = spec.layers.findIndex((l) => l.id === selected);
  // the kind of tensor flowing into the insertion point (after the selected block)
  const prevRep = selected === "input" ? null : selIdx >= 0 ? repById.get(spec.layers[selIdx].id) : report?.layers.at(-1);
  const pointKind: InputKind | null = selected === "input" || !spec.layers.length ? spec.input.kind : (prevRep?.out_kind ?? null);

  return (
    <div className="builder">
      <div className="bld-bar">
        <input className="bld-name" value={spec.name} spellCheck={false} aria-label="Model name"
          onChange={(e) => b.change((s) => ({ ...s, name: e.target.value }))} />
        <select className="select" value={spec.framework} aria-label="Framework" onChange={(e) => b.setFramework(e.target.value as FrameworkId)}>
          {(catalog?.frameworks ?? []).map((f) => <option key={f.id} value={f.id}>{f.label}</option>)}
        </select>
        <button className="btn" disabled={!past.length} onClick={b.undo} title="Undo (Ctrl+Z)">↶ Undo</button>
        <button className="btn" disabled={!future.length} onClick={b.redo} title="Redo (Ctrl+Shift+Z)">↷ Redo</button>
        <span className="spacer" />
        {report && (report.ok
          ? <span className="badge ok">✓ {report.input} → {report.output} · {fmt(report.total_params)} params</span>
          : <span className="badge error">{report.errors.length || 1} problem{report.errors.length > 1 ? "s" : ""}</span>)}
        {checking && <span className="hint">checking…</span>}
        <button className="btn" onClick={() => setNewOpen(true)}>New…</button>
        <button className="btn primary" disabled={!report?.ok || !spec.layers.length} onClick={() => setSaveOpen(true)}
          title={report?.ok ? "Write the Python code to a folder" : "Fix the problems first"}>Save code…</button>
      </div>
      <Palette blocks={catalog?.blocks ?? []} pointKind={pointKind} onAdd={(t) => b.addBlock(t)} />
      <Stack pointKind={pointKind} />
      <Side />
      {error && <div className="toast">{error}</div>}
      {saveOpen && <SaveDialog onClose={() => setSaveOpen(false)} />}
    </div>
  );
}

function Palette({ blocks, pointKind, onAdd }: { blocks: ScratchBlock[]; pointKind: InputKind | null; onAdd: (t: string) => void }) {
  const [q, setQ] = useState("");
  const [onlyFit, setOnlyFit] = useState(true);
  const groups = useMemo(() => {
    const m = new Map<string, ScratchBlock[]>();
    for (const blk of blocks) {
      const hit = !q || `${blk.label} ${blk.group} ${blk.help}`.toLowerCase().includes(q.toLowerCase());
      if (!hit) continue;
      if (!m.has(blk.group)) m.set(blk.group, []);
      m.get(blk.group)!.push(blk);
    }
    return [...m];
  }, [blocks, q]);
  return (
    <aside className="bld-palette">
      <input className="bld-search" placeholder="Search blocks…" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search blocks" />
      <label className="hint bld-fit"><input type="checkbox" checked={onlyFit} onChange={(e) => setOnlyFit(e.target.checked)} />
        only blocks that fit here{pointKind ? ` (${KIND_SHORT[pointKind]})` : ""}</label>
      {groups.map(([g, items]) => {
        const shown = items.filter((blk) => !onlyFit || !pointKind || blk.accepts.includes(pointKind));
        if (!shown.length) return null;
        return (
          <section key={g} className="bld-group">
            <h4>{g}</h4>
            {shown.map((blk) => {
              const fits = !pointKind || blk.accepts.includes(pointKind);
              return (
                <button key={blk.type} className={`bld-block${fits ? "" : " misfit"}`} onClick={() => onAdd(blk.type)} draggable
                  onDragStart={(e) => { e.dataTransfer.setData("application/x-archlens-block", blk.type); e.dataTransfer.effectAllowed = "copy"; }}
                  title={`${blk.help ? blk.help + "\n" : ""}accepts: ${blk.accepts.map((k) => KIND_SHORT[k]).join(", ")}`}>
                  <span>{blk.label}</span><span className="plus">+</span>
                </button>
              );
            })}
          </section>
        );
      })}
      <p className="hint bld-tip">Click a block to add it after the selected one, or drag it into the stack.</p>
    </aside>
  );
}

function Stack({ pointKind }: { pointKind: InputKind | null }) {
  const { spec, report, selected, catalog } = useBuilder();
  const b = useBuilder.getState();
  const [dropAt, setDropAt] = useState<number | null>(null);
  if (!spec) return null;
  const rep = new Map((report?.layers ?? []).map((r) => [r.id, r]));
  const label = (t: string) => catalog?.blocks.find((x) => x.type === t)?.label ?? t;

  const onDrop = (e: React.DragEvent, at: number) => {
    e.preventDefault();
    setDropAt(null);
    const block = e.dataTransfer.getData("application/x-archlens-block");
    const move = e.dataTransfer.getData("application/x-archlens-layer");
    if (block) b.addBlock(block, at);
    else if (move) b.move(move, at);
  };
  const gap = (at: number) => (
    <div key={`gap${at}`} className={`bld-gap${dropAt === at ? " over" : ""}`}
      onDragOver={(e) => { e.preventDefault(); setDropAt(at); }} onDragLeave={() => setDropAt(null)} onDrop={(e) => onDrop(e, at)} />
  );

  return (
    <div className="bld-stack" onClick={(e) => { if (e.target === e.currentTarget) b.select(null); }}>
      <div className={`bld-card input${selected === "input" ? " sel" : ""}`} onClick={() => b.select("input")}>
        <div className="bld-title"><b>Input</b><span className="hint">{KIND_SHORT[spec.input.kind]}</span></div>
        <div className="bld-shape">{report?.input ?? "…"}{spec.input.kind === "tokens" && ` · vocab ${spec.input.vocab_size}`}</div>
      </div>
      {gap(0)}
      {spec.layers.map((l, i) => {
        const r = rep.get(l.id);
        return [
          <div key={l.id} className={`bld-card${selected === l.id ? " sel" : ""}${r?.error ? " bad" : ""}${l.residual ? " residual" : ""}`}
            draggable onDragStart={(e) => { e.dataTransfer.setData("application/x-archlens-layer", l.id); e.dataTransfer.effectAllowed = "move"; }}
            onClick={() => b.select(l.id)} role="button" tabIndex={0} aria-label={`${label(l.type)} layer`}>
            <div className="bld-title">
              <span className="grip" aria-hidden>⋮⋮</span>
              <b>{label(l.type)}</b>
              {l.repeat && l.repeat > 1 ? <span className="tag accent">×{l.repeat}</span> : null}
              {l.residual && <span className="tag">x + f(x)</span>}
              <span className="hint mono">{r?.attr}</span>
              <span className="spacer" />
              <button className="icon" title="Move up" disabled={i === 0} onClick={(e) => { e.stopPropagation(); b.move(l.id, i - 1); }}>↑</button>
              <button className="icon" title="Move down" disabled={i === spec.layers.length - 1} onClick={(e) => { e.stopPropagation(); b.move(l.id, i + 2); }}>↓</button>
              <button className="icon" title="Duplicate" onClick={(e) => { e.stopPropagation(); b.duplicate(l.id); }}>⧉</button>
              <button className="icon danger" title="Delete (Del)" onClick={(e) => { e.stopPropagation(); b.remove(l.id); }}>✕</button>
            </div>
            <div className="bld-params">{Object.entries(l.params).map(([k, v]) => <span key={k}>{k}={String(v)}</span>)}</div>
            {r?.error ? <div className="bld-err">{r.error}</div>
              : <div className="bld-shape">→ {r?.out ?? "…"}<span className="hint"> · {fmt(r?.params)} params</span></div>}
          </div>,
          gap(i + 1),
        ];
      })}
      {!spec.layers.length && (
        <div className="bld-hint-empty hint">Add your first block from the palette on the left. Blocks that can take {pointKind ? KIND_SHORT[pointKind] : "this input"} are listed.</div>
      )}
      {report?.ok && spec.layers.length > 0 && <div className="bld-card output"><b>Output</b><div className="bld-shape">{report.output}</div></div>}
    </div>
  );
}

function Side() {
  const [tab, setTab] = useState<"settings" | "code">("settings");
  const { report } = useBuilder();
  return (
    <aside className="bld-side">
      <div className="side-tabs">
        <button className={tab === "settings" ? "active" : ""} onClick={() => setTab("settings")}>Settings</button>
        <button className={tab === "code" ? "active" : ""} onClick={() => setTab("code")}>Code{report?.file ? ` · ${report.file}` : ""}</button>
      </div>
      {tab === "settings" ? <Settings /> : <CodeView />}
    </aside>
  );
}

function Settings() {
  const { spec, selected, catalog, report } = useBuilder();
  const b = useBuilder.getState();
  if (!spec) return null;
  if (selected === "input") {
    const labels: Record<InputKind, string[]> = { image: ["channels", "height", "width"], seq: ["length T", "features D"],
      tokens: ["length T"], vec: ["features D"], nodes: ["nodes N", "features D"] };
    const defaults: Record<InputKind, number[]> = { image: [3, 32, 32], seq: [50, 16], tokens: [128], vec: [784], nodes: [100, 32] };
    return (
      <div className="bld-settings">
        <h4>Input</h4>
        <label className="kv">kind
          <select className="select" value={spec.input.kind} onChange={(e) => {
            const k = e.target.value as InputKind;
            b.change((s) => ({ ...s, input: { kind: k, dims: defaults[k], vocab_size: k === "tokens" ? 10000 : null } }));
          }}>
            {(catalog?.kinds ?? []).map((k) => <option key={k.id} value={k.id}>{k.label}</option>)}
          </select>
        </label>
        {labels[spec.input.kind].map((lbl, i) => (
          <label key={lbl} className="kv">{lbl}
            <input type="number" min={1} value={spec.input.dims[i] ?? 1} onChange={(e) => {
              const v = Math.max(1, Number(e.target.value) || 1);
              b.change((s) => ({ ...s, input: { ...s.input, dims: s.input.dims.map((d, j) => (j === i ? v : d)) } }));
            }} />
          </label>
        ))}
        {spec.input.kind === "tokens" && (
          <label className="kv">vocabulary size
            <input type="number" min={1} value={spec.input.vocab_size ?? 1} onChange={(e) =>
              b.change((s) => ({ ...s, input: { ...s.input, vocab_size: Math.max(1, Number(e.target.value) || 1) } }))} />
          </label>
        )}
        <p className="hint">Per-sample sizes; the batch dimension is added for you.
          {spec.framework !== "pytorch" && spec.input.kind === "image" ? " TensorFlow and JAX use channels-last (H, W, C) tensors." : ""}</p>
      </div>
    );
  }
  const layer = spec.layers.find((l) => l.id === selected);
  if (!layer) {
    return (
      <div className="bld-settings">
        <p className="hint">Select a block to change its settings.</p>
        {report && !report.ok && <ul className="bld-problems">{report.errors.map((e) => <li key={e}>{e}</li>)}</ul>}
        {report?.params_note && <p className="hint">Note: {report.params_note}.</p>}
      </div>
    );
  }
  const block = catalog?.blocks.find((x) => x.type === layer.type);
  const r = report?.layers.find((x) => x.id === layer.id);
  return (
    <div className="bld-settings">
      <h4>{block?.label ?? layer.type}</h4>
      {block?.help && <p className="hint">{block.help}</p>}
      {block?.params.map((p) => {
        const v = layer.params[p.name] ?? p.default;
        if (p.kind === "bool") {
          return (
            <label key={p.name} className="kv bool-field" title={p.help}>
              <input type="checkbox" checked={Boolean(v)} onChange={(e) => b.setParam(layer.id, p.name, e.target.checked)} />
              <span>{p.name}{p.help && <span className="hint"> · {p.help}</span>}</span>
            </label>
          );
        }
        return (
          <label key={p.name} className="kv" title={p.help}>{p.name}
            {p.kind === "choice" ? (
              <select className="select" value={String(v)} onChange={(e) => b.setParam(layer.id, p.name, e.target.value)}>
                {p.choices.map((c) => <option key={c}>{c}</option>)}
              </select>
            ) : (
              <input type="number" step={p.kind === "float" ? 0.05 : 1} min={p.min ?? undefined} value={String(v)}
                onChange={(e) => b.setParam(layer.id, p.name, e.target.value === "" ? "" : Number(e.target.value))} />
            )}
          </label>
        );
      })}
      <h4>Wiring</h4>
      <label className="kv bool-field">
        <input type="checkbox" checked={!!layer.residual} onChange={(e) => b.updateLayer(layer.id, { residual: e.target.checked })} />
        <span>residual <span className="hint">· output = x + block(x) (shape must not change)</span></span>
      </label>
      <label className="kv">repeat ×
        <input type="number" min={1} max={256} value={layer.repeat ?? 1}
          onChange={(e) => b.updateLayer(layer.id, { repeat: Math.min(256, Math.max(1, Number(e.target.value) || 1)) })} />
      </label>
      <label className="kv">attribute name
        <input value={layer.name ?? ""} placeholder={r?.attr} spellCheck={false}
          onChange={(e) => b.updateLayer(layer.id, { name: e.target.value.trim() || null })} />
      </label>
      {r?.error && <div className="bld-err">{r.error}</div>}
      {r && !r.error && <p className="hint">Output {r.out} · {fmt(r.params)} parameters</p>}
    </div>
  );
}

function CodeView() {
  const { report } = useBuilder();
  const [copied, setCopied] = useState(false);
  if (!report) return <div className="bld-settings hint">Checking…</div>;
  if (!report.code) {
    return (
      <div className="bld-settings">
        <p className="hint">The code appears once the design has no problems.</p>
        <ul className="bld-problems">{report.errors.map((e) => <li key={e}>{e}</li>)}</ul>
      </div>
    );
  }
  return (
    <div className="bld-code">
      <button className="btn bld-copy" onClick={() => { navigator.clipboard?.writeText(report.code!); setCopied(true); setTimeout(() => setCopied(false), 1500); }}>
        {copied ? "Copied" : "Copy"}</button>
      <pre>{report.code}</pre>
    </div>
  );
}

function SaveDialog({ onClose }: { onClose: () => void }) {
  const { spec, catalog } = useBuilder();
  const openSaved = useStore((s) => s.openSaved);
  const readOnly = useStore((s) => s.meta?.read_only);
  const [folder, setFolder] = useState("");
  const [overwrite, setOverwrite] = useState(false);
  const [openAfter, setOpenAfter] = useState(true);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [saved, setSaved] = useState<ScratchSaved | null>(null);
  const name = spec?.name;
  useEffect(() => {
    if (name) api.scratchDefaultFolder(name).then((r) => setFolder((cur) => cur || r.folder)).catch(() => {});
  }, [name]);
  if (!spec) return null;
  const fw = catalog?.frameworks.find((f) => f.id === spec.framework);

  const save = async () => {
    setBusy(true);
    setErr(null);
    try {
      const res = await api.scratchSave(spec, folder.trim(), overwrite, openAfter && !!fw?.analyzable);
      setSaved(res);
      if (res.project) { await openSaved(res.project); onClose(); }
    } catch (e) {
      setErr(String(e instanceof Error ? e.message : e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="modal-back" role="dialog" aria-modal="true" aria-label="Save code" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <div className="modal">
        <div className="modal-head"><b>Save {fw?.label} code</b><span className="spacer" /><button className="btn" onClick={onClose}>Close</button></div>
        <div className="modal-body bld-save">
          {saved ? (
            <>
              <p>Saved to <code>{saved.folder}</code>:</p>
              <ul>{saved.files.map((f) => <li key={f}><code>{f}</code></li>)}</ul>
              <p className="hint">Run it with <code>python {saved.folder}/model.py</code>. Reopen the design later from New model → “Or reopen a saved design”.</p>
            </>
          ) : (
            <>
              <label className="row">Folder
                <input value={folder} onChange={(e) => setFolder(e.target.value)} spellCheck={false} aria-label="Folder" />
              </label>
              <p className="hint">Writes <code>model.py</code>, <code>archlens_model.json</code> (the design, to reopen and keep editing) and <code>requirements.txt</code> if missing. The folder is created if needed.</p>
              <label className="kv bool-field"><input type="checkbox" checked={overwrite} onChange={(e) => setOverwrite(e.target.checked)} />
                <span>overwrite existing files in this folder</span></label>
              {fw?.analyzable
                ? <label className="kv bool-field"><input type="checkbox" checked={openAfter} onChange={(e) => setOpenAfter(e.target.checked)} />
                  <span>open in ArchLens after saving (graph, shapes, Edit page)</span></label>
                : <p className="hint">{fw?.note}</p>}
              {readOnly && <div className="err">This session is read-only: saving is disabled.</div>}
              {err && <div className="err">{err}</div>}
            </>
          )}
        </div>
        <div className="modal-foot">
          <span className="spacer" />
          {saved ? <button className="btn primary" onClick={onClose}>Done</button> : <>
            <button className="btn" onClick={onClose}>Cancel</button>
            <button className="btn primary" disabled={!folder.trim() || busy || readOnly} onClick={save}>{busy ? "Saving…" : "Save"}</button>
          </>}
        </div>
      </div>
    </div>
  );
}

import { useEffect, useMemo, useState } from "react";
import { api, type EditOp, type Palette, type PaletteItem } from "../api";
import { DiffModal, StageChips } from "../components/DiffModal";
import { GraphCanvas, type EditDeco } from "../components/GraphCanvas";
import { autofill, edgeWidth } from "../dims";
import { useEdit } from "../editStore";
import { useStore } from "../store";
import type { ArchIR, IRNode, ParamValue } from "../types/ir";

const DRAG_MIME = "application/x-archlens-block";
const fmt = (v: unknown) => (v === null || v === undefined ? "" : Array.isArray(v) ? v.join(", ") : String(v));
const human = (n?: number | null) => n == null ? "—" : Math.abs(n) >= 1e6 ? `${(n / 1e6).toFixed(2)}M` : Math.abs(n) >= 1e3 ? `${(n / 1e3).toFixed(1)}K` : String(n);

function parseValue(raw: string, old: unknown): unknown {
  const t = raw.trim();
  if (typeof old === "boolean" || t === "true" || t === "false" || t === "True" || t === "False") return /^t/i.test(t);
  if (Array.isArray(old)) return t.split(/[,\s]+/).filter(Boolean).map((x) => (Number.isNaN(Number(x)) ? x : Number(x)));
  if (t !== "" && !Number.isNaN(Number(t))) return Number(t);
  if (t === "None" || t === "null") return null;
  return t;
}

function describe(op: EditOp, ir: ArchIR | null): string {
  switch (op.op) {
    case "UPDATE_PARAM": return `${op.node_id}.${op.param} = ${JSON.stringify(op.value)}${op.scope && op.scope !== "literal" ? ` (${op.scope === "config_global" ? "config, global" : "detached"})` : ""}`;
    case "INSERT_BLOCK_ON_EDGE": {
      const e = ir?.edges?.find((x) => x.id === op.edge_id);
      return `insert ${op.block_type.split(".").pop()}${op.wrap_residual ? " (residual)" : ""} on ${e ? `${e.source} → ${e.target}` : op.edge_id}`;
    }
    case "DELETE_BLOCK": return `delete ${op.node_id}`;
    case "REORDER_CONTAINER": return `reorder ${op.container_node_id}`;
  }
}

// ----------------------------------------------------------------------------- palette
function PaletteCol({ palette, canInsert, onPick }: { palette: Palette | null; canInsert: boolean; onPick: (it: PaletteItem) => void }) {
  const [tab, setTab] = useState<keyof Palette>("templates");
  const [q, setQ] = useState("");
  const [closed, setClosed] = useState<Set<string>>(new Set());
  const residualArmed = useEdit((s) => s.residualArmed);
  const needle = q.trim().toLowerCase();
  const match = (it: PaletteItem) => !needle || `${it.label} ${it.group ?? ""} ${it.hint ?? ""} ${it.type}`.toLowerCase().includes(needle);
  // a search looks through every tab, so "lstm" or "attention" finds the block wherever it lives
  const source: PaletteItem[] = needle
    ? (["templates", "primitives", "routing", "repo"] as (keyof Palette)[]).flatMap((k) => palette?.[k] ?? [])
    : palette?.[tab] ?? [];
  const items = source.filter(match);
  const groups: [string, PaletteItem[]][] = [];
  for (const it of items) {
    const g = it.group || "Other";
    const hit = groups.find(([name]) => name === g);
    if (hit) hit[1].push(it); else groups.push([g, [it]]);
  }
  const tabs: [keyof Palette, string][] = [["templates", "Blocks"], ["primitives", "Layers"], ["routing", "Routing"], ["repo", "Repo"]];
  const toggle = (g: string) => { const n = new Set(closed); if (n.has(g)) n.delete(g); else n.add(g); setClosed(n); };
  return (
    <aside className="palette">
      <div className="side-tabs" role="tablist" aria-label="Palette">
        {tabs.map(([k, l]) => <button key={k} role="tab" aria-selected={tab === k && !needle} className={tab === k && !needle ? "active" : ""}
          onClick={() => { setTab(k); setQ(""); }}>{l}</button>)}
      </div>
      <div className="pal-body">
        <input className="select" style={{ width: "100%", marginBottom: 8 }} placeholder="Search all blocks… (lstm, causal, gcn)"
          value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search the palette" />
        <div className="hint" style={{ marginTop: 0, marginBottom: 8 }}>
          {canInsert ? "Edge selected: click a block to insert it there." : "Drag a block onto an edge, or click an edge first."}
        </div>
        {residualArmed && <div className="warnbox">Residual armed: the next inserted block is wrapped as x + f(x).</div>}
        {groups.map(([g, list]) => (
          <section key={g} className="pal-group">
            <button className="pal-group-head" onClick={() => toggle(g)} aria-expanded={!closed.has(g) || !!needle}>
              <span className="caret">{closed.has(g) && !needle ? "▸" : "▾"}</span>{g}<span className="n">{list.length}</span>
            </button>
            {(!closed.has(g) || needle) && list.map((it) => (
              <div key={it.type + it.label} className={`pal-item${it.disabled ? " disabled" : ""}`}
                draggable={!it.disabled && it.routing !== "residual"}
                onDragStart={(e) => { e.dataTransfer.setData(DRAG_MIME, JSON.stringify(it)); e.dataTransfer.effectAllowed = "copy"; }}
                onClick={() => !it.disabled && onPick(it)} title={it.hint || it.type}>
                <div className="pal-name">{it.label}{it.disabled && <span className="badge" style={{ marginLeft: 6 }}>planned</span>}</div>
                <div className="pal-sub">{it.hint || it.type}</div>
              </div>
            ))}
          </section>
        ))}
        {!items.length && <div className="hint">Nothing matches “{q}”.</div>}
      </div>
    </aside>
  );
}

// ----------------------------------------------------------------------------- dialogs
function InsertDialog({ ir }: { ir: ArchIR }) {
  const p = useEdit((s) => s.pendingInsert)!;
  const set = useEdit((s) => s.set);
  const push = useEdit((s) => s.push);
  const [edgeId, setEdgeId] = useState(p.irEdges[0]);
  const layout = (p.item.layout === "chan" ? "chan" : "last") as "chan" | "last";
  const width = edgeWidth(ir, edgeId, layout);
  const [params, setParams] = useState<Record<string, unknown>>(() => autofill(p.item.params, p.item.dim_in, p.item.dim_out, width));
  const [attr, setAttr] = useState("");
  const [residual, setResidual] = useState(p.residual);
  const missing = Object.entries(params).filter(([, v]) => v === null || v === "").map(([k]) => k);
  const edge = (ir.edges ?? []).find((e) => e.id === edgeId);
  const close = () => set({ pendingInsert: null });
  const ok = () => {
    const clean = Object.fromEntries(Object.entries(params).filter(([, v]) => v !== undefined));
    push({ op: "INSERT_BLOCK_ON_EDGE", edge_id: edgeId, block_type: p.item.type, attr_name: attr.trim() || null,
      params: clean, wrap_residual: residual });
    set({ pendingInsert: null, residualArmed: false });
  };
  return (
    <div className="modal-back" role="dialog" aria-modal="true" aria-label="Insert block">
      <div className="modal">
        <div className="modal-head"><b>Insert {p.item.label}</b><span className="spacer" /><button className="btn" onClick={close}>✕</button></div>
        <div className="modal-body">
          <label className="row">Edge
            {p.irEdges.length > 1 ? (
              <select className="select" value={edgeId} onChange={(e) => setEdgeId(e.target.value)}>
                {p.irEdges.map((id) => { const e = ir.edges?.find((x) => x.id === id); return <option key={id} value={id}>{e ? `${e.source} → ${e.target}` : id}</option>; })}
              </select>
            ) : <code>{edge ? `${edge.source} → ${edge.target}` : edgeId}</code>}
          </label>
          <div className="hint">Upstream width: {width ?? "unknown"}{edge?.tensor_shape ? ` · tensor ${(edge.tensor_shape as unknown[]).join("×")} (Tier 2)` : ""}</div>
          {p.item.expects && edge?.tensor_shape && (edge.tensor_shape as unknown[]).length !== p.item.expects.rank && (
            <div className="warnbox" role="alert">This block expects {p.item.expects.desc}, but this wire carries a
              {" "}{(edge.tensor_shape as unknown[]).length}-D tensor ({(edge.tensor_shape as unknown[]).join("×")}). Pick another
              edge, or Verify will block the edit.</div>
          )}
          <div className="kv" style={{ marginTop: 10 }}>
            {Object.entries(params).map(([k, v]) => (
              <div key={k} style={{ display: "contents" }}>
                <span className="k">{k}</span>
                {typeof p.item.params[k] === "boolean" ? (
                  <label className="check bool-field"><input type="checkbox" checked={!!v} aria-label={k}
                    onChange={(e) => setParams({ ...params, [k]: e.target.checked })} /> {v ? "true" : "false"}</label>
                ) : (
                  <input className={`select${v === null || v === "" ? " need" : ""}`} value={fmt(v)} placeholder="required"
                    onChange={(e) => setParams({ ...params, [k]: e.target.value === "" ? null : parseValue(e.target.value, p.item.params[k]) })} />
                )}
              </div>
            ))}
            <span className="k">attribute</span>
            <input className="select" value={attr} placeholder="auto (collision-free)" onChange={(e) => setAttr(e.target.value)} />
          </div>
          <label className="check"><input type="checkbox" checked={residual} onChange={(e) => setResidual(e.target.checked)} /> Residual: x + f(x)</label>
        </div>
        <div className="modal-foot">
          {missing.length > 0 && <span className="hint">Fill: {missing.join(", ")}</span>}
          <span className="spacer" />
          <button className="btn" onClick={close}>Cancel</button>
          <button className="btn primary" disabled={missing.length > 0} onClick={ok}>Insert</button>
        </div>
      </div>
    </div>
  );
}

function ScopeDialog() {
  const p = useEdit((s) => s.pendingScope)!;
  const set = useEdit((s) => s.set);
  const push = useEdit((s) => s.push);
  const choose = (scope: "config_global" | "detach_literal") => {
    push({ op: "UPDATE_PARAM", node_id: p.nodeId, param: p.param, value: p.value, scope });
    set({ pendingScope: null });
  };
  return (
    <div className="modal-back" role="dialog" aria-modal="true" aria-label="Shared config value">
      <div className="modal">
        <div className="modal-head"><b>Shared config value</b></div>
        <div className="modal-body">
          <p style={{ marginTop: 0 }}><code>{p.param}</code> comes from <code>{p.ref}</code> (key <code>{p.configKey}</code>),
            which {p.shared > 1 ? <>is used by <b>{p.shared}</b> parameters in this model</> : "may be used elsewhere"}.</p>
          <div className="choice" onClick={() => choose("config_global")}>
            <b>Update config globally</b><div className="hint">Set <code>{p.configKey}: {JSON.stringify(p.value)}</code>; every layer reading this key changes.</div>
          </div>
          <div className="choice" onClick={() => choose("detach_literal")}>
            <b>Detach &amp; hardcode literal</b><div className="hint">Write <code>{JSON.stringify(p.value)}</code> into this layer's constructor call only.</div>
          </div>
        </div>
        <div className="modal-foot"><span className="spacer" /><button className="btn" onClick={() => set({ pendingScope: null })}>Cancel</button></div>
      </div>
    </div>
  );
}

// ----------------------------------------------------------------------------- inspector
function ParamEditor({ node, ir }: { node: IRNode; ir: ArchIR }) {
  const push = useEdit((s) => s.push);
  const set = useEdit((s) => s.set);
  const params = (node.params_spec ?? {}) as Record<string, ParamValue>;
  const [draft, setDraft] = useState<Record<string, string>>({});
  useEffect(() => setDraft({}), [node.id, ir]);
  const commit = (k: string) => {
    if (!(k in draft)) return;
    const pv = params[k];
    const value = parseValue(draft[k], pv?.value);
    if (JSON.stringify(value) === JSON.stringify(pv?.value)) return;
    const prov = pv?.provenance as string | undefined;
    if (prov === "config") {
      const key = pv.config_key as string;
      const shared = (ir.nodes ?? []).reduce((acc, n) => acc + Object.values((n.params_spec ?? {}) as Record<string, ParamValue>)
        .filter((x) => x.config_key === key).length, 0);
      set({ pendingScope: { nodeId: node.id, param: k, value, configKey: key, ref: pv.ref as string, shared } });
      return;
    }
    const scope = prov === "expression" || prov === "unresolved" || !pv ? "detach_literal" : "literal";
    push({ op: "UPDATE_PARAM", node_id: node.id, param: k, value, scope });
  };
  const entries = Object.entries(params);
  if (!entries.length) return <div className="hint">No constructor arguments.</div>;
  return (
    <div className="kv">
      {entries.map(([k, pv]) => (
        <div key={k} style={{ display: "contents" }}>
          <span className="k">{k}</span>
          <span className="v">
            <input className="select pin" value={k in draft ? draft[k] : fmt(pv.value ?? "")}
              placeholder={pv.expr ? `‹${pv.expr as string}›` : ""}
              onChange={(e) => setDraft({ ...draft, [k]: e.target.value })}
              onBlur={() => commit(k)} onKeyDown={(e) => { if (e.key === "Enter") (e.target as HTMLInputElement).blur(); }} />
            <span className={`prov ${pv.provenance as string}`} title={[pv.expr, pv.ref, pv.config_key].filter(Boolean).join("\n")}>
              {pv.provenance as string}{pv.config_key ? ` · ${pv.config_key as string}` : ""}
            </span>
          </span>
        </div>
      ))}
    </div>
  );
}

function Inspector({ ir, readOnly }: { ir: ArchIR; readOnly: boolean }) {
  const selected = useStore((s) => s.selected);
  const push = useEdit((s) => s.push);
  const ops = useEdit((s) => s.ops);
  const base = useEdit((s) => s.base);
  const history = useEdit((s) => s.history);
  const revertLast = useEdit((s) => s.revertLast);
  const node = (ir.nodes ?? []).find((n) => n.id === selected);
  const kids = node && node.kind === "container" && (node.class_ref as string)?.endsWith("Sequential")
    ? (ir.nodes ?? []).filter((n) => n.parent_group_id === node.id && /\.\d+$/.test(n.id))
      .sort((a, b) => Number(a.id.split(".").pop()) - Number(b.id.split(".").pop())) : [];
  const move = (i: number, d: number) => {
    const order = kids.map((k) => k.id);
    const j = i + d;
    if (j < 0 || j >= order.length) return;
    [order[i], order[j]] = [order[j], order[i]];
    push({ op: "REORDER_CONTAINER", container_node_id: node!.id, child_order: order });
  };
  const locked = node?.editability === "params_only";
  const live = history.filter((h) => !h.reverted);
  return (
    <aside className="side">
      <div className="side-tabs"><button className="active">Properties</button></div>
      <div className="side-body">
        {!node ? (
          <>
            <div className="empty">Select a block to edit its parameters, or an edge to insert a block.</div>
            <div className="section">
              <h3>Draft operations ({ops.length})</h3>
              {ops.length ? <ol className="oplist">{ops.map((o, i) => <li key={i}>{describe(o, base)}</li>)}</ol>
                : <div className="hint">No changes yet.</div>}
            </div>
            <div className="section">
              <h3>Saved edits</h3>
              {live.length ? live.slice(0, 5).map((h) => <div key={h.id} className="hint" title={h.summary}>{h.id} · {h.files.join(", ")}</div>)
                : <div className="hint">None yet.</div>}
              <button className="btn" style={{ marginTop: 8 }} disabled={!live.length || readOnly} onClick={revertLast}>Revert last edit</button>
            </div>
          </>
        ) : (
          <>
            <div className="section">
              <h3>{node.kind as string}</h3>
              <div style={{ fontSize: 15, fontWeight: 650 }}>{node.label}</div>
              <div className="mono" style={{ color: "var(--muted)", overflowWrap: "anywhere", marginBottom: 6 }}>{node.id}</div>
              <span className="badge">{node.op_type}</span>{" "}
              {(node.repeat_count ?? 1) > 1 && <span className="badge accent">×{node.repeat_count} (edits apply to all)</span>}{" "}
              <span className="badge">{locked ? "🔒 params only" : node.editability as string}</span>
            </div>
            {(node.kind === "module" || node.kind === "container") && (
              <div className="section"><h3>Parameters</h3><ParamEditor node={node} ir={ir} /></div>
            )}
            {kids.length > 1 && (
              <div className="section"><h3>Order</h3>
                {kids.map((k, i) => (
                  <div key={k.id} className="order-row">
                    <span>{i}. {k.label}</span><span className="spacer" />
                    <button className="btn" disabled={i === 0} onClick={() => move(i, -1)}>↑</button>
                    <button className="btn" disabled={i === kids.length - 1} onClick={() => move(i, 1)}>↓</button>
                  </div>
                ))}
              </div>
            )}
            {(node.kind === "module" || node.kind === "container") && (
              <div className="section">
                <button className="btn danger" disabled={locked && node.kind !== "container"}
                  title={locked ? "custom code: ArchLens only edits its parameters" : "remove and reconnect its input to its output"}
                  onClick={() => push({ op: "DELETE_BLOCK", node_id: node.id, rewire_bypass: true })}>Delete block (bypass)</button>
              </div>
            )}
          </>
        )}
      </div>
    </aside>
  );
}

// ----------------------------------------------------------------------------- view
export function Edit({ ir }: { ir: ArchIR }) {
  const pid = useStore((s) => s.project);
  const meta = useStore((s) => s.meta);
  const e = useEdit();
  const [palette, setPalette] = useState<Palette | null>(null);
  const readOnly = !!meta?.read_only;

  useEffect(() => { if (pid) e.begin(pid, ir); }, [pid, ir]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { if (pid) api.palette(pid).then(setPalette).catch(() => setPalette(null)); }, [pid, e.base?.repo_hash]);
  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      if ((ev.target as HTMLElement)?.tagName === "INPUT") return;
      if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "z") { ev.preventDefault(); if (ev.shiftKey) e.redo(); else e.undo(); }
      if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "y") { ev.preventDefault(); e.redo(); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [e]);
  useEffect(() => { if (e.toast) { const t = setTimeout(() => e.set({ toast: null }), 6000); return () => clearTimeout(t); } }, [e.toast]); // eslint-disable-line react-hooks/exhaustive-deps

  const shown = e.ops.length ? (e.draft?.ir ?? e.lastGood ?? ir) : ir;
  const report = e.ops.length ? e.draft?.report : undefined;
  const failed = (report?.stages ?? []).filter((s) => s.status === "failed");

  const deco = useMemo<EditDeco>(() => {
    const baseById = new Map((e.base?.nodes ?? []).map((n) => [n.id, n]));
    const changed = new Map<string, "added" | "modified">();
    if (e.ops.length) {
      for (const n of shown.nodes ?? []) {
        const b = baseById.get(n.id);
        if (!b) changed.set(n.id, "added");
        else if (JSON.stringify(b.params_spec) !== JSON.stringify(n.params_spec) || b.label !== n.label) changed.set(n.id, "modified");
      }
    }
    const issues = e.ops.length ? e.draft?.shape_issues ?? [] : [];
    const badNodes = new Set(issues.map((i) => i.node_id));
    const ids = new Set((shown.nodes ?? []).map((n) => n.id));
    for (const s of failed) for (const m of s.messages ?? []) { const id = m.split(":")[0]; if (ids.has(id)) badNodes.add(id); }
    return {
      badEdges: new Set(issues.map((i) => i.edge_id).filter((x): x is string => !!x)),
      badNodes, changed, pickedEdge: e.picked?.vis ?? null,
      onEdgeClick: (vis, irEdges) => e.pick(e.picked?.vis === vis ? null : { vis, ir: irEdges }),
      onDropOnEdge: (vis, irEdges, payload) => {
        const item = JSON.parse(payload) as PaletteItem;
        e.set({ pendingInsert: { item, visEdge: vis, irEdges, residual: e.residualArmed } });
      },
    };
  }, [shown, e.base, e.ops.length, e.draft, e.picked, e.residualArmed]); // eslint-disable-line react-hooks/exhaustive-deps

  const onPick = (it: PaletteItem) => {
    if (it.routing === "residual") { e.set({ residualArmed: !e.residualArmed }); return; }
    if (!e.picked) { e.set({ toast: "Select an edge first (or drag the block onto one)." }); return; }
    e.set({ pendingInsert: { item: it, visEdge: e.picked.vis, irEdges: e.picked.ir, residual: e.residualArmed } });
  };
  const fixes = (e.draft?.shape_issues ?? []).filter((i) => i.param && i.received != null);
  const autoPropagate = () => {
    const byId = new Map((shown.nodes ?? []).map((n) => [n.id, n]));
    const ops: EditOp[] = fixes.map((i) => {
      const pv = ((byId.get(i.node_id)?.params_spec ?? {}) as Record<string, ParamValue>)[i.param!];
      const scope = pv?.provenance === "literal" ? "literal" : "detach_literal";
      return { op: "UPDATE_PARAM", node_id: i.node_id, param: i.param!, value: i.received, scope };
    });
    if (ops.length) e.push(...ops);
  };
  const d = report?.deltas;
  const dp = d && d.params_after != null && d.params_before != null ? (d.params_after as number) - (d.params_before as number) : null;

  return (
    <div className="edit">
      <PaletteCol palette={palette} canInsert={!!e.picked} onPick={onPick} />
      <div className="canvas-col" style={{ gridTemplateRows: failed.length > 0 || e.error ? "auto auto 1fr" : "auto 1fr" }}>
        <div className="editbar">
          <button className="btn" onClick={e.undo} disabled={!e.ops.length} title="Undo (Ctrl+Z)">↶ Undo</button>
          <button className="btn" onClick={e.redo} disabled={!e.redoStack.length} title="Redo (Ctrl+Shift+Z)">↷ Redo</button>
          <span className="badge">{e.ops.length} change{e.ops.length === 1 ? "" : "s"}</span>
          {e.verifying && <span className="badge">checking…</span>}
          {report && <StageChips stages={report.stages ?? []} />}
          {dp != null && <span className={`badge ${dp > 0 ? "warning" : dp < 0 ? "ok" : ""}`}>params {dp >= 0 ? "+" : ""}{human(dp)}</span>}
          {(d?.lints_added?.length ?? 0) > 0 && <span className="badge warning">+{d!.lints_added!.length} lint</span>}
          {(d?.lints_resolved?.length ?? 0) > 0 && <span className="badge ok">−{d!.lints_resolved!.length} lint</span>}
          {fixes.length > 0 && <button className="btn" onClick={autoPropagate} title={fixes.map((f) => f.message).join("\n")}>Auto-Propagate Dimensions ({fixes.length})</button>}
          <span className="spacer" />
          <button className="btn" onClick={e.discard} disabled={!e.ops.length}>Discard</button>
          <button className="btn primary" onClick={() => e.openDiff(false)} disabled={!e.ops.length || e.verifying}>Verify &amp; Save…</button>
        </div>
        {(failed.length > 0 || e.error) && (
          <div className="errrow" role="alert">
            {e.error && <div>{e.error}</div>}
            {failed.map((s) => (s.messages ?? []).filter((m) => !m.startsWith("Tier 1-only")).map((m, i) => (
              <div key={`${s.stage}-${i}`}><b>{s.name.replace("_", " ")}:</b> {m}</div>)))}
            {failed.length > 0 && <div className="hint" style={{ color: "inherit", marginTop: 2 }}>Nothing was written. Undo the last change, or use Auto-Propagate.</div>}
          </div>
        )}
        <div style={{ position: "relative", minHeight: 0 }}>
          <GraphCanvas ir={shown} edit={deco} />
          {e.toast && <div className="toast" onClick={() => e.set({ toast: null })}>{e.toast}</div>}
        </div>
      </div>
      <Inspector ir={shown} readOnly={readOnly} />
      {e.pendingInsert && <InsertDialog ir={shown} />}
      {e.pendingScope && <ScopeDialog />}
      {(e.modal || e.modalBusy) && (
        <DiffModal res={e.modal} busy={e.modalBusy} readOnly={readOnly} onApply={e.apply}
          onClose={() => e.set({ modal: null, modalBusy: false })}
          onBenchmark={(ir.active_tiers as number[] | undefined)?.includes(2) ? () => e.openDiff(true) : undefined}
          benchmarked={e.bench} />
      )}
    </div>
  );
}

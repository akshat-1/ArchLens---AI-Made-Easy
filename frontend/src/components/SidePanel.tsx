import { useEffect, useState } from "react";
import { api, type GitInfo } from "../api";
import { useStore, type SideTab } from "../store";
import type { ArchIR, Diagnostic, IRNode, ParamValue } from "../types/ir";
import { LrChart } from "./LrChart";

const fmtVal = (v: unknown) => (v === null || v === undefined ? "?" : typeof v === "object" ? JSON.stringify(v) : String(v));
const human = (n?: number | null) => n == null ? "—" : n >= 1e9 ? `${(n / 1e9).toFixed(2)}B` : n >= 1e6 ? `${(n / 1e6).toFixed(2)}M` : n >= 1e3 ? `${(n / 1e3).toFixed(1)}K` : String(n);

function Prov({ pv }: { pv: ParamValue }) {
  const prov = (pv.provenance as string) ?? "unresolved";
  const ref = pv.ref as string | null | undefined;
  return <span className={`prov ${prov}`} title={[pv.expr, ref, pv.config_key].filter(Boolean).join("\n")}>{prov}{ref ? ` · ${ref}` : ""}</span>;
}

function ParamTable({ params }: { params: Record<string, ParamValue> }) {
  const entries = Object.entries(params);
  if (!entries.length) return <div className="hint">No constructor arguments.</div>;
  return (
    <div className="kv">
      {entries.map(([k, pv]) => (
        <div key={k} style={{ display: "contents" }}>
          <span className="k">{k}</span>
          <span className="v">{fmtVal(pv.value ?? (pv.expr ? `‹${pv.expr}›` : null))}<Prov pv={pv} /></span>
        </div>
      ))}
    </div>
  );
}

function NodeTab({ ir }: { ir: ArchIR }) {
  const selected = useStore((s) => s.selected);
  const openSource = useStore((s) => s.openSource);
  const node = (ir.nodes ?? []).find((n) => n.id === selected);
  if (!node) {
    const meta = ir.model_meta;
    return (
      <>
        <div className="section">
          <h3>Model</h3>
          {meta ? (
            <div className="kv">
              <span className="k">class</span><span className="v">{meta.class_name as string}</span>
              <span className="k">file</span><span className="v mono">{meta.file_path as string}:{(meta.line_span as number[])[0]}</span>
              <span className="k">params</span><span className="v">{human(meta.total_params as number | null)}{meta.total_params == null && " (needs Tier 2 for exact)"}</span>
              <span className="k">nodes</span><span className="v">{ir.nodes?.length ?? 0} · edges {ir.edges?.length ?? 0}</span>
              <span className="k">tiers</span><span className="v">{(ir.active_tiers as number[] ?? [1]).join(", ")}</span>
            </div>
          ) : <div className="hint">No nn.Module found.</div>}
        </div>
        <div className="empty">Select a node to see its parameters, provenance and source.</div>
      </>
    );
  }
  const diags = (ir.diagnostics ?? []).filter((d) => d.node_id === node.id);
  const si = node.source_init as { file: string; line: number } | null | undefined;
  const sf = node.source_forward as { file: string; line: number } | null | undefined;
  return (
    <>
      <div className="section">
        <h3>{node.kind as string}</h3>
        <div style={{ fontSize: 15, fontWeight: 650, marginBottom: 2 }}>{node.label}</div>
        <div className="mono" style={{ color: "var(--muted)", marginBottom: 8, overflowWrap: "anywhere" }}>{node.id}</div>
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
          <span className="badge">{node.op_type}</span>
          {(node.repeat_count ?? 1) > 1 && <span className="badge accent">×{node.repeat_count}</span>}
          <span className="badge">{node.editability as string}</span>
          {node.static_param_count != null && <span className="badge">{human(node.static_param_count as number)} params</span>}
        </div>
      </div>
      {node.class_ref && <div className="section"><h3>Class</h3><code>{node.class_ref as string}</code></div>}
      <div className="section"><h3>Parameters</h3><ParamTable params={(node.params_spec ?? {}) as Record<string, ParamValue>} /></div>
      <div className="section">
        <h3>Source</h3>
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
          {si && <button className="btn" onClick={() => openSource(si.file, si.line)}>__init__ · {si.file}:{si.line}</button>}
          {sf && <button className="btn" onClick={() => openSource(sf.file, sf.line)}>forward · {sf.file}:{sf.line}</button>}
          {!si && !sf && <span className="hint">No source location.</span>}
        </div>
      </div>
      {diags.length > 0 && <div className="section"><h3>Diagnostics</h3>{diags.map((d) => <DiagCard key={d.id} d={d} />)}</div>}
    </>
  );
}

function DiagCard({ d }: { d: Diagnostic }) {
  const select = useStore((s) => s.select);
  const openSource = useStore((s) => s.openSource);
  return (
    <div className={`diag ${d.severity}`} role="button" tabIndex={0}
      onClick={() => { if (d.node_id) select(d.node_id as string); if (d.file && d.line) openSource(d.file as string, d.line as number); }}>
      <div style={{ display: "flex", justifyContent: "space-between", gap: 8 }}>
        <span className="code">{d.code}</span>
        {d.file && <span className="loc">{d.file as string}{d.line ? `:${d.line}` : ""}</span>}
      </div>
      <div className="msg">{d.message}</div>
      {d.suggestion && <div className="sugg">→ {d.suggestion as string}</div>}
    </div>
  );
}

function DiagnosticsTab({ ir }: { ir: ArchIR }) {
  const ds = ir.diagnostics ?? [];
  if (!ds.length) return <div className="empty">No diagnostics. Nice.</div>;
  const order = { error: 0, warning: 1, info: 2 } as Record<string, number>;
  return <>{[...ds].sort((a, b) => order[a.severity as string] - order[b.severity as string]).map((d) => <DiagCard key={d.id} d={d} />)}</>;
}

function RecipeTab({ ir }: { ir: ArchIR }) {
  const r = ir.training_recipe;
  const openSource = useStore((s) => s.openSource);
  if (!r) return <div className="empty">No training recipe found.</div>;
  const loc = (f: string, l: number) => <button className="btn" style={{ padding: "0 6px", fontSize: 11 }} onClick={() => openSource(f, l)}>{f}:{l}</button>;
  const amp = r.amp_config as { enabled?: boolean; dtype?: string; grad_scaler?: boolean; file?: string; line?: number } | undefined;
  const clip = r.grad_clip as { kind: string; value: ParamValue; file: string; line: number } | null | undefined;
  return (
    <>
      <div className="section">
        <h3>Optimizers</h3>
        {(r.optimizers ?? []).length === 0 && <div className="hint">None found.</div>}
        {(r.optimizers ?? []).map((o, i) => (
          <div key={i} style={{ marginBottom: 12 }}>
            <div style={{ display: "flex", gap: 8, alignItems: "center", marginBottom: 4 }}><b>{o.name}</b>{loc(o.file as string, o.line as number)}</div>
            <ParamTable params={(o.args ?? {}) as Record<string, ParamValue>} />
            {(o.param_groups ?? []).length > 0 && (
              <table className="t" style={{ marginTop: 6 }}>
                <thead><tr><th>group params</th><th>filter</th><th>overrides</th></tr></thead>
                <tbody>{(o.param_groups ?? []).map((g, j) => (
                  <tr key={j}><td className="mono">{g.params_expr}</td><td className="mono">{(g.filter_expr as string) ?? "all"}</td>
                    <td className="mono">{Object.entries((g.overrides ?? {}) as Record<string, ParamValue>).map(([k, v]) => `${k}=${fmtVal(v.value)}`).join(", ") || "—"}</td></tr>
                ))}</tbody>
              </table>
            )}
          </div>
        ))}
      </div>
      <div className="section">
        <h3>LR schedule</h3>
        {(r.schedulers ?? []).length === 0 && <div className="hint">None found.</div>}
        {(r.schedulers ?? []).map((s, i) => (
          <div key={i} style={{ marginBottom: 12 }}>
            <div style={{ display: "flex", gap: 8, alignItems: "center", marginBottom: 4 }}><b>{s.name}</b>{loc(s.file as string, s.line as number)}</div>
            {s.curve ? <LrChart points={s.curve as [number, number][]} /> : <div className="hint">{(s.curve_note as string) ?? "Curve not statically computable."}</div>}
            {s.curve && s.curve_note && <div className="hint">{s.curve_note as string}</div>}
          </div>
        ))}
      </div>
      <div className="section">
        <h3>Losses</h3>
        {(r.losses ?? []).length === 0 && <div className="hint">None found.</div>}
        {(r.losses ?? []).map((l, i) => (
          <div key={i} style={{ marginBottom: 6 }}>
            <b className="mono">{l.name}</b> {loc(l.file as string, l.line as number)}
            {(l.terms ?? []).length > 0 && <div className="mono hint">{(l.terms ?? []).map((t) => `${t.weight ? fmtVal(t.weight.value) + "·" : ""}${t.term}`).join(" + ")}</div>}
          </div>
        ))}
      </div>
      <div className="section">
        <h3>Mixed precision · clipping · frozen</h3>
        <div className="kv">
          <span className="k">amp</span><span className="v">{amp?.enabled ? `${amp.dtype ?? "fp16"}${amp.grad_scaler ? " + GradScaler" : ""}` : "off"}</span>
          <span className="k">grad clip</span><span className="v">{clip ? `${clip.kind} ≤ ${fmtVal(clip.value.value)}` : "none"}</span>
          <span className="k">frozen</span><span className="v">{(r.frozen_modules ?? []).map((f) => f.target).join(", ") || "none"}</span>
        </div>
      </div>
    </>
  );
}

function GitTab() {
  const project = useStore((s) => s.project);
  const [g, setG] = useState<GitInfo | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { if (project) api.git(project).then(setG).catch((e) => setErr(String(e))); }, [project]);
  if (err) return <div className="err">{err}</div>;
  if (!g) return <div className="empty">Loading…</div>;
  if (!g.is_repo) return <div className="empty">Not a git repository.</div>;
  return (
    <>
      <div className="section"><h3>Branch</h3><code>{g.branch}</code></div>
      <div className="section"><h3>Working tree</h3>{g.status?.length ? <pre className="mono">{g.status.join("\n")}</pre> : <div className="hint">Clean.</div>}</div>
      <div className="section"><h3>Recent commits</h3>
        <table className="t"><tbody>{g.log?.map((c) => <tr key={c.hash}><td className="mono">{c.hash}</td><td>{c.subject}</td><td className="hint">{c.date}</td></tr>)}</tbody></table>
      </div>
      {g.diff && <div className="section"><h3>Uncommitted diff</h3>
        <pre className="mono" style={{ overflow: "auto", maxHeight: 400 }}>{g.diff.split("\n").map((l, i) => (
          <div key={i} className={l.startsWith("+") && !l.startsWith("+++") ? "diff-add" : l.startsWith("-") && !l.startsWith("---") ? "diff-del" : l.startsWith("@@") ? "diff-hunk" : ""}>{l || " "}</div>
        ))}</pre></div>}
    </>
  );
}

export function SidePanel({ ir }: { ir: ArchIR }) {
  const tab = useStore((s) => s.sideTab);
  const setTab = useStore((s) => s.setSideTab);
  const nd = ir.diagnostics?.length ?? 0;
  const tabs: [SideTab, string][] = [["node", "Details"], ["recipe", "Recipe"], ["diagnostics", `Issues${nd ? ` (${nd})` : ""}`], ["git", "Git"]];
  return (
    <aside className="side">
      <div className="side-tabs" role="tablist">
        {tabs.map(([id, label]) => <button key={id} role="tab" className={tab === id ? "active" : ""} onClick={() => setTab(id)}>{label}</button>)}
      </div>
      <div className="side-body">
        {tab === "node" && <NodeTab ir={ir} />}
        {tab === "recipe" && <RecipeTab ir={ir} />}
        {tab === "diagnostics" && <DiagnosticsTab ir={ir} />}
        {tab === "git" && <GitTab />}
      </div>
    </aside>
  );
}

export type { IRNode };

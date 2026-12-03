import { useEffect, useState } from "react";
import { api, type GitInfo, type Roofline } from "../api";
import { useStore, type SideTab } from "../store";
import { JobsPanel } from "./JobsPanel";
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
      {node.tier2_metrics && <Tier2Box m={node.tier2_metrics as Record<string, unknown>} />}
      {node.tier3_weights && <Tier3Box m={node.tier3_weights as Record<string, unknown>} />}
      {node.tier4_profile && <Tier4Box m={node.tier4_profile as Record<string, unknown>} rep={(node.repeat_count as number) ?? 1} />}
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

const shp = (v: unknown) => Array.isArray(v) ? (v as unknown[][]).map((x) => `[${x.join("×")}]`).join(" ") : "—";
const bytes = (b?: number | null) => b == null ? "—" : b >= 1 << 30 ? `${(b / (1 << 30)).toFixed(2)} GB` : b >= 1 << 20 ? `${(b / (1 << 20)).toFixed(1)} MB` : `${(b / 1024).toFixed(1)} KB`;

function Tier2Box({ m }: { m: Record<string, unknown> }) {
  return (
    <div className="section">
      <h3>Tier 2 (exact shapes)</h3>
      <div className="kv">
        <span className="k">params</span><span className="v">{human(m.param_count as number)}{m.trainable === false ? " (frozen)" : ""}</span>
        <span className="k">FLOPs</span><span className="v">{human(m.flops as number)}</span>
        <span className="k">in</span><span className="v mono">{shp(m.input_shapes)}</span>
        <span className="k">out</span><span className="v mono">{shp(m.output_shapes)}</span>
        <span className="k">activations</span><span className="v">{bytes(m.activation_bytes_fp16 as number)} (fp16)</span>
        {m.receptive_field != null && <><span className="k">receptive field</span><span className="v">{m.receptive_field as number}px</span></>}
        {m.bound != null && <><span className="k">roofline</span><span className="v"><span className={`bound ${m.bound as string}`}>{m.bound as string}-bound</span></span></>}
      </div>
    </div>
  );
}

const sci = (v: unknown, d = 3) => typeof v !== "number" ? "—" : Math.abs(v) >= 1e-2 && Math.abs(v) < 1e4 ? v.toFixed(d) : v.toExponential(2);

function Tier3Box({ m }: { m: Record<string, unknown> }) {
  const bad = (m.nan_count as number) || (m.inf_count as number);
  return (
    <div className="section">
      <h3>Tier 3 (checkpoint weights)</h3>
      <div className="kv">
        <span className="k">key match</span><span className="v"><span className={`chip ${m.match_status as string}`}>{String(m.match_status ?? "—").replace("_", " ")}</span></span>
        <span className="k">NaN / Inf</span><span className={`v ${bad ? "err" : ""}`}>{String(m.nan_count ?? "—")} / {String(m.inf_count ?? "—")}</span>
        {m.dead_unit_pct != null && <><span className="k">dead units</span><span className={`v ${(m.dead_unit_pct as number) > 0 ? "warn" : ""}`}>{String(m.dead_unit_pct)}%</span></>}
        {m.sparsity_pct != null && <><span className="k">zeros</span><span className="v">{(m.sparsity_pct as number).toFixed(2)}%</span></>}
        <span className="k">L2 norm</span><span className="v">{sci(m.l2_norm)}</span>
        {m.outlier_ratio != null && <><span className="k">outlier ratio</span><span className="v">{sci(m.outlier_ratio, 1)}×</span></>}
        {m.spectral_norm != null && <><span className="k">spectral norm</span><span className="v">{sci(m.spectral_norm)}</span></>}
        {m.effective_rank_ratio != null && <><span className="k">effective rank</span><span className="v">{(m.effective_rank_ratio as number).toFixed(2)}</span></>}
        {m.esd_alpha != null && <><span className="k">ESD α</span><span className="v">{(m.esd_alpha as number).toFixed(2)}</span></>}
        {m.checkpoint_drift_rel != null && <><span className="k">drift</span><span className="v">{sci(m.checkpoint_drift_rel)} (cos {sci(m.checkpoint_cosine, 4)})</span></>}
      </div>
    </div>
  );
}

function Tier4Box({ m, rep }: { m: Record<string, unknown>; rep: number }) {
  const breaks = (m.compile_graph_breaks as string[] | undefined) ?? [];
  return (
    <div className="section">
      <h3>Tier 4 (measured on {String(m.device ?? "device")})</h3>
      <div className="kv">
        {m.fwd_ms != null && <><span className="k">forward</span><span className="v">{sci(m.fwd_ms)} ms{rep > 1 ? ` × ${rep}` : ""}</span></>}
        {m.peak_vram_bytes != null && <><span className="k">activations</span><span className="v">{bytes(m.peak_vram_bytes as number)}</span></>}
        {m.grad_l2_norm != null && <><span className="k">grad norm</span><span className="v">{sci(m.grad_l2_norm)}</span></>}
        {m.dead_activation_pct != null && <><span className="k">dead units</span><span className={`v ${(m.dead_activation_pct as number) >= 50 ? "warn" : ""}`}>{(m.dead_activation_pct as number).toFixed(1)}%</span></>}
        {m.attention_entropy != null && <><span className="k">attn entropy</span><span className="v">{(m.attention_entropy as number).toFixed(3)}</span></>}
        {m.fp16_cosine_vs_fp32 != null && <><span className="k">low-precision cos</span><span className={`v ${(m.fp16_cosine_vs_fp32 as number) < 0.99 ? "warn" : ""}`}>{(m.fp16_cosine_vs_fp32 as number).toFixed(5)}</span></>}
        {m.quant_int8_mse != null && <><span className="k">INT8 rel. MSE</span><span className="v">{sci(m.quant_int8_mse)}</span></>}
      </div>
      {breaks.length > 0 && <div className="warnbox small">torch.compile graph break: {breaks[0]}</div>}
    </div>
  );
}

function RooflineTab({ ir }: { ir: ArchIR }) {
  const project = useStore((s) => s.project);
  const select = useStore((s) => s.select);
  const [hw, setHw] = useState<string | undefined>(undefined);
  const [batch, setBatch] = useState<number | undefined>(undefined);
  const [r, setR] = useState<Roofline | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [ckpt, setCkpt] = useState<Set<string>>(new Set());
  useEffect(() => {
    if (!project) return;
    api.roofline(project, hw, batch).then((x) => { setR(x); setErr(null); }).catch((e) => setErr(String(e)));
  }, [project, hw, batch, ir]);
  if (err) return <div className="empty">{err.includes("Tier 2") ? "The roofline needs Tier 2 (exact shapes). Point ArchLens at a Python environment with your framework: `archlens config --venv …` (add `--framework tf` or `--framework jax` for TensorFlow / JAX models)." : err}</div>;
  if (!r) return <div className="empty">Loading…</div>;
  const top = [...r.blocks].sort((a, b) => b.est_us - a.est_us).slice(0, 14);
  const saved = r.checkpointing.filter((c) => ckpt.has(c.id)).reduce((a, c) => a + c.saved_bytes, 0);
  const extra = r.checkpointing.filter((c) => ckpt.has(c.id)).reduce((a, c) => a + c.recompute_flops, 0);
  const nCompute = r.blocks.filter((b) => b.bound === "compute").length;
  return (
    <>
      <div className="section">
        <h3>Target hardware</h3>
        <select className="select" style={{ width: "100%" }} value={r.hardware.key} onChange={(e) => setHw(e.target.value)}>
          {Object.entries(r.hardware_options).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
        </select>
        <label className="check">batch <input className="select pin" type="number" min={1} value={batch ?? r.batch}
          onChange={(e) => setBatch(Math.max(1, Number(e.target.value) || 1))} /></label>
        <div className="kv">
          <span className="k">ridge</span><span className="v">{r.ridge_flops_per_byte} FLOP/byte</span>
          <span className="k">forward (ideal)</span><span className="v">{r.est_forward_ms.toPrecision(3)} ms</span>
          <span className="k">activations</span><span className="v">{bytes(r.activation_bytes_total)} ({r.precision})</span>
          <span className="k">blocks</span><span className="v">{nCompute} compute-bound · {r.blocks.length - nCompute} memory-bound</span>
        </div>
        <div className="hint">First-order estimate from datasheet peaks; traced at batch {r.traced_batch} and scaled.</div>
      </div>
      <div className="section">
        <h3>Slowest blocks</h3>
        <table className="t"><thead><tr><th>block</th><th>AI</th><th>bound</th><th>µs</th></tr></thead>
          <tbody>{top.map((b) => (
            <tr key={b.id} style={{ cursor: "pointer" }} onClick={() => select(b.id)}>
              <td className="mono" title={b.id}>{b.label}{b.instances > 1 ? ` ×${b.instances}` : ""}</td>
              <td>{b.intensity}</td><td><span className={`bound ${b.bound}`}>{b.bound}</span></td><td>{b.est_us.toPrecision(3)}</td>
            </tr>
          ))}</tbody></table>
      </div>
      <div className="section">
        <h3>Activation checkpointing</h3>
        {r.checkpointing.length === 0 && <div className="hint">No candidate blocks.</div>}
        {r.checkpointing.map((c) => (
          <label key={c.id} className="check" title={c.id}>
            <input type="checkbox" checked={ckpt.has(c.id)} onChange={() => {
              const n = new Set(ckpt); if (n.has(c.id)) n.delete(c.id); else n.add(c.id); setCkpt(n);
            }} />
            <span style={{ flex: 1 }}>{c.label}{c.instances > 1 ? ` ×${c.instances}` : ""}</span>
            <span className="hint" style={{ margin: 0 }}>−{bytes(c.saved_bytes)}</span>
          </label>
        ))}
        {ckpt.size > 0 && <div className="warnbox">Saves ≈ {bytes(saved)} of activation memory for ≈ {human(extra)} extra recompute FLOPs per step.</div>}
      </div>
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
  const meta = useStore((s) => s.meta);
  const nd = ir.diagnostics?.length ?? 0;
  const t2 = ((ir.active_tiers as number[] | undefined) ?? []).includes(2);
  const tabs: [SideTab, string][] = [["node", "Details"], ["recipe", "Recipe"], ["diagnostics", `Issues${nd ? ` (${nd})` : ""}`],
    ...(t2 ? [["roofline", "Roofline"] as [SideTab, string]] : []), ["jobs", "Jobs"], ["git", "Git"]];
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
        {tab === "roofline" && <RooflineTab ir={ir} />}
        {tab === "jobs" && <JobsPanel readOnly={!!meta?.read_only} />}
      </div>
    </aside>
  );
}

export type { IRNode };

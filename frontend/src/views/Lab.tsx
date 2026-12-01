// Lab: results of Tier 3 (weights) and Tier 4 (profiling) jobs.
import { useMemo, useState } from "react";
import { keepListUrl, type RemapEntry, type TensorStat } from "../api";
import { useJobs } from "../jobsStore";
import { useStore } from "../store";

const mb = (b?: number | null) => (b == null ? "—" : b >= 1 << 30 ? `${(b / (1 << 30)).toFixed(2)} GB` : b >= 1 << 20 ? `${(b / (1 << 20)).toFixed(1)} MB` : `${(b / 1024).toFixed(1)} KB`);
const ms = (v?: number | null) => (v == null ? "—" : v < 1 ? `${(v * 1000).toFixed(0)} µs` : `${v.toFixed(2)} ms`);
const sci = (v?: number | null, d = 2) => (v == null ? "—" : Math.abs(v) >= 1e-2 && Math.abs(v) < 1e4 ? v.toFixed(d + 1) : v.toExponential(d));
const shp = (s?: number[] | null) => (s ? `(${s.join(", ")})` : "—");

// ----------------------------------------------------------------------------- small charts (single series, one hue)
function Bars({ rows, fmt, label }: { rows: [string, number][]; fmt: (v: number) => string; label: string }) {
  const max = Math.max(...rows.map((r) => r[1]), 1e-12);
  const [hover, setHover] = useState<number | null>(null);
  return (
    <figure className="chart" aria-label={label}>
      <figcaption>{label}</figcaption>
      <div className="bars" role="table">
        {rows.map(([k, v], i) => (
          <div key={k} role="row" className={`bar-row${hover === i ? " hot" : ""}`} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)}
            title={`${k}: ${fmt(v)}`}>
            <span role="cell" className="bar-k">{k || "(model)"}</span>
            <span role="cell" className="bar-track"><span className="bar-fill" style={{ width: `${Math.max(1, (100 * v) / max)}%` }} /></span>
            <span role="cell" className="bar-v">{fmt(v)}</span>
          </div>
        ))}
      </div>
    </figure>
  );
}

function Line({ pts, xLabel, yFmt, label, xFmt = (v: number) => String(v) }: {
  pts: [number, number][]; xLabel: string; yFmt: (v: number) => string; label: string; xFmt?: (v: number) => string;
}) {
  const [hover, setHover] = useState<number | null>(null);
  if (pts.length < 2) return null;
  const W = 340, H = 140, L = 46, B = 22, T = 10, R = 10;
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y1 = Math.max(...ys) * 1.08 || 1;
  const X = (v: number) => L + ((v - x0) / (x1 - x0 || 1)) * (W - L - R);
  const Y = (v: number) => T + (1 - v / y1) * (H - T - B);
  const d = pts.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join(" ");
  const near = (ev: React.MouseEvent<SVGSVGElement>) => {
    const r = ev.currentTarget.getBoundingClientRect();
    const mx = ((ev.clientX - r.left) / r.width) * W;
    let bi = 0;
    pts.forEach((p, i) => { if (Math.abs(X(p[0]) - mx) < Math.abs(X(pts[bi][0]) - mx)) bi = i; });
    setHover(bi);
  };
  const h = hover != null ? pts[hover] : null;
  return (
    <figure className="chart" aria-label={label}>
      <figcaption>{label}</figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} className="line-chart" onMouseMove={near} onMouseLeave={() => setHover(null)} role="img">
        {[0, 0.5, 1].map((f) => (
          <g key={f}><line x1={L} x2={W - R} y1={Y(y1 * f / 1.08)} y2={Y(y1 * f / 1.08)} className="grid" />
            <text x={L - 4} y={Y(y1 * f / 1.08) + 3} className="axis" textAnchor="end">{yFmt(y1 * f / 1.08)}</text></g>
        ))}
        <text x={L} y={H - 6} className="axis">{xFmt(x0)}</text>
        <text x={W - R} y={H - 6} className="axis" textAnchor="end">{xFmt(x1)} {xLabel}</text>
        <path d={d} className="series" />
        {pts.length <= 40 && pts.map((p, i) => <circle key={i} cx={X(p[0])} cy={Y(p[1])} r={hover === i ? 5 : 4} className="dot" />)}
        {h && <line x1={X(h[0])} x2={X(h[0])} y1={T} y2={H - B} className="cross" />}
      </svg>
      {h && <div className="tip">{xLabel} {xFmt(h[0])}: <b>{yFmt(h[1])}</b></div>}
    </figure>
  );
}

function Heat({ grid, label }: { grid: number[][]; label: string }) {
  const n = grid.length, m = grid[0]?.length ?? 0;
  const [hover, setHover] = useState<[number, number] | null>(null);
  return (
    <figure className="chart" aria-label={label}>
      <figcaption>{label}</figcaption>
      <svg viewBox={`0 0 ${m} ${n}`} className="heat" preserveAspectRatio="xMidYMid meet" onMouseLeave={() => setHover(null)}>
        {grid.map((row, i) => row.map((v, j) => (
          <rect key={`${i}-${j}`} x={j} y={i} width={1} height={1} onMouseEnter={() => setHover([i, j])}
            style={{ fill: `color-mix(in srgb, var(--accent) ${Math.round(Math.sqrt(v) * 100)}%, var(--panel))` }} />
        )))}
      </svg>
      <div className="tip">{hover ? `row ${hover[0]}, col ${hover[1]}: ${grid[hover[0]][hover[1]].toFixed(3)} of max` : "centre-pixel gradient magnitude (√-scaled)"}</div>
    </figure>
  );
}

// ----------------------------------------------------------------------------- weights
const STATUS_LABEL: Record<RemapEntry["status"], string> = {
  exact: "exact", prefix_drift: "renamed", shape_mismatch: "shape mismatch", missing: "missing", orphan: "orphan",
};

function RemapWorkbench() {
  const w = useJobs((s) => s.weights)!;
  const [filter, setFilter] = useState<string>("problems");
  const [copied, setCopied] = useState(false);
  const rows = w.remap.entries.filter((e) => filter === "all" || (filter === "problems" ? e.status !== "exact" : e.status === filter));
  const c = w.remap.counts;
  const copy = async () => {
    try { await navigator.clipboard.writeText(w.remap.code); setCopied(true); setTimeout(() => setCopied(false), 1500); } catch { /* clipboard blocked */ }
  };
  const dl = URL.createObjectURL(new Blob([w.remap.code], { type: "text/x-python" }));
  return (
    <section className="lab-card">
      <h3>Remap Workbench</h3>
      <p className="hint">Checkpoint keys matched against the model ({w.remap.source === "tier2" ? "exact state_dict from Tier 2" : "static estimate from the code"}).
        {Object.keys(w.remap.transform).length > 0 && <> Prefix fix: <code>{JSON.stringify(w.remap.transform)}</code>.</>}</p>
      <div className="chips" role="tablist" aria-label="Filter keys">
        {(["problems", "all", "exact", "prefix_drift", "shape_mismatch", "missing", "orphan"] as const).map((k) => (
          <button key={k} role="tab" aria-selected={filter === k} className={`chip-btn ${filter === k ? "on" : ""} ${k}`} onClick={() => setFilter(k)}>
            {k === "problems" ? "Needs attention" : k === "all" ? "All" : STATUS_LABEL[k]}
            <span className="n">{k === "all" ? w.remap.entries.length : k === "problems" ? w.remap.entries.length - (c.exact ?? 0) : c[k] ?? 0}</span>
          </button>
        ))}
      </div>
      <div className="table-wrap">
        <table className="t remap">
          <thead><tr><th>Checkpoint key</th><th>Model key</th><th>Status</th><th>Shape (ckpt → model)</th><th>Fix</th></tr></thead>
          <tbody>
            {rows.slice(0, 400).map((e, i) => (
              <tr key={i}>
                <td><code>{e.ckpt_key ?? "—"}</code></td><td><code>{e.model_key ?? "—"}</code></td>
                <td><span className={`chip ${e.status}`}>{STATUS_LABEL[e.status]}</span></td>
                <td>{shp(e.ckpt_shape)}{e.status === "shape_mismatch" ? ` → ${shp(e.model_shape)}` : ""}</td>
                <td>{e.fix?.replace(/_/g, " ") ?? ""}</td>
              </tr>
            ))}
            {!rows.length && <tr><td colSpan={5} className="hint">Nothing here: every key matches.</td></tr>}
          </tbody>
        </table>
      </div>
      <div className="code-head"><b>remap_state_dict()</b><span className="spacer" />
        <button className="btn sm" onClick={copy}>{copied ? "Copied" : "Copy"}</button>
        <a className="btn sm" href={dl} download="remap_state_dict.py">Download .py</a></div>
      <pre className="code">{w.remap.code}</pre>
    </section>
  );
}

type Col = { k: keyof TensorStat | "key"; label: string; fmt: (t: TensorStat, key: string) => string };

function HealthTable() {
  const w = useJobs((s) => s.weights)!;
  const select = useStore((s) => s.select);
  const ir = useStore((s) => s.ir);
  const [sort, setSort] = useState<string>("severity");
  const hasDrift = Object.values(w.tensors).some((t) => t.drift_rel != null);
  const rows = useMemo(() => {
    const sev = (t: TensorStat) => (t.nan || t.inf ? 3 : t.dead_units ? 2 : (t.outlier_ratio ?? 0) > 50 ? 1 : 0);
    const list = Object.entries(w.tensors).filter(([, t]) => t.l2 != null || t.error);
    const val = (t: TensorStat, k: string): number => (k === "severity" ? sev(t) * 1e12 + (t.outlier_ratio ?? 0) : (t[k as keyof TensorStat] as number) ?? -1);
    return list.sort((a, b) => val(b[1], sort) - val(a[1], sort));
  }, [w, sort]);
  const nodeOf = (key: string) => {
    const ids = new Set((ir?.nodes ?? []).map((n) => n.id));
    let p = key.split(".").slice(0, -1);
    while (p.length) { const id = p.join("."); if (ids.has(id)) return id; const z = p.map((s) => (/^\d+$/.test(s) ? "0" : s)).join("."); if (ids.has(z)) return z; p = p.slice(0, -1); }
    return null;
  };
  const cols: Col[] = [
    { k: "nan", label: "NaN/Inf", fmt: (t) => (t.nan || t.inf ? `${t.nan ?? 0}/${t.inf ?? 0}` : "0") },
    { k: "dead_unit_pct", label: "Dead units", fmt: (t) => (t.dead_units ? `${t.dead_units} (${t.dead_unit_pct}%)` : t.dead_units === 0 ? "0" : "—") },
    { k: "sparsity_pct", label: "Zeros", fmt: (t) => (t.sparsity_pct == null ? "—" : `${t.sparsity_pct.toFixed(1)}%`) },
    { k: "l2", label: "L2", fmt: (t) => sci(t.l2) },
    { k: "outlier_ratio", label: "Outlier ×", fmt: (t) => sci(t.outlier_ratio, 1) },
    { k: "spectral_norm", label: "σ max", fmt: (t) => sci(t.spectral_norm) },
    { k: "effective_rank_ratio", label: "Eff. rank", fmt: (t) => (t.effective_rank_ratio == null ? "—" : t.effective_rank_ratio.toFixed(2)) },
    { k: "esd_alpha", label: "ESD α", fmt: (t) => (t.esd_alpha == null ? "—" : t.esd_alpha.toFixed(2)) },
    ...(hasDrift ? [{ k: "drift_rel" as const, label: "Drift", fmt: (t: TensorStat) => sci(t.drift_rel) }] : []),
  ];
  return (
    <section className="lab-card">
      <h3>Weight health</h3>
      {w.lite && <p className="warnbox small">No torch environment: shapes only (no NaN, dead-unit or spectral checks).</p>}
      <p className="hint">Click a row to select its layer on the graph. ESD α: heavy-tailed spectra (2–6) are typical of trained layers; above 6 looks under-trained.</p>
      <div className="table-wrap">
        <table className="t health">
          <thead><tr><th><button className="th-btn" onClick={() => setSort("severity")}>Tensor{sort === "severity" ? " ▾" : ""}</button></th><th>Shape</th>
            {cols.map((c) => <th key={c.k}><button className="th-btn" onClick={() => setSort(c.k)}>{c.label}{sort === c.k ? " ▾" : ""}</button></th>)}</tr></thead>
          <tbody>
            {rows.slice(0, 500).map(([k, t]) => {
              const bad = t.nan || t.inf ? "error" : t.dead_units ? "warning" : "";
              return (
                <tr key={k} className={bad} onClick={() => { const n = nodeOf(k); if (n) select(n); }} tabIndex={0}>
                  <td><code>{k}</code>{t.error && <div className="err small">{t.error}</div>}</td><td>{shp(t.shape)}</td>
                  {cols.map((c) => <td key={c.k} className="num">{c.fmt(t, k)}</td>)}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function WeightsLab() {
  const w = useJobs((s) => s.weights);
  if (!w) return <Empty what="weights" />;
  const s = w.summary as Record<string, number | string | boolean>;
  return (
    <div className="lab-grid">
      <section className="lab-card stats">
        <Stat label="Checkpoint" value={String(s.file)} sub={`${String(s.format)} · ${s.tensors} tensors`} />
        <Stat label="NaN / Inf tensors" value={String(s.nonfinite_tensors ?? 0)} tone={Number(s.nonfinite_tensors) ? "error" : "ok"} />
        <Stat label="Tensors with dead units" value={String(s.dead_unit_tensors ?? 0)} tone={Number(s.dead_unit_tensors) ? "warning" : "ok"} />
        <Stat label="Keys matched" value={`${Number(s.keys_exact ?? 0) + Number(s.keys_prefix_drift ?? 0)} / ${w.remap.entries.filter((e) => e.ckpt_key).length}`}
          sub={Number(s.keys_prefix_drift) ? `${s.keys_prefix_drift} after a rename / prefix fix` : "all exact"}
          tone={Number(s.keys_shape_mismatch) || Number(s.keys_missing) || Number(s.keys_orphan) ? "warning" : "ok"} />
      </section>
      <RemapWorkbench />
      <HealthTable />
    </div>
  );
}

// ----------------------------------------------------------------------------- profile
function Stat({ label, value, sub, tone }: { label: string; value: string; sub?: string; tone?: "ok" | "warning" | "error" }) {
  return (
    <div className={`stat ${tone ?? ""}`}>
      <div className="stat-l">{label}</div><div className="stat-v">{value}</div>{sub && <div className="hint">{sub}</div>}
    </div>
  );
}

function Empty({ what }: { what: string }) {
  const setSideTab = useStore((s) => s.setSideTab);
  const setTab = useStore((s) => s.setTab);
  return (
    <div className="centered" style={{ padding: 40 }}>
      <div style={{ textAlign: "center", maxWidth: 420 }}>
        <p>No {what} results yet.</p>
        <button className="btn primary" onClick={() => { setTab("inspect"); setSideTab("jobs"); }}>Open the Jobs panel</button>
      </div>
    </div>
  );
}

function ProfileLab() {
  const p = useJobs((s) => s.profile);
  const pid = useStore((s) => s.project);
  const openSource = useStore((s) => s.openSource);
  const setTab = useStore((s) => s.setTab);
  if (!p) return <Empty what="profiling" />;
  const t = p.payload.tasks;
  const prof = t.profile, batch = t.batch, stress = t.stress, quant = t.quant, comp = t.compile, erf = t.erf;
  const topBy = (obj: Record<string, any> | undefined, key: string, n = 12): [string, number][] =>
    Object.entries(obj ?? {}).filter(([k, v]) => k !== "" && v?.[key] != null && v[key] > 0)
      .map(([k, v]) => [k, v[key] as number] as [string, number]).sort((a, b) => b[1] - a[1]).slice(0, n);
  const leafTimes = (() => {
    const mods = prof?.modules ?? {};
    const names = Object.keys(mods);
    return Object.fromEntries(Object.entries(mods).filter(([k]) => k && !names.some((o) => o.startsWith(k + "."))));
  })();
  const err = (x: any) => x?.error && <div className="err small">{x.error.type}: {x.error.message}</div>;
  return (
    <div className="lab-grid">
      <section className="lab-card stats">
        <Stat label="Device" value={p.payload.device.label} sub={`batch ${p.payload.batch ?? "?"} · ${(p.payload.params / 1e6).toFixed(2)}M params`} />
        {prof && !prof.error && <Stat label="Forward / training step" value={ms(prof.fwd_ms)} sub={`step ${ms(prof.step_ms)} (fwd + bwd)`} />}
        {prof && !prof.error && <Stat label="Peak memory (train step)" value={mb(prof.peak_bytes)} sub={`${mb(prof.resident_bytes)} resident + ${mb(prof.activation_bytes)} during the step`} />}
        {batch && !batch.error && <Stat label="Max batch size" value={batch.max_batch ? `≈ ${batch.max_batch}` : batch.no_oom_up_to ? `≥ ${batch.no_oom_up_to}` : "—"}
          sub={batch.method === "measured" ? "measured with real OOMs" : `extrapolated to ${mb(batch.budget_bytes)} budget`} />}
      </section>
      {prof && (
        <section className="lab-card">
          <h3>Latency & memory</h3>{err(prof)}
          {!prof.error && <div className="charts">
            <Bars label="Slowest layers (forward, per call)" rows={topBy(leafTimes, "fwd_ms")} fmt={ms} />
            <Bars label="Largest activations kept (per call)" rows={topBy(leafTimes, "mem_bytes")} fmt={mb} />
            {prof.timeline?.length > 2 && <Line label="GPU allocator during one step" pts={prof.timeline.map((e: any, i: number) => [i, e.bytes])} xLabel="event" yFmt={mb} />}
          </div>}
          <p className="hint">Per-layer times come from a hooked pass and include hook overhead; totals above are hook-free.</p>
        </section>
      )}
      {batch && (
        <section className="lab-card">
          <h3>Batch size & activation checkpointing</h3>{err(batch)}
          {!batch.error && <>
            <div className="charts">
              <Line label="Step time vs batch" pts={(batch.points ?? []).filter((x: any) => x.ok).map((x: any) => [x.batch, x.step_ms] as [number, number]).sort((a: [number, number], b: [number, number]) => a[0] - b[0])} xLabel="batch" yFmt={ms} />
              <Line label="Peak memory vs batch" pts={(batch.points ?? []).filter((x: any) => x.ok).map((x: any) => [x.batch, x.peak_bytes] as [number, number]).sort((a: [number, number], b: [number, number]) => a[0] - b[0])} xLabel="batch" yFmt={mb} />
            </div>
            {batch.checkpointing?.length > 0 && (
              <table className="t"><thead><tr><th>Checkpoint every block of</th><th>Batch</th><th>Memory saved</th><th>Time overhead</th></tr></thead>
                <tbody>{batch.checkpointing.map((c: any) => (
                  <tr key={c.container}><td><code>{c.container}</code> ({c.blocks} blocks)</td><td>{c.batch ?? "—"}</td>
                    <td className="num">{c.error ? <span className="err small">{c.error}</span> : `${mb(c.memory_saved_bytes)} (${c.base_peak_bytes ? Math.round((100 * c.memory_saved_bytes) / c.base_peak_bytes) : 0}%)`}</td>
                    <td className="num">{c.time_overhead_pct != null ? `${c.time_overhead_pct > 0 ? "+" : ""}${c.time_overhead_pct}%` : "—"}</td></tr>
                ))}</tbody></table>
            )}
          </>}
        </section>
      )}
      {stress && (
        <section className="lab-card">
          <h3>Gradients, dead units & mixed precision</h3>{err(stress)}
          {!stress.error && <>
            <p className="hint">{stress.steps} training steps · loss {stress.losses.map((l: number | null) => (l == null ? "NaN" : l.toFixed(4))).join(" → ")}
              {stress.nonfinite_grads.length ? <span className="err"> · NaN/Inf gradients in {stress.nonfinite_grads.slice(0, 5).join(", ")}
                {stress.nonfinite_grads.length > 5 ? ` and ${stress.nonfinite_grads.length - 5} more` : ""}</span> : " · all gradients finite"}</p>
            <div className="charts">
              <Bars label="Gradient norm by layer (smallest first: vanishing?)" fmt={(v) => sci(v)}
                rows={topBy(stress.modules, "grad_l2", 200).filter(([k]) => !Object.keys(stress.modules).some((o) => o.startsWith(k + "."))).reverse().slice(0, 12)} />
              <Bars label="Dead activation units" rows={topBy(stress.modules, "dead_activation_pct")} fmt={(v) => `${v.toFixed(1)}%`} />
              <Bars label={`${stress.amp_dtype} divergence vs fp32 (1 − cosine)`} fmt={(v) => sci(v)}
                rows={Object.entries(stress.modules as Record<string, any>).filter(([k, v]) => k && v.amp_cosine != null)
                  .map(([k, v]) => [k, Math.max(0, 1 - v.amp_cosine)] as [string, number]).sort((a, b) => b[1] - a[1]).slice(0, 12)} />
              {topBy(stress.modules, "attention_entropy").length > 0 &&
                <Bars label="Attention entropy (1 = uniform, 0 = one-hot)" rows={topBy(stress.modules, "attention_entropy")} fmt={(v) => v.toFixed(3)} />}
            </div>
          </>}
        </section>
      )}
      {quant && (
        <section className="lab-card">
          <h3>Quantization sensitivity</h3>{err(quant)}
          {!quant.error && <>
            <p className="hint">Output error when one layer at a time is fake-quantized (relative MSE; safe below {quant.threshold}).
              {quant.combined_int8_mse != null && <> All INT8-safe layers together: {sci(quant.combined_int8_mse)}.</>}</p>
            <div className="code-head"><b>Keep-list</b> <span className="hint">INT4 {quant.keep_list.int4.length} · INT8 {quant.keep_list.int8.length} · high precision {quant.keep_list.keep_high_precision.length}</span>
              <span className="spacer" />{pid && <><a className="btn sm" href={keepListUrl(pid, "json")}>JSON</a><a className="btn sm" href={keepListUrl(pid, "yaml")}>YAML</a></>}</div>
            <div className="table-wrap"><table className="t"><thead><tr><th>Layer</th><th>Params</th><th>INT8</th><th>INT4</th><th>FP8</th><th>Verdict</th></tr></thead>
              <tbody>{Object.entries(quant.layers as Record<string, any>).sort((a, b) => (b[1].int8_mse ?? 0) - (a[1].int8_mse ?? 0)).slice(0, 200).map(([k, r]) => {
                const v = quant.keep_list.int4.includes(k) ? "INT4" : quant.keep_list.int8.includes(k) ? "INT8" : "keep fp16/bf16";
                return <tr key={k}><td><code>{k}</code></td><td className="num">{r.params.toLocaleString()}</td><td className="num">{sci(r.int8_mse)}</td>
                  <td className="num">{sci(r.int4_mse)}</td><td className="num">{sci(r.fp8_mse)}</td><td><span className={`chip ${v.startsWith("keep") ? "warning" : "ok"}`}>{v}</span></td></tr>;
              })}</tbody></table></div>
          </>}
        </section>
      )}
      {comp && (
        <section className="lab-card">
          <h3>torch.compile & ONNX</h3>{err(comp)}
          {comp.explain_error ? <div className="err small">{comp.explain_error}</div> : !comp.error && (
            <p>{comp.graph_count} graph{comp.graph_count === 1 ? "" : "s"}, <b>{comp.graph_break_count}</b> graph break{comp.graph_break_count === 1 ? "" : "s"}.</p>)}
          {(comp.breaks ?? []).map((b: any, i: number) => {
            const f = [...(b.frames ?? [])].reverse()[0];
            return <div key={i} className="break"><div>{b.reason}</div>{f && <button className="link" onClick={() => {
              openSource(relPath(f.file), f.line); setTab("inspect");
            }}>{f.file.split("/").slice(-2).join("/")}:{f.line}</button>}</div>;
          })}
          {comp.onnx && <p className="hint">ONNX: {comp.onnx.ok ? `exported (${comp.onnx.exporter}, opset ${comp.onnx.opset ?? "?"}, ${comp.onnx.nodes ?? "?"} nodes, ${mb(comp.onnx.bytes)})` : <span className="err">{comp.onnx.error}</span>}
            {comp.onnx.ort && comp.onnx.max_abs_diff != null && <> · onnxruntime max |Δ| = {sci(comp.onnx.max_abs_diff)}</>}
            {comp.onnx.ok && comp.onnx.ort === false && <> · onnxruntime not installed</>}</p>}
        </section>
      )}
      {erf && (
        <section className="lab-card">
          <h3>Effective receptive field</h3>{err(erf)}
          {erf.skipped ? <p className="hint">{erf.skipped}.</p> : !erf.error && <div className="charts">
            <Heat grid={erf.heatmap} label={`Input pixels that move the centre of ${erf.feature_module || "the output"}`} />
            <div><p>{erf.area_px} of {erf.input_size[0] * erf.input_size[1]} input pixels ({Math.round(erf.area_frac * 100)}%) have ≥1% of the peak influence;
              extent {erf.extent?.join(" × ")} px on a {erf.input_size.join(" × ")} input.</p>
              <p className="hint">A random-init network shows its architectural ERF; load trained weights in the Jobs panel to see the learned one.</p></div>
          </div>}
        </section>
      )}
    </div>
  );
}

function relPath(abs: string): string {
  const ir = useStore.getState().ir;
  const files = new Set((ir?.nodes ?? []).map((n) => n.source_forward?.file).filter(Boolean) as string[]);
  for (const f of files) if (abs.endsWith("/" + f)) return f;
  return abs.split("/").slice(-1)[0];
}

export function Lab() {
  const [sub, setSub] = useState<"weights" | "profile">(useJobs.getState().profile && !useJobs.getState().weights ? "profile" : "weights");
  const w = useJobs((s) => s.weights), p = useJobs((s) => s.profile);
  return (
    <div className="lab">
      <div className="lab-tabs" role="tablist" aria-label="Lab sections">
        <button role="tab" aria-selected={sub === "weights"} className={sub === "weights" ? "active" : ""} onClick={() => setSub("weights")}>Weights {w ? "" : "·"}</button>
        <button role="tab" aria-selected={sub === "profile"} className={sub === "profile" ? "active" : ""} onClick={() => setSub("profile")}>Profile {p ? "" : "·"}</button>
      </div>
      <div className="lab-body">{sub === "weights" ? <WeightsLab /> : <ProfileLab />}</div>
    </div>
  );
}

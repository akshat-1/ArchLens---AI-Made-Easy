// "Jobs" side tab: launch Tier 3 (weights) / Tier 4 (profiling) jobs, watch progress, cancel.
import { useEffect, useState } from "react";
import { api, type FsListing, type Job } from "../api";
import { useJobs } from "../jobsStore";
import { useStore } from "../store";

const TASKS: [string, string, string][] = [
  ["profile", "Latency & memory", "warmed-up forward/backward time per layer, peak memory"],
  ["batch", "Max batch size", "largest batch that fits + activation-checkpointing trade-off"],
  ["stress", "Gradients & AMP", "3 real training steps: gradient flow, dead units, bf16/fp16 drift"],
  ["quant", "Quantization", "INT8 / INT4 / FP8 sensitivity per layer -> keep-list"],
  ["compile", "Compile & ONNX", "torch.compile graph breaks, ONNX export + onnxruntime check"],
  ["erf", "Receptive field", "effective receptive field heatmap (image models)"],
];

const fmtS = (s: number | null) => (s == null ? "" : s < 1 ? `${Math.round(s * 1000)} ms` : `${s.toFixed(1)} s`);

export function FilePicker({ kind, onPick, onClose, start }: {
  kind: "weights" | "py"; onPick: (path: string) => void; onClose: () => void; start?: string;
}) {
  const [l, setL] = useState<FsListing | null>(null);
  const [path, setPath] = useState(start ?? "");
  const [err, setErr] = useState<string | null>(null);
  const go = async (p?: string) => {
    try { const x = await api.browse(p, kind); setL(x); setPath(x.path); setErr(null); } catch (e) { setErr(String(e instanceof Error ? e.message : e)); }
  };
  useEffect(() => { go(start); }, []); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <div className="modal-back" role="dialog" aria-modal="true" aria-label="Choose a file" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <div className="modal open-model" style={{ width: "min(640px, 100%)" }}>
        <div className="modal-head"><b>Choose a checkpoint</b><span className="hint">.safetensors, .pt, .pth, .ckpt, .bin, .onnx</span><span className="spacer" />
          <button className="btn" onClick={onClose}>Close</button></div>
        <div className="modal-body" style={{ display: "grid", gap: 8, minHeight: 360 }}>
          <div className="om-path">
            <button className="btn" aria-label="Parent folder" disabled={!l?.parent} onClick={() => l?.parent && go(l.parent)}>↑</button>
            <input value={path} onChange={(e) => setPath(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter") go(path); }} spellCheck={false} aria-label="Folder path" />
            <button className="btn" onClick={() => go(path)}>Go</button>
          </div>
          <ul className="om-list" role="listbox" aria-label="Folder contents">
            {l?.entries.map((e) => {
              const full = `${l.path.replace(/\/$/, "")}/${e.name}`;
              return (
                <li key={e.name} role="option" aria-selected={false} tabIndex={0} className={e.kind}
                  onClick={() => (e.kind === "dir" ? go(full) : onPick(full))}
                  onKeyDown={(ev) => { if (ev.key === "Enter") (e.kind === "dir" ? go(full) : onPick(full)); }}>
                  <span className="ic">{e.kind === "dir" ? "▸" : "◆"}</span><span className="nm">{e.name}</span>
                  {e.size != null && <span className="sz">{e.size > 1 << 20 ? `${(e.size / (1 << 20)).toFixed(1)} MB` : `${(e.size / 1024).toFixed(1)} KB`}</span>}
                </li>
              );
            })}
            {l && !l.entries.length && <li className="empty">No folders or checkpoints here.</li>}
          </ul>
          {err && <div className="err om-err">{err}</div>}
        </div>
      </div>
    </div>
  );
}

function JobRow({ job }: { job: Job }) {
  const cancel = useJobs((s) => s.cancel);
  const logs = useJobs((s) => s.logs[job.id]);
  const live = job.status === "running" || job.status === "queued";
  return (
    <div className={`job ${job.status}`}>
      <div className="job-head">
        <b className="job-title" title={job.title}>{job.title}</b>
        <span className={`chip ${job.status}`}>{job.cached ? "cached" : job.status}</span>
      </div>
      {live && (
        <div className="bar" role="progressbar" aria-valuenow={job.pct} aria-valuemin={0} aria-valuemax={100} aria-label={`${job.title} progress`}>
          <span style={{ width: `${Math.max(3, job.pct)}%` }} />
        </div>
      )}
      <div className="job-meta">
        <span className="hint">{live ? job.msg || "waiting for a free slot…" : fmtS(job.duration_s)}</span>
        <span className="spacer" />
        {live && <button className="btn sm" onClick={() => cancel(job.id)}>Cancel</button>}
      </div>
      {job.error && <div className="err small">{job.error}</div>}
      {logs?.length ? <div className="hint small">{logs.slice(-2).join(" · ")}</div> : null}
    </div>
  );
}

export function JobsPanel({ readOnly }: { readOnly: boolean }) {
  const pid = useStore((s) => s.project);
  const ir = useStore((s) => s.ir);
  const setTab = useStore((s) => s.setTab);
  const { jobs, load, submit, error } = useJobs();
  const weights = useJobs((s) => s.weights);
  const [w, setW] = useState("");
  const [before, setBefore] = useState("");
  const [compare, setCompare] = useState(false);
  const [unsafe, setUnsafe] = useState(false);
  const [picker, setPicker] = useState<null | "w" | "b">(null);
  const [tasks, setTasks] = useState<Set<string>>(new Set(["profile", "batch", "stress"]));
  const [device, setDevice] = useState("auto");
  const [useWeights, setUseWeights] = useState(true);
  const brokenWeights = Number(weights?.summary.nonfinite_tensors ?? 0) > 0;

  useEffect(() => { if (pid) load(pid); }, [pid, load]);
  useEffect(() => { setUseWeights(!brokenWeights); }, [brokenWeights, weights?.path]);
  if (!pid || !ir) return null;
  const t2 = (ir.active_tiers as number[] | undefined)?.includes(2);
  const running = jobs.some((j) => j.status === "running" || j.status === "queued");

  const runWeights = () => submit(pid, "weights", {
    weights: w, ...(compare && before ? { weights_before: before } : {}), allow_unsafe_pickle: unsafe,
  });
  const runProfile = () => submit(pid, "profile", {
    tasks: [...tasks], device,
    ...(useWeights && weights ? { weights: weights.path, weights_transform: weights.remap.transform } : {}),
  });

  return (
    <div className="jobs">
      {readOnly && <div className="warnbox">Read-only session: jobs are disabled.</div>}
      <section>
        <h4>Check weights <span className="tag">Tier 3</span></h4>
        <p className="hint">NaN/Inf, dead units, outliers, spectral stats, and a key remap against this model.</p>
        <div className="row-in">
          <input value={w} onChange={(e) => setW(e.target.value)} placeholder="path/to/checkpoint.safetensors" spellCheck={false} aria-label="Checkpoint path" />
          <button className="btn" onClick={() => setPicker("w")} disabled={readOnly}>Browse…</button>
        </div>
        <label className="check"><input type="checkbox" checked={compare} onChange={(e) => setCompare(e.target.checked)} /> compare with an earlier checkpoint (drift)</label>
        {compare && (
          <div className="row-in">
            <input value={before} onChange={(e) => setBefore(e.target.value)} placeholder="earlier checkpoint" spellCheck={false} aria-label="Earlier checkpoint path" />
            <button className="btn" onClick={() => setPicker("b")} disabled={readOnly}>Browse…</button>
          </div>
        )}
        <label className="check" title="Plain .pt files load with weights_only=True. Only allow this for files you trust.">
          <input type="checkbox" checked={unsafe} onChange={(e) => setUnsafe(e.target.checked)} /> allow unsafe pickle (runs code from the file)
        </label>
        <button className="btn primary" disabled={readOnly || !w.trim()} onClick={runWeights}>Check weights</button>
      </section>
      <section>
        <h4>Profile on hardware <span className="tag">Tier 4</span></h4>
        {!t2 && <p className="warnbox small">Needs Tier 2 (a torch environment and traceable forward inputs).</p>}
        <div className="tasks">
          {TASKS.map(([id, label, hint]) => (
            <label key={id} className="check task" title={hint}>
              <input type="checkbox" checked={tasks.has(id)} onChange={(e) => {
                const n = new Set(tasks); if (e.target.checked) n.add(id); else n.delete(id); setTasks(n);
              }} />
              <span><b>{label}</b><span className="hint"> {hint}</span></span>
            </label>
          ))}
        </div>
        <div className="row-in">
          <label className="hint" htmlFor="dev">Device</label>
          <select id="dev" className="select" value={device} onChange={(e) => setDevice(e.target.value)}>
            <option value="auto">auto (GPU if available)</option><option value="cuda">cuda</option><option value="cpu">cpu</option><option value="mps">mps</option>
          </select>
        </div>
        {weights && (
          <label className="check"><input type="checkbox" checked={useWeights} onChange={(e) => setUseWeights(e.target.checked)} /> use the checked weights ({String(weights.summary.file)})
            {brokenWeights && <span className="warn-text"> · contains NaN/Inf, so results will be NaN</span>}</label>
        )}
        <button className="btn primary" disabled={readOnly || !t2 || !tasks.size} onClick={runProfile}>Run {tasks.size} task{tasks.size === 1 ? "" : "s"}</button>
      </section>
      {error && <div className="err small">{error}</div>}
      <section>
        <h4>Jobs {running && <span className="tag accent">running</span>}<span className="spacer" />
          <button className="btn sm" onClick={() => setTab("lab")}>Open Lab →</button></h4>
        {!jobs.length && <p className="hint">No jobs yet.</p>}
        {jobs.map((j) => <JobRow key={j.id} job={j} />)}
      </section>
      {picker && <FilePicker kind="weights" onClose={() => setPicker(null)}
        onPick={(p) => { if (picker === "w") setW(p); else setBefore(p); setPicker(null); }} />}
    </div>
  );
}

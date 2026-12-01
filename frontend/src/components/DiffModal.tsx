import type { VerifyResponse } from "../api";
import type { StageResult } from "../types/ir";

const ICON: Record<string, string> = { passed: "✓", failed: "✕", warning: "!", skipped: "–" };
const mb = (b?: number | null) => (b == null ? "—" : b >= 1 << 30 ? `${(b / (1 << 30)).toFixed(2)} GB` : `${(b / (1 << 20)).toFixed(1)} MB`);
const num = (n?: number | null) => (n == null ? "—" : n.toLocaleString());

export function StageChips({ stages }: { stages: StageResult[] }) {
  return (
    <span className="stages">
      {stages.map((s) => (
        <span key={s.stage} className={`stage ${s.status}`} title={`${s.stage}. ${s.name}: ${s.status}\n${(s.messages ?? []).join("\n")}`}>
          {ICON[s.status as string]} {s.name.replace("_", " ")}
        </span>
      ))}
    </span>
  );
}

function DiffText({ text }: { text: string }) {
  return (
    <pre className="diff">
      {text.split("\n").map((ln, i) => (
        <div key={i} className={ln.startsWith("+++") || ln.startsWith("---") ? "diff-file" : ln.startsWith("+") ? "diff-add"
          : ln.startsWith("-") ? "diff-del" : ln.startsWith("@@") ? "diff-hunk" : undefined}>{ln || " "}</div>
      ))}
    </pre>
  );
}

export function DiffModal({ res, busy, readOnly, onApply, onClose, onBenchmark, benchmarked }: {
  res: VerifyResponse | null; busy: boolean; readOnly: boolean; onApply: () => void; onClose: () => void;
  onBenchmark?: () => void; benchmarked?: boolean;
}) {
  const r = res?.report;
  const d = r?.deltas;
  return (
    <div className="modal-back" role="dialog" aria-modal="true" aria-label="Verify and save">
      <div className="modal wide">
        <div className="modal-head">
          <b>Verify &amp; Save</b>
          {r && <span className={`badge ${r.ok ? "ok" : "error"}`}>{r.ok ? "all checks passed" : "blocked: nothing will be written"}</span>}
          <span className="spacer" />
          <button className="btn" onClick={onClose}>Close</button>
        </div>
        {!r ? <div className="centered" style={{ padding: 40 }}>{busy ? (benchmarked
          ? "Verifying, then running a real training step on the current and the edited code…"
          : "Running the 5-stage verification on a shadow copy…") : "—"}</div> : (
          <div className="modal-body">
            <div className="stage-list">
              {(r.stages ?? []).map((s) => (
                <div key={s.stage} className={`stage-row ${s.status}`}>
                  <span className="ic">{ICON[s.status as string]}</span>
                  <div><b>{s.stage}. {s.name.replace("_", " ")}</b>
                    {(s.messages ?? []).map((m, i) => <div key={i} className="msg">{m}</div>)}
                  </div>
                </div>
              ))}
            </div>
            {d && (
              <table className="t" style={{ margin: "10px 0" }}>
                <tbody>
                  <tr><th>Parameters</th><td>{num(d.params_before as number)} → {num(d.params_after as number)}</td></tr>
                  <tr><th>Training VRAM (est.)</th><td>{mb(d.vram_bytes_before as number)} → {mb(d.vram_bytes_after as number)}</td></tr>
                  {(d.lints_added?.length ?? 0) > 0 && <tr><th>New lints</th><td>{d.lints_added!.join(", ")}</td></tr>}
                  {(d.lints_resolved?.length ?? 0) > 0 && <tr><th>Resolved lints</th><td>{d.lints_resolved!.join(", ")}</td></tr>}
                </tbody>
              </table>
            )}
            {(r.dirty_files?.length ?? 0) > 0 && (
              <div className="warnbox">Uncommitted git changes in {r.dirty_files!.join(", ")}. ArchLens snapshots the files
                before writing, but committing first gives you a clean undo point.</div>
            )}
            {(r.diffs ?? []).map((f) => <DiffText key={f.file} text={f.unified_diff} />)}
          </div>
        )}
        <div className="modal-foot">
          <span className="hint">Writes are atomic (os.replace) with a snapshot in .archlens/history for one-click revert.</span>
          <span className="spacer" />
          {onBenchmark && r?.ok && !benchmarked && (
            <button className="btn" onClick={onBenchmark} disabled={busy}
              title="Time a real forward+backward step and measure peak memory on the current vs the edited code (Tier 4)">
              Run empirical benchmark</button>
          )}
          <button className="btn" onClick={onClose}>Cancel</button>
          <button className="btn primary" disabled={!r?.ok || busy || readOnly} onClick={onApply}
            title={readOnly ? "read-only demo session" : undefined}>{busy && r ? "Writing…" : "Apply changes"}</button>
        </div>
      </div>
    </div>
  );
}

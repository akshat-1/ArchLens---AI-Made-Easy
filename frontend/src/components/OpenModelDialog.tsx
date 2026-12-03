// "Open model…": browse local folders, pick a .py file and the nn.Module class to analyze.
import { useCallback, useEffect, useState } from "react";
import { api, type FsListing, type ModelFile } from "../api";
import { useStore } from "../store";

const kb = (n?: number) => (n == null ? "" : n < 1024 ? `${n} B` : `${(n / 1024).toFixed(1)} KB`);

export function OpenModelDialog({ onClose }: { onClose: () => void }) {
  const openModel = useStore((s) => s.openModel);
  const [listing, setListing] = useState<FsListing | null>(null);
  const [pathInput, setPathInput] = useState("");
  const [file, setFile] = useState<ModelFile | null>(null);
  const [cls, setCls] = useState<string | null>(null);
  const [root, setRoot] = useState("");
  const [tier, setTier] = useState<"auto" | "1" | "2">("auto");
  const [showAll, setShowAll] = useState(false);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const go = useCallback(async (path?: string) => {
    setErr(null);
    try {
      const l = await api.browse(path);
      setListing(l);
      setPathInput(l.path);
    } catch (e) {
      setErr(String(e instanceof Error ? e.message : e));
    }
  }, []);

  const pickFile = useCallback(async (path: string, rootOverride?: string) => {
    setErr(null);
    setBusy(true);
    try {
      const f = await api.modelFile(path, rootOverride);
      setFile(f);
      setRoot(f.root);
      setCls(f.suggested);
      setShowAll(!f.classes.some((c) => c.is_module));
    } catch (e) {
      setErr(String(e instanceof Error ? e.message : e));
      setFile(null);
    } finally {
      setBusy(false);
    }
  }, []);

  useEffect(() => { go(); }, [go]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") onClose(); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const submitPath = async () => {
    const p = pathInput.trim();
    if (!p) return;
    if (p.endsWith(".py")) await pickFile(p);
    else await go(p);
  };

  const open = async (asFolder: boolean) => {
    setBusy(true);
    setErr(null);
    try {
      if (asFolder && listing) await openModel({ path: listing.path, tier });
      else if (file) await openModel({ path: file.file, root, class_name: cls, tier });
    } catch (e) {
      setErr(String(e instanceof Error ? e.message : e));
    } finally {
      setBusy(false);
    }
  };

  const classes = file ? file.classes.filter((c) => showAll || c.is_module) : [];
  return (
    <div className="modal-back" role="dialog" aria-modal="true" aria-label="Open model" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <div className="modal wide open-model">
        <div className="modal-head">
          <b>Open model</b>
          <span className="hint">Pick a model .py file, then the class to analyze. Nothing in the folder is modified.</span>
          <span className="spacer" />
          <button className="btn" onClick={onClose}>Close</button>
        </div>
        <div className="modal-body om-body">
          <div className="om-browse">
            <div className="om-path">
              <button className="btn" disabled={!listing?.parent} onClick={() => listing?.parent && go(listing.parent)} title="Parent folder" aria-label="Parent folder">↑</button>
              <button className="btn" onClick={() => listing && go(listing.home)} title="Home folder" aria-label="Home folder">~</button>
              <input value={pathInput} onChange={(e) => setPathInput(e.target.value)} spellCheck={false}
                onKeyDown={(e) => { if (e.key === "Enter") submitPath(); }} aria-label="Folder or file path"
                placeholder="/path/to/repo or /path/to/model.py" />
              <button className="btn" onClick={submitPath}>Go</button>
            </div>
            <ul className="om-list" role="listbox" aria-label="Folder contents">
              {listing?.entries.map((e) => {
                const full = `${listing.path.replace(/\/$/, "")}/${e.name}`;
                const sel = file?.file === full;
                return (
                  <li key={e.name} role="option" aria-selected={sel} className={`${e.kind}${sel ? " sel" : ""}`}
                    tabIndex={0} onClick={() => (e.kind === "dir" ? go(full) : pickFile(full))}
                    onKeyDown={(ev) => { if (ev.key === "Enter") (e.kind === "dir" ? go(full) : pickFile(full)); }}>
                    <span className="ic">{e.kind === "dir" ? "▸" : "py"}</span>
                    <span className="nm">{e.name}</span>
                    {e.package && <span className="tag">package</span>}
                    {e.kind === "py" && <span className="sz">{kb(e.size)}</span>}
                  </li>
                );
              })}
              {listing && !listing.entries.length && <li className="empty">No folders or .py files here.</li>}
              {listing?.truncated && <li className="empty">List truncated: type a path above to narrow down.</li>}
            </ul>
          </div>
          <div className="om-pick">
            {!file ? (
              <div className="om-empty">
                <p>Select a <code>.py</code> file on the left to list its model classes.</p>
                <p className="hint">Or open the current folder as a whole repo: ArchLens then picks the top-level model itself.</p>
              </div>
            ) : (
              <>
                <div className="om-file"><b>{file.rel}</b></div>
                <div className="om-classes" role="radiogroup" aria-label="Model class">
                  {classes.map((c) => (
                    <label key={c.name} className={`om-class${cls === c.name ? " sel" : ""}${c.is_module ? "" : " dim"}`}>
                      <input type="radio" name="om-cls" checked={cls === c.name} onChange={() => setCls(c.name)} />
                      <span>
                        <b>{c.name}</b>{c.name === file.suggested && <span className="tag accent">suggested</span>}
                        <span className="hint"> line {c.line} · {c.bases.join(", ") || "object"}</span>
                        {c.doc && <div className="hint">{c.doc}</div>}
                      </span>
                    </label>
                  ))}
                  {!classes.length && <div className="hint">No nn.Module classes in this file.</div>}
                </div>
                {file.classes.some((c) => !c.is_module) && (
                  <label className="hint om-all"><input type="checkbox" checked={showAll} onChange={(e) => setShowAll(e.target.checked)} /> show non-module classes too</label>
                )}
                <label className="row om-root">
                  <span>Repo root: put on <code>sys.path</code> for imports; <code>.archlens.toml</code> is read from here</span>
                  <input value={root} onChange={(e) => setRoot(e.target.value)} spellCheck={false}
                    onBlur={() => { if (root && root !== file.root) pickFile(file.file, root); }} />
                </label>
              </>
            )}
            <label className="row om-tier">
              Analysis tier
              <select className="select" value={tier} onChange={(e) => setTier(e.target.value as typeof tier)}>
                <option value="auto">auto (exact shapes if a torch env is configured)</option>
                <option value="1">1: static only (no code is run)</option>
                <option value="2">2: exact shapes (no data)</option>
              </select>
            </label>
            {err && <div className="err om-err">{err}</div>}
          </div>
        </div>
        <div className="modal-foot">
          <button className="btn" disabled={!listing || busy} onClick={() => open(true)}
            title="Analyze the whole folder and let ArchLens choose the model class">Open this folder</button>
          <span className="spacer" />
          <button className="btn" onClick={onClose}>Cancel</button>
          <button className="btn primary" disabled={!file || !cls || busy} onClick={() => open(false)}>
            {busy ? "Opening…" : cls ? `Open ${cls}` : "Open"}
          </button>
        </div>
      </div>
    </div>
  );
}

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, download, type ExportReq, type Overrides } from "../api";
import { useStore } from "../store";
import type { ArchIR } from "../types/ir";

type Settings = Omit<ExportReq, "format" | "dpi">;
const DEFAULTS: Settings = { level: "macro", theme: "neurips_pastel", font: "sans", direction: "TB", show_clutter: false, show_shapes: false, zoom: "auto" };
const LS_KEY = "archlens.paper.settings";

function loadSettings(): Settings {
  try { return { ...DEFAULTS, ...JSON.parse(localStorage.getItem(LS_KEY) ?? "{}") }; } catch { return DEFAULTS; }
}

function Seg<T extends string>({ value, options, onChange }: { value: T; options: [T, string][]; onChange: (v: T) => void }) {
  return <div className="seg">{options.map(([v, l]) => <button key={v} className={value === v ? "active" : ""} onClick={() => onChange(v)}>{l}</button>)}</div>;
}

async function rasterize(svgText: string, dpi: number): Promise<Blob> {
  const doc = new DOMParser().parseFromString(svgText, "image/svg+xml");
  const svg = doc.documentElement;
  const [, , w, h] = (svg.getAttribute("viewBox") ?? "0 0 100 100").split(/\s+/).map(Number);
  const scale = dpi / 72;
  svg.setAttribute("width", String(w * scale));
  svg.setAttribute("height", String(h * scale));
  const url = URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(svg)], { type: "image/svg+xml" }));
  try {
    const img = new Image();
    await new Promise<void>((res, rej) => { img.onload = () => res(); img.onerror = () => rej(new Error("SVG raster failed")); img.src = url; });
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(w * scale); canvas.height = Math.round(h * scale);
    const ctx = canvas.getContext("2d")!;
    ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    return await new Promise<Blob>((res, rej) => canvas.toBlob((b) => (b ? res(b) : rej(new Error("toBlob failed"))), "image/png"));
  } finally { URL.revokeObjectURL(url); }
}

export function PaperStudio({ ir }: { ir: ArchIR }) {
  const project = useStore((s) => s.project)!;
  const readOnly = useStore((s) => s.meta?.read_only ?? false);
  const [st, setSt] = useState<Settings>(loadSettings);
  const [svg, setSvg] = useState<string>("");
  const [ov, setOv] = useState<Overrides | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [zoomPct, setZoomPct] = useState(100);
  const sheet = useRef<HTMLDivElement>(null);
  const name = ((ir.model_meta?.class_name as string | undefined) ?? "architecture").toLowerCase();

  const blocks = useMemo(() => {
    const kids = new Map<string, number>();
    for (const n of ir.nodes ?? []) if (n.parent_group_id) kids.set(n.parent_group_id as string, (kids.get(n.parent_group_id as string) ?? 0) + 1);
    return (ir.nodes ?? []).filter((n) => n.kind === "module" && kids.has(n.id)).map((n) => n.id);
  }, [ir]);

  useEffect(() => { try { localStorage.setItem(LS_KEY, JSON.stringify(st)); } catch { /* storage unavailable */ } }, [st]);
  useEffect(() => { api.overrides(project).then(setOv).catch(() => setOv({ version: 1, labels: {}, hidden: [], settings: {} })); }, [project]);

  const refresh = useCallback(async () => {
    setBusy(true); setErr(null);
    try {
      const blob = await api.export(project, { ...st, format: "svg" });
      setSvg(await blob.text());
    } catch (e) { setErr(String(e)); } finally { setBusy(false); }
  }, [project, st]);
  useEffect(() => { refresh(); }, [refresh, ov]);

  const saveOv = async (next: Overrides) => {
    if (readOnly) { setErr("This session is read-only (demo). Run `archlens inspect <repo>` to edit labels."); return; }
    try { setOv(await api.saveOverrides(project, next)); } catch (e) { setErr(String(e)); }
  };

  const onDblClick = (e: React.MouseEvent) => {
    const g = (e.target as Element).closest("g[data-node-id]");
    if (!g || !ov) return;
    const id = g.getAttribute("data-node-id")!;
    const current = ov.labels[id] ?? g.querySelector("text")?.textContent?.replace(/ ×\d+$/, "") ?? id;
    const label = window.prompt(`Display label for ${id} (figure only, code is unchanged). Empty = reset.`, current);
    if (label === null) return;
    const labels = { ...ov.labels };
    if (label.trim()) labels[id] = label.trim(); else delete labels[id];
    saveOv({ ...ov, labels });
  };

  const doExport = async (format: ExportReq["format"], dpi?: number) => {
    setErr(null);
    try {
      if (format === "png") {
        download(await rasterize(svg, dpi ?? 300), `${name}_${dpi}dpi.png`);
        return;
      }
      const blob = await api.export(project, { ...st, format, dpi });
      download(blob, `${name}.${format}`);
    } catch (e) { setErr(String(e)); }
  };

  const set = <K extends keyof Settings>(k: K, v: Settings[K]) => setSt((s) => ({ ...s, [k]: v }));
  const labelEntries = Object.entries(ov?.labels ?? {});

  return (
    <div className="paper">
      <div className="paper-controls">
        <label className="row">Abstraction
          <Seg value={st.level} onChange={(v) => set("level", v)} options={[["macro", "Macro"], ["module", "Module"], ["op", "Detailed op"]]} />
        </label>
        {st.level === "macro" && (
          <label className="row">Zoom callout
            <select className="select" value={st.zoom ?? "none"} onChange={(e) => set("zoom", e.target.value === "none" ? null : e.target.value)}>
              <option value="auto">Auto (first repeated block)</option>
              <option value="none">None</option>
              {blocks.map((b) => <option key={b} value={b}>{b}</option>)}
            </select>
          </label>
        )}
        <label className="row">Journal preset
          <Seg value={st.theme} onChange={(v) => set("theme", v)} options={[["neurips_pastel", "Pastel"], ["okabe_ito", "Okabe-Ito"], ["grayscale", "Grayscale"]]} />
        </label>
        <label className="row">Typography
          <Seg value={st.font} onChange={(v) => set("font", v)} options={[["sans", "Sans-serif"], ["serif", "Academic serif"]]} />
        </label>
        <label className="row">Flow
          <Seg value={st.direction} onChange={(v) => set("direction", v)} options={[["TB", "Top → bottom"], ["LR", "Left → right"]]} />
        </label>
        <div className="row" style={{ marginBottom: 12 }}>
          <label className="check"><input type="checkbox" checked={!st.show_clutter} onChange={(e) => set("show_clutter", !e.target.checked)} />Hide Dropout / Identity / Reshape / Contiguous</label>
          <label className="check"><input type="checkbox" checked={st.show_shapes} onChange={(e) => set("show_shapes", e.target.checked)} />Edge dimension labels (Tier 2)</label>
        </div>
        <label className="row">Export</label>
        <div className="exports">
          <button className="btn primary" onClick={() => doExport("pdf")}>PDF</button>
          <button className="btn" onClick={() => doExport("svg")}>SVG</button>
          <button className="btn" onClick={() => doExport("png", 300)}>PNG 300 DPI</button>
          <button className="btn" onClick={() => doExport("png", 600)}>PNG 600 DPI</button>
          <button className="btn" style={{ gridColumn: "span 2" }} onClick={() => doExport("tex")}>LaTeX booktabs table</button>
        </div>
        {err && <div className="err">{err}</div>}
        <div className="section" style={{ marginTop: 16 }}>
          <h3>Label overrides</h3>
          <div className="hint" style={{ marginBottom: 6 }}>Double-click a node in the preview to rename it. Saved to <code>.archlens.layout.json</code>; your code is never touched.</div>
          {labelEntries.length === 0 ? <div className="hint">None.</div> : labelEntries.map(([k, v]) => (
            <div key={k} style={{ display: "flex", gap: 6, alignItems: "center", marginBottom: 4 }}>
              <code style={{ flex: 1, overflow: "hidden", textOverflow: "ellipsis" }}>{k}</code><span>→ {v}</span>
              <button className="btn" style={{ padding: "0 6px" }} onClick={() => { const l = { ...ov!.labels }; delete l[k]; saveOv({ ...ov!, labels: l }); }}>×</button>
            </div>
          ))}
        </div>
      </div>
      <div style={{ display: "grid", gridTemplateRows: "auto 1fr", minHeight: 0, minWidth: 0 }}>
        <div className="drawer-head" style={{ background: "var(--panel)" }}>
          <span>{busy ? "Rendering…" : "Preview (same renderer as `archlens export`)"}</span>
          <span className="spacer" />
          <button className="btn" onClick={() => setZoomPct((z) => Math.max(25, z - 25))}>−</button>
          <span>{zoomPct}%</span>
          <button className="btn" onClick={() => setZoomPct((z) => Math.min(400, z + 25))}>+</button>
        </div>
        <div className="preview">
          {svg ? (
            <div className="preview-sheet" ref={sheet} onDoubleClick={onDblClick} style={{ width: "fit-content" }}>
              <div style={{ width: `${zoomPct}%` }} dangerouslySetInnerHTML={{ __html: svg.replace(/<\?xml[^>]*>/, "").replace(/width="[\d.]+pt" height="[\d.]+pt"/, (m) => {
                const [w, h] = (m.match(/[\d.]+/g) ?? ["400", "300"]).map(Number);
                return `width="${(w * 1.333 * zoomPct / 100).toFixed(0)}" height="${(h * 1.333 * zoomPct / 100).toFixed(0)}"`;
              }) }} />
            </div>
          ) : <div className="hint">{busy ? "Rendering…" : "No preview"}</div>}
        </div>
      </div>
    </div>
  );
}

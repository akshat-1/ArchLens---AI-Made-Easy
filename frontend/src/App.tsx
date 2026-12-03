import { isStatic } from "./static";
import { useEffect } from "react";
import { useStore, type Tab } from "./store";
import { Inspect } from "./views/Inspect";
import { Edit } from "./views/Edit";
import { PaperStudio } from "./views/PaperStudio";
import { OpenModelDialog } from "./components/OpenModelDialog";
import { NewModelDialog } from "./components/NewModelDialog";
import { Builder } from "./views/Builder";
import { Lab } from "./views/Lab";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { ThemeToggle } from "./components/ThemeToggle";
import { useJobs } from "./jobsStore";

export function App() {
  const { meta, ir, project, loading, error, tab } = useStore();
  const init = useStore((s) => s.init);
  const setProject = useStore((s) => s.setProject);
  const setTab = useStore((s) => s.setTab);
  const reanalyze = useStore((s) => s.reanalyze);
  const openOpen = useStore((s) => s.openOpen);
  const setOpenOpen = useStore((s) => s.setOpenOpen);
  const newOpen = useStore((s) => s.newOpen);
  const setNewOpen = useStore((s) => s.setNewOpen);
  useEffect(() => { init(); }, [init]);

  const fw = (ir?.model_meta?.framework as string | undefined) ?? "pytorch";
  const torchOnly = fw !== "pytorch";  // Edit page and Lab jobs are PyTorch-only for now
  const live = !isStatic(); // a static hosted report has no server: editing and building need the app
  const tabs: [Tab, string, boolean][] = [["inspect", "Inspect", true], ["paper", "Paper Studio", true],
    ["edit", "Edit", !torchOnly && live], ["lab", "Lab", !torchOnly], ...(live ? [["build", "Build", true] as [Tab, string, boolean]] : [])];
  useEffect(() => { if (torchOnly && (tab === "edit" || tab === "lab")) setTab("inspect"); }, [torchOnly, tab, setTab]);
  const jobToast = useJobs((s) => s.toast);
  const running = useJobs((s) => s.jobs.filter((j) => j.status === "running" || j.status === "queued").length);
  const loadJobs = useJobs((s) => s.load);
  useEffect(() => { if (project && meta) loadJobs(project); }, [project, meta, loadJobs]);  // also report bundles
  useEffect(() => {
    if (!jobToast) return;
    const t = setTimeout(() => useJobs.getState().set({ toast: null }), 6000);
    return () => clearTimeout(t);
  }, [jobToast]);
  const diags = ir?.diagnostics ?? [];
  const bundle = meta?.projects.find((p) => p.id === project)?.bundle ?? null;
  const nErr = diags.filter((d) => d.severity === "error").length;
  const nWarn = diags.filter((d) => d.severity === "warning").length;

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand"><span className="brand-mark" />ArchLens</div>
        {meta && meta.projects.length > 1 ? (
          <select className="select" value={project ?? ""} onChange={(e) => setProject(e.target.value)} aria-label="Project">
            {meta.projects.map((p) => <option key={p.id} value={p.id} title={p.root ?? undefined}>{p.name}</option>)}
          </select>
        ) : meta?.projects[0] && <span className="badge" title={meta.projects[0].root ?? undefined}>{meta.projects[0].name}</span>}
        {meta && !meta.read_only && (
          <button className="btn" onClick={() => setOpenOpen(true)} title="Analyze another model file or repo">Open model…</button>
        )}
        {meta && live && (
          <button className="btn" onClick={() => setNewOpen(true)}
            title={meta.read_only ? "Design a model block by block (saving is off in this read-only session)"
              : "Build a new architecture block by block (PyTorch, TensorFlow or JAX)"}>New model…</button>
        )}
        <nav className="tabs">
          {tabs.map(([id, label, enabled]) => (
            <button key={id} className={tab === id ? "active" : ""} disabled={!enabled} onClick={() => setTab(id)}
              title={enabled ? undefined : !live ? `${label} needs the app: pipx install archlens-ml`
                : `${label} is PyTorch-only for now (this is a ${FW_LABEL[fw] ?? fw} model)`}>{label}{id === "lab" && running ? <span className="dot-live" aria-label={`${running} job(s) running`} /> : null}</button>
          ))}
        </nav>
        <span className="spacer" />
        {ir?.model_meta && torchOnly && <span className="badge fw-badge" title={FW_LABEL[fw]}>{FW_SHORT[fw] ?? fw}</span>}
        {ir?.model_meta && <span className="badge">{ir.model_meta.class_name as string}</span>}
        {ir && <span className="badge accent">Tier {(ir.active_tiers as number[] ?? [1]).join("+")}</span>}
        {nErr > 0 && <span className="badge error">{nErr} error{nErr > 1 ? "s" : ""}</span>}
        {nWarn > 0 && <span className="badge warning">{nWarn} warning{nWarn > 1 ? "s" : ""}</span>}
        {meta?.read_only && live && <span className="badge" title="Demo session: files are not modified">read-only</span>}
        {!live && <a className="badge accent" href="https://github.com/akshat-1/archlens-ml" target="_blank" rel="noreferrer"
          title="A static copy of an ArchLens report. Install ArchLens to analyze your own models.">static demo · get ArchLens ↗</a>}
        {bundle ? (
          <span className="badge accent report-badge" title={[`Report bundle ${bundle.file}`, `ArchLens ${bundle.archlens_version}`,
            bundle.torch_version ? `torch ${bundle.torch_version}` : bundle.framework_version ?? "", bundle.weights_file ? `weights ${bundle.weights_file}` : ""]
            .filter(Boolean).join("\n")}>
            report{bundle.device ? ` · measured on ${bundle.device.label}` : ""}</span>
        ) : (
          <button className="btn" onClick={reanalyze} disabled={loading || !project}>{loading ? "Analyzing…" : "Re-analyze"}</button>
        )}
        <ThemeToggle />
        <span className="badge">v{meta?.version}</span>
      </header>
      <main style={{ minHeight: 0, display: "grid" }}>
        {tab === "build" ? <ErrorBoundary label="The builder"><Builder /></ErrorBoundary>
          : error ? <div className="centered"><div className="err">{error}</div></div>
          : !ir ? <div className="centered">{loading ? "Analyzing…" : "Loading…"}</div>
          : tab === "paper" ? <PaperStudio ir={ir} /> : tab === "edit" ? <Edit ir={ir} /> : tab === "lab" ? <ErrorBoundary label="The Lab"><Lab /></ErrorBoundary> : <Inspect ir={ir} />}
      </main>
      {openOpen && <OpenModelDialog onClose={() => setOpenOpen(false)} />}
      {newOpen && <NewModelDialog onClose={() => setNewOpen(false)} />}
      {jobToast && <div className="toast job-toast" role="status" onClick={() => useJobs.getState().set({ toast: null })}>{jobToast}</div>}
    </div>
  );
}

const FW_LABEL: Record<string, string> = { pytorch: "PyTorch", tensorflow: "TensorFlow / Keras", jax: "JAX / Flax" };
const FW_SHORT: Record<string, string> = { pytorch: "PyTorch", tensorflow: "Keras", jax: "Flax" };

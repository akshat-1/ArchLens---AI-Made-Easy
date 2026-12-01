import { useEffect, useRef, useState } from "react";
import { api, type SourceSlice } from "../api";
import { useStore } from "../store";
import type { ArchIR } from "../types/ir";

function CodeBlock({ title, slice }: { title: string; slice: SourceSlice | null | "none" }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = ref.current?.querySelector(".hl") as HTMLElement | null;
    if (el && ref.current) ref.current.scrollTop = el.offsetTop - ref.current.clientHeight / 3;
  }, [slice]);
  return (
    <div className="code" ref={ref}>
      <div className="code-title">{title}</div>
      {slice === "none" ? <div className="hint" style={{ padding: 10 }}>No location recorded.</div>
        : !slice ? <div className="hint" style={{ padding: 10 }}>Loading…</div>
        : <pre>{slice.lines.map((l, i) => {
            const no = slice.start + i;
            return <div key={no} className={`ln${no === slice.line ? " hl" : ""}`}><span className="no">{no}</span>{l || " "}</div>;
          })}</pre>}
    </div>
  );
}

export function SourceDrawer({ ir }: { ir: ArchIR }) {
  const project = useStore((s) => s.project);
  const selected = useStore((s) => s.selected);
  const req = useStore((s) => s.sourceRequest);
  const [init, setInit] = useState<SourceSlice | null | "none">(null);
  const [fwd, setFwd] = useState<SourceSlice | null | "none">(null);
  const [single, setSingle] = useState<SourceSlice | null>(null);
  const [open, setOpen] = useState(true);
  const node = (ir.nodes ?? []).find((n) => n.id === selected);

  useEffect(() => {
    if (!project || !node) return;
    setSingle(null);
    const si = node.source_init as { file: string; line: number } | null | undefined;
    const sf = node.source_forward as { file: string; line: number } | null | undefined;
    setInit(si ? null : "none"); setFwd(sf ? null : "none");
    if (si) api.source(project, si.file, si.line).then(setInit).catch(() => setInit("none"));
    if (sf) api.source(project, sf.file, sf.line).then(setFwd).catch(() => setFwd("none"));
    setOpen(true);
  }, [project, node?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!project || !req) return;
    api.source(project, req.file, req.line).then((s) => { setSingle(s); setOpen(true); }).catch(() => setSingle(null));
  }, [project, req]);

  if (!node && !single) return null;
  return (
    <div className="drawer" style={open ? undefined : { height: 34 }}>
      <div className="drawer-head">
        <button className="btn" style={{ padding: "0 7px" }} onClick={() => setOpen(!open)}>{open ? "▾" : "▸"}</button>
        <span>{single ? `${single.file}:${single.line}` : `Source · ${node?.id}`}</span>
        <span className="spacer" />
        {single && node && <button className="btn" onClick={() => setSingle(null)}>Back to __init__ / forward</button>}
      </div>
      {open && (single
        ? <div className="drawer-body single"><CodeBlock title={single.file} slice={single} /></div>
        : <div className="drawer-body">
            <CodeBlock title={`__init__ · ${typeof init === "object" && init ? init.file : ""}`} slice={init} />
            <CodeBlock title={`forward() · ${typeof fwd === "object" && fwd ? fwd.file : ""}`} slice={fwd} />
          </div>)}
    </div>
  );
}

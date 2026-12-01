import { GraphCanvas } from "../components/GraphCanvas";
import { SidePanel } from "../components/SidePanel";
import { SourceDrawer } from "../components/SourceDrawer";
import type { ArchIR } from "../types/ir";

export function Inspect({ ir }: { ir: ArchIR }) {
  const banners = (ir.diagnostics ?? []).filter((d) => d.category === "env");
  return (
    <div className="inspect">
      <div className="canvas-col">
        <div style={{ position: "relative", minHeight: 0 }}>
          <GraphCanvas ir={ir} />
          {banners.length > 0 && <div className="banner">{banners.map((b) => <div key={b.id}>{b.message}</div>)}</div>}
        </div>
        <SourceDrawer ir={ir} />
      </div>
      <SidePanel ir={ir} />
    </div>
  );
}

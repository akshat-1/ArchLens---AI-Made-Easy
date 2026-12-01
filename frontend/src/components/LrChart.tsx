import { useMemo, useState } from "react";

export function LrChart({ points, height = 140 }: { points: [number, number][]; height?: number }) {
  const W = 340, H = height, L = 46, R = 8, T = 8, B = 22;
  const [hover, setHover] = useState<number | null>(null);
  const { path, xs, ys, xmax, ymax, ymin } = useMemo(() => {
    const xmax = Math.max(1, ...points.map((p) => p[0]));
    const ymax = Math.max(...points.map((p) => p[1]));
    const ymin = Math.min(0, ...points.map((p) => p[1]));
    const xs = (x: number) => L + (x / xmax) * (W - L - R);
    const ys = (y: number) => T + (1 - (y - ymin) / (ymax - ymin || 1)) * (H - T - B);
    const path = points.map((p, i) => `${i ? "L" : "M"}${xs(p[0]).toFixed(1)},${ys(p[1]).toFixed(1)}`).join("");
    return { path, xs, ys, xmax, ymax, ymin };
  }, [points, H]);
  const fmt = (v: number) => (v === 0 ? "0" : Math.abs(v) < 1e-2 || Math.abs(v) >= 1e4 ? v.toExponential(1) : v.toPrecision(3));
  const hp = hover != null ? points[hover] : null;
  return (
    <svg className="lr-chart" width="100%" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Learning-rate schedule"
      onMouseLeave={() => setHover(null)}
      onMouseMove={(e) => {
        const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
        const x = ((e.clientX - r.left) / r.width) * W;
        const step = ((x - L) / (W - L - R)) * xmax;
        let best = 0;
        for (let i = 0; i < points.length; i++) if (Math.abs(points[i][0] - step) < Math.abs(points[best][0] - step)) best = i;
        setHover(best);
      }}>
      <line className="axis" x1={L} y1={H - B} x2={W - R} y2={H - B} />
      <line className="axis" x1={L} y1={T} x2={L} y2={H - B} />
      <text x={L - 4} y={T + 8} textAnchor="end">{fmt(ymax)}</text>
      <text x={L - 4} y={H - B} textAnchor="end">{fmt(ymin)}</text>
      <text x={L} y={H - 6}>0</text>
      <text x={W - R} y={H - 6} textAnchor="end">{xmax} steps</text>
      <path className="curve" d={path} />
      {hp && (
        <g>
          <line x1={xs(hp[0])} x2={xs(hp[0])} y1={T} y2={H - B} stroke="var(--border-strong)" strokeDasharray="3 3" />
          <circle cx={xs(hp[0])} cy={ys(hp[1])} r={3} fill="var(--accent)" />
          <text x={Math.min(xs(hp[0]) + 6, W - 90)} y={T + 12}>step {hp[0]}: {fmt(hp[1])}</text>
        </g>
      )}
    </svg>
  );
}

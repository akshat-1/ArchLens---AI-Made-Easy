/**
 * Static-site mode (`archlens view report.archlens --static site/`): the dashboard runs with no server.
 * Every read the read-only views make was answered ahead of time and saved under `api/`; this shim maps
 * `/api/...` requests onto those files. Anything that needs a live server gets a clear 403.
 */
const LIVE_ONLY = "This is a static demo of an ArchLens report. Install ArchLens (pipx install archlens-ml) to do this.";

/** Mirrors archlens.static_site.safe_name. */
const safeName = (s: string) => s.replace(/[^A-Za-z0-9._-]/g, "_");

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

export const isStatic = () => Boolean((window as unknown as { __ARCHLENS_STATIC__?: boolean }).__ARCHLENS_STATIC__);

export function installStaticFetch(): void {
  const real = window.fetch.bind(window);
  const base = new URL("api/", document.baseURI).href; // works under any sub-path (GitHub Pages)
  const file = (path: string) => real(base + path);

  window.fetch = async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const url = new URL(typeof input === "string" ? input : input instanceof URL ? input.href : input.url, location.href);
    if (!url.pathname.startsWith("/api/")) return real(input, init);
    const path = url.pathname.slice(5);
    const method = (init?.method ?? "GET").toUpperCase();
    const q = url.searchParams;
    const proj = path.match(/^projects\/([^/]+)\/(.*)$/);

    if (method === "POST" && proj && proj[2] === "export") {
      const r = JSON.parse(String(init?.body ?? "{}"));
      const key = [r.level, r.theme, r.font, r.direction, r.show_clutter ? 1 : 0, r.show_shapes ? 1 : 0].join("-");
      const res = r.format === "svg" ? await file(`projects/${proj[1]}/export/${key}.svg`) : null;
      if (res?.ok) return res;
      return json({ detail: r.format === "svg"
        ? "This combination of figure settings isn't pre-rendered in the static demo. " + LIVE_ONLY
        : "Downloading PDF / PNG / LaTeX needs the app. " + LIVE_ONLY }, 404);
    }
    if (method !== "GET") return json({ detail: LIVE_ONLY }, 403);
    if (path === "jobs" || path.startsWith("jobs?")) return json([]);
    if (proj && proj[2] === "source") {
      const f = q.get("file") ?? "", line = Number(q.get("line") ?? 1);
      const res = await file(`projects/${proj[1]}/files/${safeName(f)}.json`);
      if (!res.ok) return json({ detail: `source of ${f} is not in this static demo` }, 404);
      const { lines, spans } = (await res.json()) as { lines: string[]; spans: Record<string, [number, number]> };
      const [start, end] = spans[String(line)] ?? [Math.max(1, line - 12), Math.min(lines.length, line + 12)];
      return json({ file: f, start, end, line, lines: lines.slice(start - 1, end) });
    }
    if (proj && proj[2] === "roofline") {
      if (q.get("batch") || (q.get("precision") ?? "half") !== "half")
        return json({ detail: "Other batch sizes and precisions need the app. " + LIVE_ONLY }, 404);
      return file(`projects/${proj[1]}/roofline/${safeName(q.get("hardware") ?? "default")}.json`);
    }
    const res = await file(`${path}.json`);
    return res.ok ? res : json({ detail: LIVE_ONLY }, 404);
  };
}

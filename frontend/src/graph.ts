// IR -> visible graph (collapsible groups) -> ELK layered layout -> React Flow nodes/edges.
import ELK from "elkjs/lib/elk.bundled.js";
import type { Edge as RFEdge, Node as RFNode } from "@xyflow/react";
import type { ArchIR, IRNode } from "./types/ir";

export interface GraphIndex {
  byId: Map<string, IRNode>;
  children: Map<string | null, string[]>;
  diagCount: Map<string, { errors: number; warnings: number; infos: number }>;
}

export function indexIR(ir: ArchIR): GraphIndex {
  const byId = new Map<string, IRNode>();
  const children = new Map<string | null, string[]>();
  for (const n of ir.nodes ?? []) {
    byId.set(n.id, n);
    const p = (n.parent_group_id as string | null | undefined) ?? null;
    if (!children.has(p)) children.set(p, []);
    children.get(p)!.push(n.id);
  }
  const diagCount = new Map<string, { errors: number; warnings: number; infos: number }>();
  for (const d of ir.diagnostics ?? []) {
    if (!d.node_id) continue;
    const c = diagCount.get(d.node_id) ?? { errors: 0, warnings: 0, infos: 0 };
    if (d.severity === "error") c.errors++; else if (d.severity === "warning") c.warnings++; else c.infos++;
    diagCount.set(d.node_id, c);
  }
  return { byId, children, diagCount };
}

const isGroup = (ix: GraphIndex, id: string) => (ix.children.get(id)?.length ?? 0) > 0;
const isContainer = (n: IRNode) => n.kind === "container";
const isCustom = (ix: GraphIndex, n: IRNode) => n.kind === "module" && isGroup(ix, n.id);

function customDepth(ix: GraphIndex, id: string): number {
  let d = 0;
  let cur = ix.byId.get(id)?.parent_group_id as string | null | undefined;
  while (cur) {
    const n = ix.byId.get(cur);
    if (!n) break;
    if (isCustom(ix, n)) d++;
    cur = n.parent_group_id as string | null | undefined;
  }
  return d;
}

/** Default: top-level modules open, everything deeper collapsed. */
export function defaultCollapsed(ix: GraphIndex): Set<string> {
  const out = new Set<string>();
  for (const n of ix.byId.values()) if (isCustom(ix, n) && customDepth(ix, n.id) >= 1) out.add(n.id);
  return out;
}

export interface VisNodeData extends Record<string, unknown> {
  ir: IRNode;
  change?: "added" | "modified";
  bad?: boolean;
  label: string;
  repeat: number;
  collapsed: boolean;
  isGroup: boolean;
  childCount: number;
  diag?: { errors: number; warnings: number; infos: number };
}

function visibleParent(ix: GraphIndex, id: string): string | null {
  // nearest ancestor that is drawn as a group (containers are transparent)
  let cur = ix.byId.get(id)?.parent_group_id as string | null | undefined;
  while (cur) {
    const n = ix.byId.get(cur)!;
    if (!isContainer(n)) return cur;
    cur = n.parent_group_id as string | null | undefined;
  }
  return null;
}

function repOf(ix: GraphIndex, id: string, collapsed: Set<string>): string | null {
  // top-most collapsed ancestor-or-self, else self for leaves, null for open groups/containers
  const chain: string[] = [];
  let cur: string | null | undefined = id;
  while (cur) { chain.unshift(cur); cur = ix.byId.get(cur)?.parent_group_id as string | null | undefined; }
  for (const a of chain) if (collapsed.has(a)) return a;
  const n = ix.byId.get(id)!;
  if (isGroup(ix, id) && (isContainer(n) || isCustom(ix, n))) return null;
  return id;
}

const repeatFactor = (ix: GraphIndex, n: IRNode) => {
  const p = n.parent_group_id ? ix.byId.get(n.parent_group_id as string) : undefined;
  const r = n.repeat_count ?? 1;
  const pr = p?.repeat_count ?? 1;
  return r > pr ? Math.max(1, Math.round(r / pr)) : 1;
};

function nodeSize(n: IRNode, label: string, repeat: number): { width: number; height: number } {
  if (n.kind === "op" && ["Add", "Mul", "Concat", "Sub", "Div"].includes(n.op_type)) return { width: 30, height: 30 };
  if (n.kind === "input" || n.kind === "output" || n.kind === "param") return { width: Math.max(56, label.length * 7 + 24), height: 26 };
  const text = label + (repeat > 1 ? ` ×${repeat}` : "");
  return { width: Math.max(96, Math.min(240, text.length * 7.2 + 34)), height: 40 };
}

export interface BuiltGraph { nodes: RFNode<VisNodeData>[]; edges: RFEdge[] }

const elk = new ELK();

export async function buildGraph(ir: ArchIR, ix: GraphIndex, collapsed: Set<string>, direction: "DOWN" | "RIGHT" = "DOWN"): Promise<BuiltGraph> {
  // visible items
  const visible: string[] = [];
  const groups = new Set<string>();
  for (const n of ir.nodes ?? []) {
    const r = repOf(ix, n.id, collapsed);
    if (r !== n.id) {
      // open custom group that has visible content
      if (r === null && isCustom(ix, n)) {
        const hidden = [...collapsed].some((c) => c !== n.id && isAncestor(ix, c, n.id));
        if (!hidden) { groups.add(n.id); visible.push(n.id); }
      }
      continue;
    }
    visible.push(n.id);
  }
  const visSet = new Set(visible);
  const parentOf = (id: string): string | null => {
    let p = visibleParent(ix, id);
    while (p && !groups.has(p)) p = visibleParent(ix, p);
    return p;
  };

  // edges
  const seen = new Map<string, RFEdge>();
  for (const e of ir.edges ?? []) {
    const s = repOf(ix, e.source, collapsed);
    const t = repOf(ix, e.target, collapsed);
    if (!s || !t || s === t || !visSet.has(s) || !visSet.has(t)) continue;
    const key = `${s}->${t}`;
    const shape = e.tensor_shape ? (e.tensor_shape as (string | number)[]).join("×") : undefined;
    const prev = seen.get(key);
    const skip = e.kind === "skip" && t === e.target;
    if (prev) {
      const d = prev.data as { skip?: boolean; irEdges: string[] };
      prev.data = { ...d, skip: d.skip || skip, irEdges: [...d.irEdges, e.id] };
      continue;
    }
    seen.set(key, { id: key, source: s, target: t, type: "arch", data: { skip, shape, irEdges: [e.id] } });
  }

  // ELK hierarchy
  type ElkNode = { id: string; width?: number; height?: number; children?: ElkNode[]; layoutOptions?: Record<string, string>; x?: number; y?: number };
  const elkById = new Map<string, ElkNode>();
  const root: ElkNode = {
    id: "__root",
    layoutOptions: {
      "elk.algorithm": "layered",
      "elk.direction": direction,
      "elk.hierarchyHandling": "INCLUDE_CHILDREN",
      "elk.edgeRouting": "ORTHOGONAL",
      "elk.layered.spacing.nodeNodeBetweenLayers": "34",
      "elk.spacing.nodeNode": "22",
      "elk.layered.nodePlacement.strategy": "BRANDES_KOEPF",
      "elk.layered.crossingMinimization.semiInteractive": "true",
    },
    children: [],
  };
  const labelOf = (n: IRNode) => n.kind === "input" ? n.label : n.kind === "output" ? "output" : n.label;
  for (const id of visible) {
    const n = ix.byId.get(id)!;
    const rep = repeatFactor(ix, n);
    const node: ElkNode = { id };
    if (groups.has(id)) {
      node.children = [];
      node.layoutOptions = { "elk.padding": "[top=34,left=14,bottom=14,right=14]" };
    } else {
      Object.assign(node, nodeSize(n, labelOf(n), rep));
    }
    elkById.set(id, node);
  }
  for (const id of visible) {
    const p = parentOf(id);
    const container = p ? elkById.get(p)! : root;
    container.children!.push(elkById.get(id)!);
  }
  // empty groups (all children hidden by clutter) get a size
  for (const g of groups) { const en = elkById.get(g)!; if (!en.children!.length) { en.width = 120; en.height = 40; delete en.children; } }
  const elkEdges = [...seen.values()].map((e) => ({ id: e.id, sources: [e.source], targets: [e.target] }));
  const laid = await elk.layout({ ...root, edges: elkEdges } as never) as ElkNode;

  const out: RFNode<VisNodeData>[] = [];
  const walk = (en: ElkNode, parent: string | null) => {
    for (const c of en.children ?? []) {
      const n = ix.byId.get(c.id)!;
      const isG = groups.has(c.id) && !!c.children;
      out.push({
        id: c.id,
        type: isG ? "group" : (n.kind === "op" && ["Add", "Mul", "Concat", "Sub", "Div"].includes(n.op_type)) ? "merge"
          : (n.kind === "input" || n.kind === "output" || n.kind === "param") ? "io" : "layer",
        position: { x: c.x ?? 0, y: c.y ?? 0 },
        ...(parent ? { parentId: parent, extent: "parent" as const } : {}),
        style: isG ? { width: c.width, height: c.height } : { width: c.width, height: c.height },
        data: {
          ir: n, label: labelOf(n), repeat: repeatFactor(ix, n), collapsed: collapsed.has(c.id),
          isGroup: isG, childCount: ix.children.get(c.id)?.length ?? 0, diag: ix.diagCount.get(c.id),
        },
        draggable: false,
        selectable: true,
      });
      if (c.children) walk(c, c.id);
    }
  };
  walk(laid, null);
  return { nodes: out, edges: [...seen.values()] };
}

function isAncestor(ix: GraphIndex, anc: string, id: string): boolean {
  let cur = ix.byId.get(id)?.parent_group_id as string | null | undefined;
  while (cur) { if (cur === anc) return true; cur = ix.byId.get(cur)?.parent_group_id as string | null | undefined; }
  return false;
}

export function collapsibleIds(ix: GraphIndex): Set<string> {
  const s = new Set<string>();
  for (const n of ix.byId.values()) if (isCustom(ix, n)) s.add(n.id);
  return s;
}

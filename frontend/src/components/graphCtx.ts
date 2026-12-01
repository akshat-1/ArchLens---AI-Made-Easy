import { createContext, useContext } from "react";
import type { ColorBy } from "../store";

export interface GraphCtx {
  range: [number, number] | null; toggle: (id: string) => void; direction: "DOWN" | "RIGHT"; editing: boolean; colorBy: ColorBy;
}
export const GraphContext = createContext<GraphCtx>({ range: null, toggle: () => {}, direction: "DOWN", editing: false, colorBy: "type" });
export const useGraphCtx = () => useContext(GraphContext);

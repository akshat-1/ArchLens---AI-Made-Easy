import { createContext, useContext } from "react";

export interface GraphCtx { range: [number, number] | null; toggle: (id: string) => void; direction: "DOWN" | "RIGHT" }
export const GraphContext = createContext<GraphCtx>({ range: null, toggle: () => {}, direction: "DOWN" });
export const useGraphCtx = () => useContext(GraphContext);

import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import "./styles.css";
import { applyPref, readPref } from "./theme";

applyPref(readPref()); // before the first paint: no light flash for dark-mode users

createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>);

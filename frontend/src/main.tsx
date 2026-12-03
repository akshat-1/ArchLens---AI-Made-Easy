import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import "./styles.css";
import { installStaticFetch, isStatic } from "./static";
import { applyPref, readPref } from "./theme";

if (isStatic()) installStaticFetch(); // a hosted report: answers come from saved files, not a server

applyPref(readPref()); // before the first paint: no light flash for dark-mode users

createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>);

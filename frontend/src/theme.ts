// Light / dark / system theme: tokens live in styles.css (:root, [data-theme], prefers-color-scheme).
import { create } from "zustand";

export type ThemePref = "system" | "light" | "dark";
const KEY = "archlens.theme";
const media = () => (typeof window !== "undefined" && window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null);

export function readPref(): ThemePref {
  try {
    const v = localStorage.getItem(KEY);
    return v === "light" || v === "dark" ? v : "system";
  } catch {
    return "system"; // private mode / blocked storage: follow the OS
  }
}

const resolve = (p: ThemePref): "light" | "dark" => (p === "system" ? (media()?.matches ? "dark" : "light") : p);

export function applyPref(p: ThemePref): void {
  const root = document.documentElement;
  if (p === "system") delete root.dataset.theme;
  else root.dataset.theme = p;
  try {
    if (p === "system") localStorage.removeItem(KEY);
    else localStorage.setItem(KEY, p);
  } catch { /* the choice just won't persist */ }
}

interface ThemeState { pref: ThemePref; resolved: "light" | "dark"; set: (p: ThemePref) => void; cycle: () => void }

export const useTheme = create<ThemeState>((set, get) => {
  const pref = readPref();
  media()?.addEventListener?.("change", () => set({ resolved: resolve(get().pref) }));
  return {
    pref, resolved: resolve(pref),
    set: (p) => { applyPref(p); set({ pref: p, resolved: resolve(p) }); },
    cycle: () => {
      const order: ThemePref[] = ["system", "light", "dark"];
      get().set(order[(order.indexOf(get().pref) + 1) % order.length]);
    },
  };
});

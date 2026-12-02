import { useTheme } from "../theme";

const ICON = { system: "◐", light: "☀", dark: "☾" } as const;
const NEXT = { system: "light", light: "dark", dark: "system" } as const;

export function ThemeToggle() {
  const { pref, resolved, cycle } = useTheme();
  const label = pref === "system" ? `System (${resolved})` : pref === "light" ? "Light" : "Dark";
  return (
    <button className="btn theme-toggle" onClick={cycle} aria-label={`Theme: ${label}. Switch to ${NEXT[pref]}`}
      title={`Theme: ${label} (click for ${NEXT[pref]})`}>
      <span aria-hidden="true" className="theme-icon">{ICON[pref]}</span>
      <span className="theme-label">{pref === "system" ? "Auto" : label}</span>
    </button>
  );
}

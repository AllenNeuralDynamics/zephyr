// The theme's colours for what is drawn in script (uPlot, canvases, CodeMirror), where a
// CSS variable cannot reach: index.css's tokens, which they must match.
export const THEME = {
  bg: "#0D0E10",
  panel: "#15171A",
  raise: "#1D2024",
  line: "#272B30",
  text: "#E9ECEF",
  dim: "#8A9199",
  faint: "#5B626A",
  accent: "#6CC4FF",
  good: "#4CC98A",
  poor: "#F0706A",
  warn: "#F2B950",
} as const;

/** A theme colour (`#RRGGBB`) at *a* opacity: "rgba(108,196,255,0.2)". */
export function alpha(hex: string, a: number): string {
  const n = Number.parseInt(hex.slice(1), 16);
  return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`;
}

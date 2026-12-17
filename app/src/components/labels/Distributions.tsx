// The right column's three distributions of the shown video: the instantaneous breathing
// rate (inside the band in accent, outside in poor, the mean as a line) with the band's
// edges dragged on it, inhale to exhale and exhale to inhale (each with its median).
import { useEffect, useRef } from "react";
import type { LabelAnalysis } from "@/lib/types";
import { HIST_MAX_HZ } from "./logic";
import { alpha, THEME } from "@/lib/theme";

const ACCENT = alpha(THEME.accent, 0.78);
const POOR = alpha(THEME.poor, 0.85);
const TEXT = THEME.text;
const FAINT = THEME.faint;
const DIM = THEME.dim;
const GRID = THEME.raise;
const MONO = "'IBM Plex Mono', ui-monospace, monospace";
/** The plot's inset in its box: left, right, top (under the title), bottom (the ticks). */
const INSET = { l: 8, r: 8, t: 30, b: 16 };
/** How near a band edge a press grabs it (CSS px). */
const GRAB = 7;

type Series = { counts: number[]; colour: string }[];

type HistProps = {
  title: string;
  edges: number[];
  series: Series;
  /** A vertical line (mean or median), if any. */
  line: number | null;
  lineLabel: string;
  /** The x range; default the edges'. */
  range?: [number, number];
  band?: [number, number];
  onBand?: (lo: number, hi: number, done: boolean) => void;
};

function niceStep(span: number, n = 4): number {
  const raw = span / n;
  const p = 10 ** Math.floor(Math.log10(raw || 1));
  for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= raw) return m * p;
  return 10 * p;
}

function Histogram({ title, edges, series, line, lineLabel, range, band, onBand }: HistProps) {
  const box = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const drag = useRef<{ edge: 0 | 1; id: number; band: [number, number] } | null>(null);
  const live = useRef({ band });
  live.current.band = drag.current?.band ?? band;
  const x0 = range?.[0] ?? edges[0] ?? 0;
  const x1 = range?.[1] ?? edges.at(-1) ?? 1;

  const draw = useRef<() => void>(() => undefined);
  draw.current = () => {
    const el = box.current;
    const cv = canvas.current;
    if (!el || !cv) return;
    const w = el.clientWidth;
    const h = el.clientHeight;
    const dpr = window.devicePixelRatio || 1;
    cv.width = Math.max(1, Math.round(w * dpr));
    cv.height = Math.max(1, Math.round(h * dpr));
    const g = cv.getContext("2d");
    if (!g || w <= 0 || h <= 0) return;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    const L = INSET.l;
    const R = w - INSET.r;
    const T = INSET.t;
    const B = h - INSET.b;
    const x = (v: number) => L + ((v - x0) / (x1 - x0 || 1)) * (R - L);
    let top = 0;
    for (let i = 0; i + 1 < edges.length; i++) {
      let sum = 0;
      for (const s of series) sum = Math.max(sum, s.counts[i] ?? 0);
      top = Math.max(top, sum);
    }
    const y = (c: number) => B - (c / (top || 1)) * (B - T) * 0.92;
    // grid
    g.strokeStyle = GRID;
    g.lineWidth = 1;
    g.beginPath();
    for (const k of [0.25, 0.5, 0.75]) {
      const yy = Math.round(T + (B - T) * k) + 0.5;
      g.moveTo(L, yy);
      g.lineTo(R, yy);
    }
    g.stroke();
    // the band behind the bars
    const b = live.current.band;
    if (b) {
      g.fillStyle = alpha(THEME.accent, 0.07);
      g.fillRect(x(b[0]), T, x(b[1]) - x(b[0]), B - T);
    }
    // bars: one per bin, square-edged
    for (const s of series) {
      g.fillStyle = s.colour;
      for (let i = 0; i + 1 < edges.length; i++) {
        const c = s.counts[i] ?? 0;
        if (!c) continue;
        const a = x(edges[i]!);
        const z = x(edges[i + 1]!);
        const gap = z - a > 4 ? 1 : 0;
        g.fillRect(a, y(c), Math.max(1, z - a - gap), B - y(c));
      }
    }
    g.fillStyle = THEME.line;
    g.fillRect(L, B, R - L, 1);
    // ticks
    g.font = `10px ${MONO}`;
    g.fillStyle = FAINT;
    g.textAlign = "center";
    g.textBaseline = "top";
    const st = niceStep(x1 - x0);
    for (let v = Math.ceil(x0 / st) * st; v <= x1 + 1e-9; v += st) g.fillText(String(+v.toFixed(3)), Math.min(R - 8, Math.max(L + 8, x(v))), B + 3);
    // mean / median
    if (line !== null && Number.isFinite(line)) {
      const xx = Math.round(x(line)) + 0.5;
      g.strokeStyle = TEXT;
      g.lineWidth = 1.5;
      g.beginPath();
      g.moveTo(xx, T - 2);
      g.lineTo(xx, B);
      g.stroke();
    }
    // band edges, dashed, with their values
    if (b) {
      g.strokeStyle = DIM;
      g.lineWidth = 1.25;
      g.setLineDash([4, 3]);
      g.beginPath();
      for (const v of b) {
        const xx = Math.round(x(v)) + 0.5;
        g.moveTo(xx, T - 12);
        g.lineTo(xx, B);
      }
      g.stroke();
      g.setLineDash([]);
      g.fillStyle = DIM;
      g.textBaseline = "bottom";
      b.forEach((v, k) => {
        g.textAlign = k ? "left" : "right";
        g.fillText(v.toFixed(1), x(v) + (k ? 3 : -3), T - 1);
      });
    }
  };

  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const ro = new ResizeObserver(() => draw.current());
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  useEffect(() => draw.current());

  const valueAt = (clientX: number) => {
    const r = box.current!.getBoundingClientRect();
    const v = x0 + ((clientX - r.left - INSET.l) / Math.max(1, r.width - INSET.l - INSET.r)) * (x1 - x0);
    return Math.min(x1, Math.max(x0, v));
  };
  const edgeAt = (clientX: number): 0 | 1 | null => {
    if (!band || !box.current) return null;
    const r = box.current.getBoundingClientRect();
    const px = (v: number) => r.left + INSET.l + ((v - x0) / (x1 - x0 || 1)) * (r.width - INSET.l - INSET.r);
    const d0 = Math.abs(clientX - px(band[0]));
    const d1 = Math.abs(clientX - px(band[1]));
    if (Math.min(d0, d1) > GRAB) return null;
    return d0 <= d1 ? 0 : 1;
  };

  return (
    <div className="relative min-h-0 border-b border-line">
      <div className="pointer-events-none absolute inset-x-2 top-[3px] z-[1] flex items-baseline gap-2 text-[10.5px]">
        <span className="min-w-0 flex-1 truncate text-faint" title={title}>
          {title}
        </span>
        {line !== null && Number.isFinite(line) && (
          <span className="mono flex-none text-dim">
            {lineLabel} {line.toFixed(2)}
          </span>
        )}
      </div>
      <div
        ref={box}
        className="absolute inset-0 touch-none"
        role={onBand ? "slider" : "img"}
        aria-label={title}
        aria-valuetext={band ? `${band[0].toFixed(1)} to ${band[1].toFixed(1)} Hz` : undefined}
        title={onBand ? "Drag a dashed edge to move the band" : undefined}
        onPointerDown={(e) => {
          const edge = edgeAt(e.clientX);
          if (edge === null || !band) return;
          drag.current = { edge, id: e.pointerId, band: [band[0], band[1]] };
          e.currentTarget.setPointerCapture?.(e.pointerId);
        }}
        onPointerMove={(e) => {
          const d = drag.current;
          if (!d || d.id !== e.pointerId) {
            if (onBand) e.currentTarget.style.cursor = edgeAt(e.clientX) === null ? "" : "ew-resize";
            return;
          }
          const v = Math.round(valueAt(e.clientX) * 10) / 10;
          d.band = d.edge === 0 ? [v, d.band[1]] : [d.band[0], v];
          live.current.band = d.band;
          draw.current();
          onBand?.(d.band[0], d.band[1], false);
        }}
        onPointerUp={(e) => {
          const d = drag.current;
          if (!d || d.id !== e.pointerId) return;
          drag.current = null;
          onBand?.(d.band[0], d.band[1], true);
        }}
        onPointerCancel={() => (drag.current = null)}
      >
        <canvas ref={canvas} className="pointer-events-none absolute inset-0 h-full w-full" />
      </div>
    </div>
  );
}

export function Distributions({
  analysis,
  band,
  onBand,
}: {
  analysis: LabelAnalysis | null;
  band: [number, number];
  onBand: (lo: number, hi: number, done: boolean) => void;
}) {
  const a = analysis;
  return (
    <>
      <Histogram
        title="instantaneous breathing rate (Hz)"
        edges={a?.rate_hist.edges ?? [0, HIST_MAX_HZ]}
        series={[
          { counts: a?.rate_hist.inside ?? [], colour: ACCENT },
          { counts: a?.rate_hist.outside ?? [], colour: POOR },
        ]}
        line={a?.rate_hist.mean ?? null}
        lineLabel="mean"
        range={[0, HIST_MAX_HZ]}
        band={band}
        onBand={onBand}
      />
      <Histogram
        title="inhale to exhale (s)"
        edges={a?.ie_hist.edges ?? [0, 1]}
        series={[{ counts: a?.ie_hist.counts ?? [], colour: ACCENT }]}
        line={a?.ie_hist.median ?? null}
        lineLabel="median"
      />
      <Histogram
        title="exhale to inhale (s)"
        edges={a?.ei_hist.edges ?? [0, 1]}
        series={[{ counts: a?.ei_hist.counts ?? [], colour: ACCENT }]}
        line={a?.ei_hist.median ?? null}
        lineLabel="median"
      />
    </>
  );
}

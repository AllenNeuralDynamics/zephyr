// A small line chart in SVG for the training curves and the snippets: an epoch's worth
// of points per series (a few hundred at most), so SVG draws them crisply, resizes with
// its box, and stays testable in jsdom (the Review trace's uPlot class is built for one
// long trace with its own interactions, not for small multiples).
import { useLayoutEffect, useRef, useState } from "react";
import { formatValue } from "@/lib/format";

export type Series = {
  label: string;
  color: string;
  values: (number | null | undefined)[];
  dashed?: boolean;
  /** Draw a dot per point (sparse series: validation runs every few epochs). */
  dots?: boolean;
  /** Width of the line, px. */
  width?: number;
  /** A band from these lows to `values` (an envelope's lo and hi), filled under the line. */
  lows?: (number | null | undefined)[];
};

export type LineChartProps = {
  /** The x of each point (epochs, seconds). */
  x: number[];
  series: Series[];
  /** The x range; default the data's. */
  xRange?: [number, number];
  /** The y range; default the data's, padded. */
  yRange?: [number, number];
  /** Vertical marks: the best epoch. */
  marks?: { x: number; color: string; label: string }[];
  /** Short ticks: "epoch", "s". */
  xLabel?: string;
  title?: string;
  legend?: boolean;
  /** Times (x) drawn as ticks along the bottom, per colour: the inhales. */
  ticks?: { x: number[]; color: string; row: number }[];
  /** Accessible name. */
  label: string;
  className?: string;
  /** Format of the hover readout's x. */
  formatX?: (x: number) => string;
  /** Only whole numbers on the x axis: epochs. */
  wholeX?: boolean;
};

const PAD = { l: 34, r: 8, t: 8, b: 18 };
const FONT = "'IBM Plex Mono', ui-monospace, monospace";

/** Round tick values covering [lo, hi], about *count* of them. */
export function niceTicks(lo: number, hi: number, count = 4): number[] {
  if (!Number.isFinite(lo) || !Number.isFinite(hi) || hi <= lo) return [lo];
  const raw = (hi - lo) / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((s) => s >= raw) ?? raw;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) out.push(Math.round(v / step) * step + 0);
  return out;
}

/** A tick's text with as many decimals as the ticks' step needs. */
export function tickText(v: number, ticks: number[]): string {
  const step = ticks.length > 1 ? Math.abs(ticks[1]! - ticks[0]!) : 0;
  if (!(step > 0) || step >= 1) return formatValue(v);
  let d = 0;
  while (d < 6 && Math.abs(step * 10 ** d - Math.round(step * 10 ** d)) > 1e-6 * 10 ** d) d++;
  return v.toFixed(d);
}

/** The data's y range, padded by 6%, or [0, 1] without data. */
export function yExtent(series: Series[]): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  for (const s of series)
    for (const v of [...s.values, ...(s.lows ?? [])])
      if (typeof v === "number" && Number.isFinite(v)) {
        lo = Math.min(lo, v);
        hi = Math.max(hi, v);
      }
  if (!Number.isFinite(lo)) return [0, 1];
  if (hi === lo) return [lo - 0.5, hi + 0.5];
  const pad = (hi - lo) * 0.06;
  return [lo - pad, hi + pad];
}

/** An SVG path through the points, broken at missing values. */
export function pathOf(x: number[], values: Series["values"], sx: (v: number) => number, sy: (v: number) => number): string {
  let d = "";
  let pen = false;
  for (let i = 0; i < x.length; i++) {
    const v = values[i];
    if (typeof v !== "number" || !Number.isFinite(v)) {
      pen = false;
      continue;
    }
    d += `${pen ? "L" : "M"}${sx(x[i]!).toFixed(1)} ${sy(v).toFixed(1)}`;
    pen = true;
  }
  return d;
}

/** A closed SVG path between *lows* and *highs*, one piece per run of present values. */
export function bandOf(
  x: number[],
  lows: Series["values"],
  highs: Series["values"],
  sx: (v: number) => number,
  sy: (v: number) => number,
): string {
  let d = "";
  let run: number[] = [];
  const ok = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
  const flush = () => {
    if (run.length > 1) {
      d += run.map((i, k) => `${k ? "L" : "M"}${sx(x[i]!).toFixed(1)} ${sy(highs[i] as number).toFixed(1)}`).join("");
      d += [...run].reverse().map((i) => `L${sx(x[i]!).toFixed(1)} ${sy(lows[i] as number).toFixed(1)}`).join("") + "Z";
    }
    run = [];
  };
  for (let i = 0; i < x.length; i++) {
    if (ok(lows[i]) && ok(highs[i])) run.push(i);
    else flush();
  }
  flush();
  return d;
}

export function LineChart({
  x,
  series,
  xRange,
  yRange,
  marks = [],
  xLabel,
  title,
  legend = true,
  ticks = [],
  label,
  className,
  formatX = (v) => String(v),
  wholeX = false,
}: LineChartProps) {
  const box = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ w: 400, h: 160 });
  const [hover, setHover] = useState<number | null>(null);

  useLayoutEffect(() => {
    const el = box.current;
    if (!el) return;
    const measure = () => {
      const r = el.getBoundingClientRect();
      if (r.width > 0 && r.height > 0) setSize({ w: Math.round(r.width), h: Math.round(r.height) });
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const { w, h } = size;
  const [x0, x1] = xRange ?? [x[0] ?? 0, Math.max(x.at(-1) ?? 1, (x[0] ?? 0) + 1)];
  const [y0, y1] = yRange ?? yExtent(series);
  const tickRows = ticks.length ? 6 * (Math.max(...ticks.map((t) => t.row)) + 1) : 0;
  const pw = Math.max(1, w - PAD.l - PAD.r);
  const ph = Math.max(1, h - PAD.t - PAD.b - tickRows);
  const sx = (v: number) => PAD.l + ((v - x0) / (x1 - x0 || 1)) * pw;
  const sy = (v: number) => PAD.t + ph - ((v - y0) / (y1 - y0 || 1)) * ph;
  const yTicks = niceTicks(y0, y1, Math.max(2, Math.floor(ph / 32)));
  const xTicks = niceTicks(x0, x1, Math.max(2, Math.floor(pw / 70))).filter(
    (v) => sx(v) < w - PAD.r - (xLabel ? 44 : 14) && (!wholeX || Number.isInteger(v)),
  );

  const nearest = (clientX: number, rect: DOMRect): number | null => {
    if (!x.length || rect.width <= 0) return null;
    const at = x0 + ((clientX - rect.left - (PAD.l * rect.width) / w) / ((pw * rect.width) / w)) * (x1 - x0);
    let best = 0;
    for (let i = 1; i < x.length; i++) if (Math.abs(x[i]! - at) < Math.abs(x[best]! - at)) best = i;
    return best;
  };

  return (
    <figure
      className={`relative m-0 grid min-h-0 min-w-0 ${title || legend ? "grid-rows-[auto_minmax(0,1fr)]" : "grid-rows-[minmax(0,1fr)]"} ${className ?? ""}`}
    >
      {(title || legend) && (
        <figcaption className="flex min-w-0 items-center gap-3 px-1 pb-1 text-[11.5px]">
          {title && <span className="font-medium whitespace-nowrap text-dim">{title}</span>}
          {legend && (
            <span className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-0.5 text-faint">
              {series.map((s) => (
                <span key={s.label} className="inline-flex items-center gap-1 whitespace-nowrap">
                  <i
                    className="inline-block h-0 w-3 border-t-2"
                    style={{ borderColor: s.color, borderTopStyle: s.dashed ? "dashed" : "solid" }}
                  />
                  {s.label}
                </span>
              ))}
              {marks.map((m) => (
                <span key={m.label} className="inline-flex items-center gap-1 whitespace-nowrap">
                  <i className="inline-block h-2.5 w-0 border-l" style={{ borderColor: m.color }} />
                  {m.label}
                </span>
              ))}
            </span>
          )}
        </figcaption>
      )}
      <div ref={box} className="relative min-h-0">
        <svg
          role="img"
          aria-label={label}
          width="100%"
          height="100%"
          viewBox={`0 0 ${w} ${h}`}
          className="absolute inset-0 block"
          onPointerMove={(e) => setHover(nearest(e.clientX, e.currentTarget.getBoundingClientRect()))}
          onPointerLeave={() => setHover(null)}
        >
          {yTicks.map((v) => (
            <g key={`y${v}`}>
              <line x1={PAD.l} x2={w - PAD.r} y1={sy(v)} y2={sy(v)} stroke="var(--raise)" />
              <text x={PAD.l - 5} y={sy(v) + 3.5} textAnchor="end" fontSize={10} fill="var(--faint)" fontFamily={FONT}>
                {tickText(v, yTicks)}
              </text>
            </g>
          ))}
          {xTicks.map((v) => (
            <text key={`x${v}`} x={sx(v)} y={h - 5} textAnchor="middle" fontSize={10} fill="var(--faint)" fontFamily={FONT}>
              {formatX(v)}
            </text>
          ))}
          {xLabel && (
            <text x={w - PAD.r} y={h - 5} textAnchor="end" fontSize={10} fill="var(--faint)">
              {xLabel}
            </text>
          )}
          {marks.map((m) => (
            <line key={m.label} x1={sx(m.x)} x2={sx(m.x)} y1={PAD.t} y2={PAD.t + ph} stroke={m.color} strokeDasharray="2 3" />
          ))}
          {ticks.map((t) =>
            t.x.map((v, i) => (
              <line
                key={`${t.row}-${i}`}
                x1={sx(v)}
                x2={sx(v)}
                y1={PAD.t + ph + 3 + t.row * 6}
                y2={PAD.t + ph + 7 + t.row * 6}
                stroke={t.color}
              />
            )),
          )}
          {series.map((s) => (
            <g key={s.label} data-series={s.label}>
              {s.lows && <path d={bandOf(x, s.lows, s.values, sx, sy)} fill={s.color} fillOpacity={0.35} stroke="none" />}
              <path
                d={pathOf(x, s.values, sx, sy)}
                fill="none"
                stroke={s.color}
                strokeWidth={s.width ?? 1.5}
                strokeDasharray={s.dashed ? "4 3" : undefined}
                strokeLinejoin="round"
              />
              {(s.dots || s.values.filter((v) => typeof v === "number" && Number.isFinite(v)).length <= 2) &&
                x.map((xv, i) => {
                  const v = s.values[i];
                  return typeof v === "number" && Number.isFinite(v) ? (
                    <circle key={i} cx={sx(xv)} cy={sy(v)} r={2.2} fill={s.color} />
                  ) : null;
                })}
            </g>
          ))}
          {hover !== null && x[hover] !== undefined && (
            <line x1={sx(x[hover]!)} x2={sx(x[hover]!)} y1={PAD.t} y2={PAD.t + ph} stroke="var(--faint)" />
          )}
        </svg>
        {hover !== null && x[hover] !== undefined && (
          <div
            className="mono pointer-events-none absolute top-1 z-10 rounded border border-line bg-panel/95 px-1.5 py-1 text-[11px] whitespace-nowrap"
            style={sx(x[hover]!) > w / 2 ? { right: w - sx(x[hover]!) + 8 } : { left: sx(x[hover]!) + 8 }}
          >
            <div className="text-dim">{formatX(x[hover]!)}</div>
            {series.map((s) => (
              <div key={s.label} style={{ color: s.color }}>
                {s.label} {formatValue(s.values[hover] ?? null)}
              </div>
            ))}
          </div>
        )}
      </div>
    </figure>
  );
}

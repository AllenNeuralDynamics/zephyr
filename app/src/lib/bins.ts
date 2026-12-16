// Values over spans of time (the rate's bins, the quality measure's windows), drawn as
// square-edged bars, one per span from its own start to its own end: a span missing is
// a gap, overlapping spans overlap.
import { formatTick } from "./format";
import type { Trace } from "./types";

/** A value over `[start, end)`, seconds from the trace's origin; null: none. */
export type Bin = { start: number; end: number; value: number | null };

/** A bar in canvas pixels, and the index of its bin. */
export type Rect = { x: number; y: number; w: number; h: number; i: number };

/** The rate's bins from `Trace.rate`. */
export function rateBins(rate: Trace["rate"] | undefined): Bin[] {
  if (!rate?.start || !rate.end || !rate.hz) return []; // none, or an older server's points
  const n = Math.min(rate.start.length, rate.end.length, rate.hz.length);
  const out: Bin[] = new Array(n);
  for (let i = 0; i < n; i++) out[i] = { start: rate.start[i]!, end: rate.end[i]!, value: rate.hz[i] ?? null };
  return out;
}

/**
 * The bars of `bins` (sorted by start) between canvas x `left` and `right`: each from
 * `x(start)` to `x(end)`, cut to that range, and from `base` up to `y(value)`. A bar
 * at least `4 * gap` wide gives up `gap` (half each side) so neighbours read apart;
 * every bar is at least 1 px wide. A bin with no finite value, or outside the range,
 * has no bar.
 */
export function binRects(
  bins: readonly Bin[],
  x: (t: number) => number,
  y: (v: number) => number,
  base: number,
  left: number,
  right: number,
  gap = 0,
): Rect[] {
  const out: Rect[] = [];
  for (let i = 0; i < bins.length; i++) {
    const b = bins[i]!;
    if (b.value === null || !Number.isFinite(b.value) || !(b.end > b.start)) continue;
    let x0 = x(b.start);
    let x1 = x(b.end);
    if (x1 <= left || x0 >= right) continue;
    if (x1 - x0 >= 4 * gap) {
      x0 += gap / 2;
      x1 -= gap / 2;
    }
    x0 = Math.max(left, x0);
    x1 = Math.min(right, x1);
    const top = y(b.value);
    out.push({ x: x0, y: Math.min(top, base), w: Math.max(1, x1 - x0), h: Math.abs(base - top), i });
  }
  return out;
}

/** The index of the bin holding `t` (`start <= t < end`; of overlapping ones, the latest to start), or -1. */
export function binAt(bins: readonly Bin[], t: number): number {
  let lo = 0;
  let hi = bins.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (bins[mid]!.start <= t) lo = mid + 1;
    else hi = mid;
  }
  for (let j = lo - 1; j >= 0 && j >= lo - 16; j--) if (bins[j]!.end > t) return j;
  return -1;
}

/** "2:12.25–2:12.50": a bin's span, with the decimals its length needs. */
export function binSpan(b: Bin): string {
  const len = b.end - b.start;
  const step = len < 1 ? 0.01 : len < 10 ? 0.1 : 1;
  return `${formatTick(b.start, step)}–${formatTick(b.end, step)}`;
}

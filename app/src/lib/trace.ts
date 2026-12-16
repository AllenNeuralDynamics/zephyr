// View maths for the Review screen's trace, and the shared model the plot, the seek
// bar, the crop and the clock follow without React re-rendering (they subscribe).

/** A visible span of the video, in seconds from the trace's origin. */
export type View = { t0: number; t1: number };

/** The shortest span the view zooms to, in seconds. */
export const MIN_SPAN = 0.5;

/** Keep a view inside `[0, duration]`, at least `minSpan` long (or the whole video when shorter). */
export function clampView(view: View, duration: number, minSpan = MIN_SPAN): View {
  const d = Math.max(0, duration);
  let span = Math.min(Math.max(view.t1 - view.t0, Math.min(minSpan, d)), d);
  if (!Number.isFinite(span)) span = d;
  let t0 = Number.isFinite(view.t0) ? view.t0 : 0;
  t0 = Math.min(Math.max(t0, 0), d - span);
  return { t0, t1: t0 + span };
}

/** Zoom by `factor` (> 1 out, < 1 in) keeping the time `at` where it is on screen. */
export function zoomAbout(view: View, at: number, factor: number, duration: number, minSpan = MIN_SPAN): View {
  const span = view.t1 - view.t0;
  const target = Math.min(Math.max(span * factor, Math.min(minSpan, duration)), duration);
  const k = span > 0 ? (at - view.t0) / span : 0.5;
  const t0 = at - k * target;
  return clampView({ t0, t1: t0 + target }, duration, minSpan);
}

/** Move the view by `dt` seconds, stopping at either end. */
export function panBy(view: View, dt: number, duration: number, minSpan = MIN_SPAN): View {
  return clampView({ t0: view.t0 + dt, t1: view.t1 + dt }, duration, minSpan);
}

/** A view of `span` seconds centred on `t`. */
export function centreOn(t: number, span: number, duration: number, minSpan = MIN_SPAN): View {
  return clampView({ t0: t - span / 2, t1: t + span / 2 }, duration, minSpan);
}

/**
 * Where the view goes while playing: unchanged while `t` is inside it (short of the
 * last 5%), else the next page, with `t` near its left edge.
 */
export function follow(view: View, t: number, duration: number): View {
  const span = view.t1 - view.t0;
  if (t >= view.t0 && t <= view.t1 - span * 0.05) return view;
  return clampView({ t0: t - span * 0.05, t1: t - span * 0.05 + span }, duration);
}

/** How many buckets to ask `/trace` for: one per CSS pixel of the plot, at least 2. */
export function bucketCount(widthPx: number): number {
  return Math.max(2, Math.round(Number.isFinite(widthPx) ? widthPx : 0));
}

/** A span fetched from `/trace`, and the bucket count asked for. */
export type Fetched = { t0: number; t1: number; px: number };

/** The span (and bucket count) to fetch for a view: the view and one view's width each side. */
export function fetchSpan(view: View, widthPx: number, duration: number): Fetched {
  const span = view.t1 - view.t0;
  const t0 = Math.max(0, view.t0 - span);
  const t1 = Math.min(duration, view.t1 + span);
  const perSecond = bucketCount(widthPx) / Math.max(span, 1e-9);
  return { t0, t1, px: bucketCount((t1 - t0) * perSecond) };
}

/**
 * Whether the data fetched still serves a view: it covers the view and a quarter of it
 * each side (or the video's end), and its buckets are neither twice too coarse nor
 * twice too fine for the plot's width.
 */
export function covers(fetched: Fetched | null, view: View, widthPx: number, duration: number): boolean {
  if (!fetched) return false;
  const span = view.t1 - view.t0;
  const margin = span * 0.25;
  const need0 = Math.max(0, view.t0 - margin);
  const need1 = Math.min(duration, view.t1 + margin);
  const eps = 1e-6 * Math.max(1, duration);
  if (fetched.t0 > need0 + eps || fetched.t1 < need1 - eps) return false;
  const have = (fetched.t1 - fetched.t0) / fetched.px; // seconds per bucket
  const want = span / bucketCount(widthPx);
  return have <= want * 2 && have >= want / 2;
}

/** Index of the first value in sorted `xs` that is >= `x`. */
export function lowerBound(xs: ArrayLike<number>, x: number): number {
  let lo = 0;
  let hi = xs.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (xs[mid]! < x) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/**
 * The breathing rate around `t`, in Hz: one over the median interval between the
 * inhales within `half` seconds of it. Null with fewer than three inhales there.
 */
export function rateAt(inhales: ArrayLike<number>, t: number, half = 3): number | null {
  const a = lowerBound(inhales, t - half);
  const b = lowerBound(inhales, t + half);
  if (b - a < 3) return null;
  const gaps: number[] = [];
  for (let i = a + 1; i < b; i++) gaps.push(inhales[i]! - inhales[i - 1]!);
  gaps.sort((x, y) => x - y);
  const m = gaps.length;
  const median = m % 2 ? gaps[(m - 1) / 2]! : (gaps[m / 2 - 1]! + gaps[m / 2]!) / 2;
  return median > 0 ? 1 / median : null;
}

type Change = "view" | "playhead";
type Listener = (change: Change) => void;

/**
 * One video's view and playhead. The plot, seek bar, crop and clock subscribe and
 * update themselves imperatively, so panning and playing never re-render React.
 */
export class TraceModel {
  readonly duration: number;
  /** Every inhale of the video (from the whole-video trace), seconds from origin. */
  readonly inhales: readonly number[];
  view: View;
  playhead = 0;
  private listeners = new Set<Listener>();

  constructor(duration: number, inhales: readonly number[] = [], initialSpan = 20) {
    this.duration = Math.max(0, duration);
    this.inhales = inhales;
    this.view = clampView({ t0: 0, t1: Math.min(initialSpan, this.duration) }, this.duration);
  }

  subscribe(fn: Listener): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  private emit(change: Change) {
    for (const fn of this.listeners) fn(change);
  }

  setView(view: View) {
    const next = clampView(view, this.duration);
    if (next.t0 === this.view.t0 && next.t1 === this.view.t1) return;
    this.view = next;
    this.emit("view");
  }

  zoom(at: number, factor: number) {
    this.setView(zoomAbout(this.view, at, factor, this.duration));
  }

  pan(dt: number) {
    this.setView(panBy(this.view, dt, this.duration));
  }

  /** The whole video. */
  reset() {
    this.setView({ t0: 0, t1: this.duration });
  }

  /** Move the playhead; with `followView`, page the view along as playing does. */
  setPlayhead(t: number, followView = false) {
    const next = Math.min(Math.max(t, 0), this.duration);
    if (followView) this.setView(follow(this.view, next, this.duration));
    if (next === this.playhead) return;
    this.playhead = next;
    this.emit("playhead");
  }
}

/** Fraction of buckets at each end left out of the vertical range: a rare artefact
 * (a lick, a jump) must not squash every breath into a strip. */
export const RANGE_TAIL = 0.002;

/**
 * The vertical range of a trace from its per-bucket `lo` and `hi` (nulls skipped): the
 * `tail` quantile of the lows to the `1 - tail` quantile of the highs, padded by 5%.
 */
export function valueRange(lo: (number | null)[], hi: (number | null)[], tail = RANGE_TAIL): [number, number] {
  const finite = (xs: (number | null)[]) =>
    Float64Array.from(xs.filter((x): x is number => x !== null && Number.isFinite(x))).sort();
  const l = finite(lo);
  const h = finite(hi);
  if (!l.length || !h.length) return [-1, 1];
  const a = l[Math.min(l.length - 1, Math.floor(tail * l.length))]!;
  const b = h[Math.max(0, Math.ceil((1 - tail) * h.length) - 1)]!;
  if (!(b > a)) return [a - 1, a + 1];
  const pad = (b - a) * 0.05;
  return [a - pad, b + pad];
}

/**
 * The vertical range of the buckets of a trace that fall inside `view` (`t` sorted):
 * `valueRange` of that stretch alone, so a quiet stretch fills the plot as a loud one
 * does. Null when no bucket falls inside.
 */
export function visibleRange(
  t: ArrayLike<number>,
  lo: (number | null)[],
  hi: (number | null)[],
  view: View,
  tail = RANGE_TAIL,
): [number, number] | null {
  const a = lowerBound(t, view.t0);
  const b = lowerBound(t, view.t1 + 1e-9);
  if (b <= a) return null;
  return valueRange(lo.slice(a, b), hi.slice(a, b), tail);
}

/**
 * One line through a min/max envelope, as uPlot data (`x` non-decreasing, `null` a
 * gap): a bucket whose `lo` and `hi` are equal (the samples themselves) gives one
 * point; any other gives two at its time, `lo` and `hi`, the one nearer the point
 * before first (for the first bucket: the one farther from the next bucket), so the
 * line climbs a rising slope and falls down a falling one without zigzagging, and a
 * spike one sample wide still reaches its top. Drawn as a single stroke it reads as
 * the signal at any zoom; with many samples per bucket it fills the envelope.
 */
export function envelopePath(
  t: ArrayLike<number>,
  lo: ArrayLike<number | null>,
  hi: ArrayLike<number | null>,
): [number[], (number | null)[]] {
  const xs: number[] = [];
  const ys: (number | null)[] = [];
  let prev: number | null = null;
  const n = t.length;
  for (let i = 0; i < n; i++) {
    const a = lo[i];
    const b = hi[i];
    const x = t[i]!;
    if (a === null || b === null || a === undefined || b === undefined || !Number.isFinite(a) || !Number.isFinite(b)) {
      xs.push(x);
      ys.push(null);
      prev = null;
      continue;
    }
    if (a === b) {
      xs.push(x);
      ys.push(a);
      prev = a;
      continue;
    }
    let loFirst: boolean;
    if (prev !== null) loFirst = Math.abs(prev - a) <= Math.abs(prev - b);
    else {
      const na = lo[i + 1];
      const nb = hi[i + 1];
      const next = na !== null && na !== undefined && nb !== null && nb !== undefined ? (na + nb) / 2 : null;
      loFirst = next === null ? true : Math.abs(next - b) <= Math.abs(next - a);
    }
    const first: number = loFirst ? a : b;
    const second: number = loFirst ? b : a;
    xs.push(x, x);
    ys.push(first, second);
    prev = second;
  }
  return [xs, ys];
}

/** How far either edge of the vertical range may be from the one needed before the plot rescales, as a fraction of the needed height. */
export const RESCALE_TOLERANCE = 0.15;

/**
 * The vertical range to show: the current one while both its edges are within
 * `tolerance` of the needed range's height from the needed edges, else the needed one,
 * so small changes while panning do not make the trace jump.
 */
export function nextRange(
  current: [number, number],
  need: [number, number],
  tolerance = RESCALE_TOLERANCE,
): [number, number] {
  const h = need[1] - need[0];
  if (!(h > 0)) return current;
  const close = Math.abs(current[0] - need[0]) <= tolerance * h && Math.abs(current[1] - need[1]) <= tolerance * h;
  return close ? current : need;
}

// Choosing the visible window: a range dragged out, an edge moved, a size typed.

/** The view between two times in either order (a range dragged out), cut to the video. */
export function selectView(a: number, b: number, duration: number, minSpan = MIN_SPAN): View {
  const t0 = Math.max(0, Math.min(a, b));
  const t1 = Math.min(duration, Math.max(a, b));
  const span = Math.max(t1 - t0, Math.min(minSpan, duration));
  return centreOn((t0 + t1) / 2, span, duration, minSpan);
}

/** The view with one edge moved to `t`, the other kept (at least `minSpan` between them). */
export function resizeView(view: View, edge: "start" | "end", t: number, duration: number, minSpan = MIN_SPAN): View {
  const min = Math.min(minSpan, duration);
  if (edge === "start") {
    const t0 = Math.min(Math.max(0, t), view.t1 - min);
    return clampView({ t0, t1: view.t1 }, duration, minSpan);
  }
  const t1 = Math.max(Math.min(duration, t), view.t0 + min);
  return clampView({ t0: view.t0, t1 }, duration, minSpan);
}

/** A view of `span` seconds about the view's centre, kept inside the video. */
export function spanView(view: View, span: number, duration: number, minSpan = MIN_SPAN): View {
  return centreOn((view.t0 + view.t1) / 2, span, duration, minSpan);
}

/** The window sizes offered beside the size field, in seconds (`Infinity`: the whole video). */
export const SPAN_PRESETS: { label: string; span: number }[] = [
  { label: "1 s", span: 1 },
  { label: "5 s", span: 5 },
  { label: "10 s", span: 10 },
  { label: "30 s", span: 30 },
  { label: "1 min", span: 60 },
  { label: "All", span: Infinity },
];

/** A window size as the field shows it, in seconds: "0.75", "2.5", "20", "300". */
export function formatSpan(seconds: number): string {
  if (!Number.isFinite(seconds)) return "";
  const digits = seconds >= 100 ? 0 : seconds >= 10 ? 1 : 2;
  return String(+seconds.toFixed(digits));
}

/** Seconds from what is typed in the size field: "20", "2.5 s", "90s", "2 min", "1:30"; null when not understood or not above 0. */
export function parseSpan(text: string): number | null {
  const s = text.trim().toLowerCase();
  let v: number;
  const clock = /^(\d+):([0-5]?\d(?:\.\d+)?)$/.exec(s);
  const unit = /^(\d*\.?\d+)\s*(s|sec|m|min)?$/.exec(s);
  if (clock) v = Number(clock[1]) * 60 + Number(clock[2]);
  else if (unit) v = Number(unit[1]) * (unit[2] === "m" || unit[2] === "min" ? 60 : 1);
  else return null;
  return Number.isFinite(v) && v > 0 ? v : null;
}

// The Labels screen's pure helpers: rate bins from a trace, a detector's bounds, the
// tables' sorting and row selection, the counts' words. Kept apart from React and uPlot
// so each is tested on its own (logic.test.ts).
import type { Bin } from "@/lib/bins";
import { bucketCount, type Fetched, type View } from "@/lib/trace";
import type { DetectorSchema, LabelTrace, LabelVideo, Selection } from "@/lib/types";

/** The marks in the order Ctrl+E cycles them (the Qt page's `TuneState.SELECTIONS`). */
export const SELECTIONS: Selection[] = [null, "include", "exclude"];
export const SELECTION_LABEL = { null: "unset", include: "include", exclude: "exclude" } as const;
export const selectionLabel = (s: Selection) => SELECTION_LABEL[s ?? "null"];

/** The mark after `s` in the cycle unset, include, exclude. */
export function nextSelection(s: Selection): Selection {
  return SELECTIONS[(SELECTIONS.indexOf(s) + 1) % SELECTIONS.length]!;
}

/** The rate band "Reset band" goes back to (Hz). */
export const RATE_BAND: [number, number] = [2, 15];
/** The rate histogram's (and the band's) range (Hz), as the Qt page's `HIST_MAX_HZ`. */
export const HIST_MAX_HZ = 20;
/** Markers are drawn (and sent) only for windows up to this long (s). */
export const MARKER_MAX_WINDOW_S = 60;
/** The shortest window the view zooms to (s). */
export const MIN_WINDOW_S = 0.5;

/**
 * The rate of a `LabelTrace` as square bins: binned, one bar `width` wide about each
 * centre; else a bar from each breath's inhale to the next (the last one as long as its
 * own period).
 */
export function rateBinsOf(rate: LabelTrace["rate"] | undefined): Bin[] {
  if (!rate) return [];
  const n = Math.min(rate.t.length, rate.hz.length);
  const out: Bin[] = [];
  for (let i = 0; i < n; i++) {
    const t = rate.t[i]!;
    const hz = rate.hz[i] ?? null;
    if (rate.binned) out.push({ start: t - rate.width / 2, end: t + rate.width / 2, value: hz });
    else {
      const end = i + 1 < n ? rate.t[i + 1]! : hz && hz > 0 ? t + 1 / hz : t + rate.width;
      out.push({ start: t, end, value: hz });
    }
  }
  return out;
}

/** The most buckets one `/trace` request may ask for (the server's `MAX_PX`). */
export const MAX_PX = 20000;

/**
 * The span (and bucket count) to fetch for a view: the view and up to one view's width
 * each side, but never past `MARKER_MAX_WINDOW_S` in all while the view itself is that
 * short (the server sends the inhale and exhale marks only for such spans).
 */
export function labelFetch(view: View, widthPx: number, duration: number): Fetched & { margin: number } {
  const span = Math.max(view.t1 - view.t0, 1e-9);
  const margin = span <= MARKER_MAX_WINDOW_S ? Math.max(0, Math.min(span, (MARKER_MAX_WINDOW_S - span) / 2)) : span;
  const t0 = Math.max(0, view.t0 - margin);
  const t1 = Math.min(duration, view.t1 + margin);
  const perSecond = bucketCount(widthPx) / span;
  return { t0, t1, px: Math.min(MAX_PX, bucketCount((t1 - t0) * perSecond)), margin };
}

/** Whether the data fetched still serve a view: the view (and a quarter of the margin each side), the marks, the resolution. */
export function labelCovers(fetched: Fetched | null, view: View, widthPx: number, duration: number): boolean {
  if (!fetched) return false;
  const span = view.t1 - view.t0;
  if (span <= MARKER_MAX_WINDOW_S && fetched.t1 - fetched.t0 > MARKER_MAX_WINDOW_S + 1e-6) return false;
  const { margin } = labelFetch(view, widthPx, duration);
  const eps = 1e-6 * Math.max(1, duration);
  if (fetched.t0 > Math.max(0, view.t0 - margin / 4) + eps || fetched.t1 < Math.min(duration, view.t1 + margin / 4) - eps) return false;
  const have = (fetched.t1 - fetched.t0) / fetched.px;
  const want = span / bucketCount(widthPx);
  return have <= want * 2 && have >= want / 2;
}

/**
 * A track's y range from the limits typed: both given, those (when max is above min);
 * one given, that end with the other following the data in view (`seen`, padded 12%,
 * as the Qt page); none, null (the track fits the data itself).
 */
export function typedRange(texts: readonly [string, string], seen: [number, number] | null): [number, number] | null {
  const parse = (s: string) => (s.trim() === "" ? null : Number(s));
  let lo = parse(texts[0]);
  let hi = parse(texts[1]);
  if (lo !== null && !Number.isFinite(lo)) lo = null;
  if (hi !== null && !Number.isFinite(hi)) hi = null;
  if (lo === null && hi === null) return null;
  if (lo === null || hi === null) {
    if (!seen) return null;
    const pad = 0.12 * (seen[1] - seen[0] || 1);
    lo ??= seen[0] - pad;
    hi ??= seen[1] + pad;
  }
  return hi > lo ? [lo, hi] : null;
}

/** The min and max of `ys` at the `ts` inside `[t0, t1]` (both sorted by time); null when none. */
export function seenRange(ts: ArrayLike<number>, ys: ArrayLike<number | null>, t0: number, t1: number): [number, number] | null {
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < ts.length; i++) {
    const t = ts[i]!;
    if (t < t0 || t > t1) continue;
    const y = ys[i];
    if (y === null || y === undefined || !Number.isFinite(y)) continue;
    if (y < lo) lo = y;
    if (y > hi) hi = y;
  }
  return lo <= hi ? [lo, hi] : null;
}

type Param = DetectorSchema["params"][number];

/** A parameter's bounds as a short text: "> 0", "(0, 1)", "[0, 5]", "≤ 5"; "" when free. */
export function boundText(p: Param): string {
  const lo = p.gt ?? p.ge;
  const hi = p.lt ?? p.le;
  if (lo !== null && hi !== null) return `${p.gt !== null ? "(" : "["}${lo}, ${hi}${p.lt !== null ? ")" : "]"}`;
  if (p.gt !== null) return `> ${p.gt}`;
  if (p.ge !== null) return `≥ ${p.ge}`;
  if (p.lt !== null) return `< ${p.lt}`;
  if (p.le !== null) return `≤ ${p.le}`;
  return "";
}

/** Why a typed value does not fit a parameter, or null when it does. */
export function paramProblem(p: Param, text: string): string | null {
  const s = text.trim();
  if (!s) return "give a number";
  const x = Number(s);
  if (!Number.isFinite(x)) return "not a number";
  if (p.gt !== null && !(x > p.gt)) return `must be above ${p.gt}`;
  if (p.ge !== null && !(x >= p.ge)) return `must be at least ${p.ge}`;
  if (p.lt !== null && !(x < p.lt)) return `must be below ${p.lt}`;
  if (p.le !== null && !(x <= p.le)) return `must be at most ${p.le}`;
  return null;
}

/** The detector card's fields: each parameter's text, from the clip's values or the defaults. */
export function paramTexts(schema: DetectorSchema | undefined, params: Record<string, number> = {}): Record<string, string> {
  const out: Record<string, string> = {};
  for (const p of schema?.params ?? []) out[p.name] = String(params[p.name] ?? p.default);
  return out;
}

/** The parameters as numbers when every field fits its bounds; else null. */
export function parseParams(schema: DetectorSchema | undefined, texts: Record<string, string>): Record<string, number> | null {
  if (!schema) return null;
  const out: Record<string, number> = {};
  for (const p of schema.params) {
    const t = texts[p.name] ?? "";
    if (paramProblem(p, t)) return null;
    out[p.name] = Number(t);
  }
  return out;
}

/**
 * The parameters that differ from the detector's defaults, as the Qt page's
 * `describe` words them ("prominence_frac=0.3"). The server sends this text as
 * `changed`; an older answer (or the mocks) sends a boolean, then it is worked out here
 * when the parameters are known.
 */
export function changedText(changed: unknown, schema?: DetectorSchema, params?: Record<string, number>): string {
  if (typeof changed === "string") return changed;
  if (schema && params)
    return schema.params
      .filter((p) => params[p.name] !== undefined && params[p.name] !== p.default)
      .map((p) => `${p.name}=${+params[p.name]!.toPrecision(6)}`)
      .join(", ");
  return changed ? "changed" : "";
}

// ---- tables ---------------------------------------------------------------------------

/** A sort: a column and its direction; null: the list's order. */
export type Sort = { column: string; desc: boolean } | null;

/** A header click: descending, then ascending, then off (the Qt Methods table's cycle). */
export function nextSort(sort: Sort, column: string): Sort {
  if (!sort || sort.column !== column) return { column, desc: true };
  if (sort.desc) return { column, desc: false };
  return null;
}

type Value = string | number | boolean | null | undefined;

/** Keys in the table's order: the list's, or by the column's value (empty values last). */
export function sortKeys<R extends { key: string }>(rows: readonly R[], sort: Sort, value: (r: R, column: string) => Value): string[] {
  const keys = rows.map((r) => r.key);
  if (!sort) return keys;
  const missing = (v: Value) => v === null || v === undefined || v === "" || (typeof v === "number" && Number.isNaN(v));
  const present = rows.filter((r) => !missing(value(r, sort.column)));
  const absent = rows.filter((r) => missing(value(r, sort.column)));
  present.sort((a, b) => {
    const x = value(a, sort.column)!;
    const y = value(b, sort.column)!;
    const c = typeof x === "string" && typeof y === "string" ? x.localeCompare(y) : Number(x) - Number(y);
    return sort.desc ? -c : c;
  });
  return [...present, ...absent].map((r) => r.key);
}

/**
 * Rows picked after a click on `key` in a table shown in `order`: alone; with Ctrl
 * (or Cmd) added or taken away; with Shift the run from the last one clicked.
 */
export function pickRows(
  picked: readonly string[],
  order: readonly string[],
  key: string,
  anchor: string | null,
  mods: { ctrl?: boolean; shift?: boolean },
): string[] {
  if (mods.shift && anchor && order.includes(anchor)) {
    const a = order.indexOf(anchor);
    const b = order.indexOf(key);
    const run = order.slice(Math.min(a, b), Math.max(a, b) + 1);
    return mods.ctrl ? [...new Set([...picked, ...run])] : run;
  }
  if (mods.ctrl) return picked.includes(key) ? picked.filter((k) => k !== key) : [...picked, key];
  return [key];
}

/** The video `step` places from `key` in `order`, wrapping round (N / P, < / >). */
export function stepKey(order: readonly string[], key: string | null, step: number): string | null {
  if (!order.length) return null;
  const i = key === null ? -1 : order.indexOf(key);
  if (i < 0) return order[0]!;
  return order[(((i + step) % order.length) + order.length) % order.length]!;
}

/** The clip order N / P walk: the sorted table's when it holds the same videos, else the list's. */
export function walkOrder(videos: readonly LabelVideo[], sorted: readonly string[] | null): string[] {
  const keys = videos.map((v) => v.key);
  if (!sorted || sorted.length !== keys.length) return keys;
  const have = new Set(keys);
  return sorted.every((k) => have.has(k)) ? [...sorted] : keys;
}

/** A number for a table cell: "-" when missing, else with `digits` decimals. */
export function cell(v: number | null | undefined, digits: number): string {
  return v === null || v === undefined || !Number.isFinite(v) ? "-" : v.toFixed(digits);
}

/** The Methods table's metric columns: the server's METRICS names, the Qt headers, the digits of a video's row. */
export const METRIC_COLUMNS: { name: string; label: string; digits: number }[] = [
  { name: "inhales", label: "inhales", digits: 0 },
  { name: "exhales", label: "exhales", digits: 0 },
  { name: "mean_rate", label: "mean rate (Hz)", digits: 2 },
  { name: "outside", label: "out of band", digits: 0 },
  { name: "ie_median", label: "I>E median (s)", digits: 3 },
  { name: "ei_median", label: "E>I median (s)", digits: 3 },
  { name: "ii_breaks", label: "I>I breaks", digits: 0 },
  { name: "ee_breaks", label: "E>E breaks", digits: 0 },
  { name: "amplitude", label: "amplitude", digits: 3 },
  { name: "snr_db", label: "SNR (dB)", digits: 1 },
  { name: "spans", label: "spans", digits: 0 },
];
/** Counts drawn in `poor` when above zero. */
export const FLAGGED_METRICS = new Set(["outside", "ii_breaks", "ee_breaks"]);

/** Seconds as the span table and the event table write them. */
export const secs = (t: number, digits = 2) => t.toFixed(digits);

/** A time typed into the span table: a number of seconds, or null. */
export function parseSeconds(text: string): number | null {
  const s = text.trim().replace(/s$/, "").trim();
  if (!s) return null;
  const x = Number(s);
  return Number.isFinite(x) ? x : null;
}

/** "3 videos", "1 video". */
export const videos = (n: number) => `${n} video${n === 1 ? "" : "s"}`;

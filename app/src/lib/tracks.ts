// The Breathing screen's stacked tracks: which are shown, how tall each is, and the
// values they read at a time (the rate) or for a choice (the quality measure).
import type { Quality, Trace, Windows } from "./types";
import { lowerBound } from "./trace";

export type TrackId = "trace" | "onset" | "rate" | "quality";
export type Marks = "inhales" | "peaks";

/** The tracks top to bottom, with their chip label and height weight. */
export const TRACKS: { id: TrackId; chip: string; weight: number }[] = [
  { id: "trace", chip: "Trace", weight: 3 },
  { id: "onset", chip: "Onset P", weight: 1 },
  { id: "rate", chip: "Rate", weight: 1 },
  { id: "quality", chip: "Quality", weight: 1 },
];

/** The shortest a track other than the trace gets (CSS px). */
export const MIN_TRACK = 44;

export type Slot = { id: TrackId; top: number; height: number };

/**
 * Whole-pixel slots for the `shown` tracks in `height` px: each its weight's share (the
 * trace three times the others, so about half with all four), the others at least
 * `min` (taken from the trace), the rounding left over given to the trace.
 */
export function layoutTracks(height: number, shown: readonly TrackId[], min = MIN_TRACK): Slot[] {
  const ids = TRACKS.filter((t) => shown.includes(t.id));
  const total = Math.max(0, Math.floor(height));
  if (!ids.length) return [];
  const weight = ids.reduce((a, t) => a + t.weight, 0);
  const sizes = ids.map((t) => Math.floor((total * t.weight) / weight));
  const big = ids.findIndex((t) => t.id === "trace");
  if (big >= 0 && ids.length > 1) {
    const floor = Math.min(min, Math.floor(total / (ids.length + 1)));
    ids.forEach((_, i) => {
      if (i !== big && sizes[i]! < floor) {
        sizes[big]! -= floor - sizes[i]!;
        sizes[i] = floor;
      }
    });
  }
  const used = sizes.reduce((a, b) => a + b, 0);
  sizes[big >= 0 ? big : 0]! += total - used;
  let top = 0;
  return ids.map((t, i) => {
    const slot = { id: t.id, top, height: sizes[i]! };
    top += sizes[i]!;
    return slot;
  });
}

export type Shown = Record<TrackId, boolean>;
export const ALL_SHOWN: Shown = { trace: true, onset: true, rate: true, quality: true };

/** The tracks to draw: those chosen that this video has (no onset head, no quality windows: left out). */
export function visibleTracks(chosen: Shown, available: Shown): TrackId[] {
  return TRACKS.map((t) => t.id).filter((id) => chosen[id] && available[id]);
}

/** Show or hide one track; hiding the last one shown is refused (the screen keeps one). */
export function toggleTrack(chosen: Shown, id: TrackId, available: Shown): Shown {
  const next = { ...chosen, [id]: !chosen[id] };
  return visibleTracks(next, available).length ? next : chosen;
}

const TRACKS_KEY = "zephyr.tracks";
const MARKS_KEY = "zephyr.marks";

export function loadShown(): Shown {
  try {
    const raw = JSON.parse(localStorage.getItem(TRACKS_KEY) ?? "null") as Partial<Shown> | null;
    if (!raw || typeof raw !== "object") return ALL_SHOWN;
    const out = { ...ALL_SHOWN };
    for (const t of TRACKS) if (typeof raw[t.id] === "boolean") out[t.id] = raw[t.id]!;
    return out;
  } catch {
    return ALL_SHOWN;
  }
}

export function saveShown(shown: Shown): void {
  try {
    localStorage.setItem(TRACKS_KEY, JSON.stringify(shown));
  } catch {
    // Without storage the choice lasts until the page closes.
  }
}

export function loadMarks(): Marks {
  try {
    return localStorage.getItem(MARKS_KEY) === "peaks" ? "peaks" : "inhales";
  } catch {
    return "inhales";
  }
}

export function saveMarks(marks: Marks): void {
  try {
    localStorage.setItem(MARKS_KEY, marks);
  } catch {
    // As above.
  }
}

/** The breathing rate at `t` (Hz) from `Trace.rate`: its bin's, null in a gap or outside them. */
export function rateAt(rate: Trace["rate"] | undefined, t: number): number | null {
  if (!rate?.start?.length) return null;
  const i = lowerBound(rate.start, t + 1e-9) - 1; // the last bin starting at or before t
  if (i < 0 || !(t < rate.end[i]!)) return null;
  return rate.hz[i] ?? null;
}

/** The rate of each breath (Hz) from sorted inhales: a breath longer than `maxBreath` seconds is a pause and left out (as the server's bins). */
export function breathRates(inhales: readonly number[], maxBreath = 2): number[] {
  const out: number[] = [];
  for (let i = 1; i < inhales.length; i++) {
    const d = inhales[i]! - inhales[i - 1]!;
    if (d > 0 && d <= maxBreath) out.push(1 / d);
  }
  return out;
}

/** The vertical range of the rate track: the given rates (each breath's), padded, from 0 when near it. */
export function rateRange(hz: readonly number[]): [number, number] {
  const ok = hz.filter((x) => Number.isFinite(x) && x > 0);
  if (!ok.length) return [0, 10];
  let lo = Math.min(...ok);
  let hi = Math.max(...ok);
  if (hi - lo < 1) {
    lo -= 0.5;
    hi += 0.5;
  }
  const pad = (hi - lo) * 0.12;
  return [Math.max(0, lo - pad), hi + pad];
}

export type Measure = Quality["measures"][number];

/** The measure the quality track shows: the one chosen while the quality still lists it, else the first. */
export function chooseMeasure(quality: Quality | null, chosen: string | null): Measure | undefined {
  if (!quality?.measures.length) return undefined;
  return quality.measures.find((m) => m.name === chosen) ?? quality.measures[0];
}

/** The quality track's vertical range: every window's value and the good range, padded. */
export function windowsRange(w: Windows | null): [number, number] {
  const vals: number[] = [];
  for (const x of w?.windows ?? []) if (x.value !== null && Number.isFinite(x.value)) vals.push(x.value);
  if (w?.good_range) vals.push(w.good_range[0], w.good_range[1]);
  if (!vals.length) return [0, 1];
  const lo = Math.min(...vals);
  const hi = Math.max(...vals);
  const pad = hi > lo ? (hi - lo) * 0.15 : Math.max(Math.abs(lo) * 0.1, 0.5);
  return [lo - pad, hi + pad];
}

/** "per 10 s window": the windows' usual length, for the quality track's label. */
export function windowLabel(w: Windows | null): string {
  const first = w?.windows[0];
  if (!first) return "per window";
  const len = first.end - first.start;
  return `per ${len >= 10 ? Math.round(len) : +len.toFixed(1)} s window`;
}

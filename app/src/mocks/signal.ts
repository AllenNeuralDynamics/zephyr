// A made-up but breathing-like recording for the mock server: a 60 Hz signal whose
// rate wanders between about 2 and 10 Hz, its inhales, an onset probability, and a few
// noisy stretches that the quality windows mark as beyond the good range, and a held
// breath (`PAUSE`). A stem ending in `_noisy` is noisy throughout, so every one of its
// windows is flagged.
import type { QRow, Quality, Trace, Windows } from "@/lib/types";

export const FS = 60;
/** Switches for screenshots and tests: `onsetHead: false` is a network without an onset head. */
export const mockFlags = { onsetHead: true };
export const ORIGIN = 12.5;
const WINDOW = 10;
/** A breath held (no inhales) in every recording but a noisy one: the rate has a gap there. */
export const PAUSE: [number, number] = [95, 99.5];

function rng(seed: number) {
  let s = seed >>> 0 || 1;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export const seedOf = (stem: string) => [...stem].reduce((a, c) => (a * 31 + c.charCodeAt(0)) >>> 0, 7);

export type Recording = {
  duration: number;
  y: Float32Array;
  onset: Float32Array;
  inhales: number[];
  /** DSP-like peaks and troughs of the signal: its highest and lowest sample per breath. */
  peaks: number[];
  troughs: number[];
  /** Each breath, from one inhale to the next, at 1 / its length. */
  breaths: { start: number; end: number; hz: number }[];
  /** Indices of the 10 s windows made noisy. */
  noisy: Set<number>;
};

const cache = new Map<string, Recording>();

export function recording(stem: string): Recording {
  const hit = cache.get(stem);
  if (hit) return hit;
  const seed = seedOf(stem);
  const r = rng(seed);
  const duration = 180 + (seed % 5) * 30; // 3 to 5 minutes
  const n = Math.round(duration * FS);
  const windows = Math.ceil(duration / WINDOW);
  const noisy = new Set<number>();
  if (stem.endsWith("_noisy")) for (let i = 0; i < windows; i++) noisy.add(i);
  else while (noisy.size < 3) noisy.add(1 + Math.floor(r() * (windows - 2)));

  const y = new Float32Array(n);
  const onset = new Float32Array(n);
  const inhales: number[] = [];
  const conf: number[] = [];
  let f = 3 + r() * 4;
  let target = f;
  let nextChange = 0;
  let ph = Math.PI * 1.5;
  let amp = 1;
  let ampTarget = 1;
  const dt = 1 / FS;
  for (let i = 0; i < n; i++) {
    const t = i * dt;
    if (t >= nextChange) {
      target = 2 + r() * 8;
      ampTarget = 0.6 + r() * 0.6;
      nextChange = t + 2 + r() * 6;
    }
    f += (target - f) * (dt / 1.5);
    amp += (ampTarget - amp) * (dt / 2);
    const held = !stem.endsWith("_noisy") && t >= PAUSE[0] && t < PAUSE[1];
    if (!held) ph += 2 * Math.PI * f * dt;
    if (ph >= 2 * Math.PI) {
      ph -= 2 * Math.PI;
      inhales.push(t);
      const bad = noisy.has(Math.floor(t / WINDOW));
      conf.push(bad ? 0.3 + r() * 0.4 : 0.75 + r() * 0.24);
    }
    const bad = noisy.has(Math.floor(t / WINDOW));
    const noise = (r() - 0.5) * (bad ? 1.1 : 0.1);
    y[i] = amp * (Math.sin(ph) + 0.32 * Math.sin(2 * ph + 0.6)) + 0.25 * Math.sin((2 * Math.PI * t) / 41) + noise;
  }
  // Onset probability: a narrow peak at each inhale, scaled by how sure the network was.
  inhales.forEach((t, k) => {
    const c = Math.round(t * FS);
    for (let j = Math.max(0, c - 4); j <= Math.min(n - 1, c + 4); j++) {
      const d = (j / FS - t) / 0.025;
      onset[j] = Math.max(onset[j]!, conf[k]! * Math.exp(-d * d));
    }
  });
  // Peaks and troughs: the extremes of the signal between consecutive inhales, as a
  // peak detector on the trace would find them (it also finds some in noisy stretches).
  const peaks: number[] = [];
  const troughs: number[] = [];
  for (let k = 0; k + 1 < inhales.length; k++) {
    const a = Math.round(inhales[k]! * FS);
    const b = Math.round(inhales[k + 1]! * FS);
    let hi = a;
    let lo = a;
    for (let j = a; j < b; j++) {
      if (y[j]! > y[hi]!) hi = j;
      if (y[j]! < y[lo]!) lo = j;
    }
    peaks.push(hi / FS);
    troughs.push(lo / FS);
  }
  const breaths: Recording["breaths"] = [];
  for (let k = 1; k < inhales.length; k++) {
    const gap = inhales[k]! - inhales[k - 1]!;
    breaths.push({ start: inhales[k - 1]!, end: inhales[k]!, hz: 1 / gap });
  }
  const rec = { duration: n / FS, y, onset, inhales, peaks, troughs, breaths, noisy };
  cache.set(stem, rec);
  return rec;
}

/** `/trace` as the server does it: min/max per bucket over `[t0, t1]`, empty buckets dropped. */
export function traceOf(stem: string, t0q: number | null, t1q: number | null, pxq: number | null): Trace {
  const rec = recording(stem);
  const t0 = Math.max(0, t0q ?? 0);
  const t1 = Math.min(rec.duration, t1q ?? rec.duration);
  const px = Math.max(1, Math.floor(pxq ?? 1200));
  const a = Math.max(0, Math.ceil(t0 * FS - 1e-9));
  const b = Math.min(rec.y.length - 1, Math.floor(t1 * FS + 1e-9));
  const t: number[] = [];
  const lo: number[] = [];
  const hi: number[] = [];
  const onset: number[] = [];
  if (b >= a && t1 > t0) {
    if (b - a + 1 <= px) {
      for (let i = a; i <= b; i++) {
        t.push(i / FS);
        lo.push(rec.y[i]!);
        hi.push(rec.y[i]!);
        onset.push(rec.onset[i]!);
      }
    } else {
      const w = (t1 - t0) / px;
      let k = -1;
      for (let i = a; i <= b; i++) {
        const kk = Math.min(px - 1, Math.floor((i / FS - t0) / w));
        const v = rec.y[i]!;
        if (kk !== k) {
          k = kk;
          t.push(t0 + (k + 0.5) * w);
          lo.push(v);
          hi.push(v);
          onset.push(rec.onset[i]!);
        } else {
          const j = t.length - 1;
          if (v < lo[j]!) lo[j] = v;
          if (v > hi[j]!) hi[j] = v;
          if (rec.onset[i]! > onset[j]!) onset[j] = rec.onset[i]!;
        }
      }
    }
  }
  const inside = (x: number) => x >= t0 && x <= t1;
  return {
    origin: ORIGIN,
    duration: rec.duration,
    t,
    lo,
    hi,
    onset: mockFlags.onsetHead ? onset : [],
    inhales: rec.inhales.filter(inside),
    threshold: mockFlags.onsetHead ? 0.5 : null,
    peaks: rec.peaks.filter(inside),
    troughs: rec.troughs.filter(inside),
    rate: rateOf(rec, t0, t1, px),
  };
}

const MAX_BREATH = 2;
const RATE_STEPS = [0.5, 1, 2, 5, 10, 15, 30, 60];
const RATE_BIN_PX = 16;

/** The rate over `[t0, t1]` as the server bins it (`decimate.rate_bins`): each breath, or zoomed out the mean per fixed-width bin. */
export function rateOf(rec: Pick<Recording, "breaths">, t0: number, t1: number, px: number): Trace["rate"] {
  const out: Trace["rate"] = { start: [], end: [], hz: [] };
  if (!(t1 > t0) || px < 1) return out;
  const breaths = rec.breaths.filter((b) => b.end - b.start > 0 && b.end - b.start <= MAX_BREATH && b.end > t0 && b.start < t1);
  const target = (RATE_BIN_PX * (t1 - t0)) / px;
  const step = RATE_STEPS.filter((x) => x <= target).pop();
  if (step === undefined) {
    for (const b of breaths) {
      out.start.push(b.start);
      out.end.push(b.end);
      out.hz.push(b.hz);
    }
    return out;
  }
  let k: number | null = null;
  let n = 0;
  let sum = 0;
  const flush = () => {
    if (k === null || !n) return;
    out.start.push(k * step);
    out.end.push((k + 1) * step);
    out.hz.push(sum / n);
  };
  for (const b of breaths) {
    const kk = Math.floor((b.start + b.end) / 2 / step);
    if (kk !== k) {
      flush();
      k = kk;
      n = 0;
      sum = 0;
    }
    sum += b.hz;
    n++;
  }
  flush();
  return out;
}

/** The signal at `t` (seconds from origin), for the mock's crop images. */
export function signalAt(stem: string, t: number): number {
  const rec = recording(stem);
  const i = Math.min(rec.y.length - 1, Math.max(0, Math.round(t * FS)));
  return rec.y[i]!;
}

const MEASURES = [
  { name: "peak_confidence", label: "Peak confidence", better: "higher", good: [0.72, 0.97], poor: [0.3, 0.75] },
  { name: "inhale_spread", label: "Inhale timing spread", better: "lower", good: [0.05, 0.3], poor: [0.25, 0.9] },
  { name: "flat_breaths", label: "Flat breaths", better: "lower", good: [0.0, 0.12], poor: [0.08, 0.6] },
  { name: "rate_jumps", label: "Rate jumps", better: "lower", good: [0.0, 0.2], poor: [0.15, 0.7] },
  { name: "missed_onsets", label: "Missed onsets", better: "lower", good: [0.0, 0.08], poor: [0.05, 0.45] },
  { name: "onset_sharpness", label: "Onset sharpness", better: "higher", good: [0.6, 0.95], poor: [0.2, 0.7] },
  { name: "signal_noise", label: "Signal noise", better: "lower", good: [0.02, 0.15], poor: [0.12, 0.5] },
  { name: "rate_variability", label: "Rate variability", better: null, good: [0.1, 0.35], poor: [0.3, 0.85] },
  { name: "amplitude_drift", label: "Amplitude drift", better: "lower", good: [0.0, 0.25], poor: [0.2, 0.75] },
] as const;

function spread(lo: number, hi: number, shift = 0): [number, number, number, number, number] {
  const w = hi - lo;
  const s = (x: number) => +(lo + shift * w + x * w).toFixed(3);
  return [s(0), s(0.25), s(0.5), s(0.72), s(1)];
}

/** `/quality`: 9 measures, good and poor rows from the reference, one row per video. */
export function qualityOf(stems: string[], goodF1: number, reference: boolean): Quality {
  const rows: Record<string, QRow[]> = {};
  for (const m of MEASURES) {
    const list: QRow[] = [];
    if (reference) {
      // A higher split moves windows from "good" to "poor": the good spread tightens.
      const tighten = (goodF1 - 0.8) * 0.5;
      // Labelled as the server labels them (gui.quality.QualityState.rows).
      const nGood = Math.round(900 - goodF1 * 200);
      const nPoor = Math.round(40 + goodF1 * 120);
      list.push({ label: `Validation, F1 ≥ ${goodF1} (n=${nGood})`, kind: "good", stem: null, spread: spread(m.good[0], m.good[1], tighten), n: nGood });
      list.push({ label: `Validation, F1 < ${goodF1} (n=${nPoor})`, kind: "poor", stem: null, spread: spread(m.poor[0], m.poor[1]), n: nPoor });
    }
    for (const stem of stems) {
      const r = rng(seedOf(stem + m.name));
      const lo = m.good[0] + (m.good[1] - m.good[0]) * (r() * 0.3);
      const hi = m.good[1] + (m.poor[1] - m.good[1]) * (r() * 0.3);
      list.push({ label: stem, kind: "video", stem, spread: spread(lo, hi), n: Math.ceil(recording(stem).duration / WINDOW) });
    }
    rows[m.name] = list;
  }
  return {
    has_reference: reference,
    split: reference,
    good_f1: goodF1,
    measures: MEASURES.map(({ name, label, better }) => ({ name, label, better })),
    rows,
    calibration: reference
      ? {
          precision: 0.88,
          ece_raw: 0.071,
          ece: 0.028,
          events: 5210,
          reliability: [
            { predicted: 0.15, observed: 0.11, n: 210 },
            { predicted: 0.3, observed: 0.27, n: 340 },
            { predicted: 0.45, observed: 0.44, n: 420 },
            { predicted: 0.6, observed: 0.57, n: 610 },
            { predicted: 0.75, observed: 0.74, n: 980 },
            { predicted: 0.9, observed: 0.88, n: 2650 },
          ],
        }
      : null,
  };
}

/** `/windows`: one 10 s window after another, the noisy ones beyond the good range on the measure's worse side. */
export function windowsOf(stem: string, measure: string, reference: boolean): Windows {
  const rec = recording(stem);
  const m = MEASURES.find((x) => x.name === measure) ?? MEASURES[0];
  const r = rng(seedOf(stem + measure + "w"));
  const range: [number, number] = [m.good[0], m.good[1]];
  const count = Math.ceil(rec.duration / WINDOW);
  const windows: Windows["windows"] = Array.from({ length: count }, (_, i) => {
    const bad = rec.noisy.has(i);
    const w = range[1] - range[0];
    const worse = m.better === "higher" ? -1 : 1;
    const value = bad
      ? worse < 0
        ? range[0] - w * (0.2 + r() * 0.5)
        : range[1] + w * (0.2 + r() * 0.8)
      : range[0] + w * (0.1 + r() * 0.8);
    return {
      start: i * WINDOW,
      end: Math.min(rec.duration, (i + 1) * WINDOW),
      value: +value.toFixed(3),
      percentile: bad ? Math.round(r() * 4) : Math.round(10 + r() * 80),
      outside: reference && bad && m.better !== null,
    };
  });
  return { good_range: reference ? range : null, windows };
}

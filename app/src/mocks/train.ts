// Mock routes of the Train path (PLAN.md, "The Train path"): clip lists made without a
// network and their free crops, the label editor on a breathing-like sensor trace, the
// split (experiments as a form and as text), runs (one finished with curves and scores,
// one training now) and their results, with every ask-first 409. Spread into
// `createHandlers`; nothing here reaches the real app.
import { http, HttpResponse, type JsonBodyType, sse } from "msw";
import type {
  BoxSet,
  Detector,
  DetectorSchema,
  Envelope,
  ExperimentSummary,
  FrameChoice,
  HistoryRow,
  LabelAnalysis,
  LabelTrace,
  LabelVideo,
  Labels,
  ListSummary,
  RunScores,
  RunSummary,
  ScoredTrace,
  Selection,
  Snippet,
  Spans,
  Suggestions,
  ThresholdSchema,
  TrainVideoRow,
} from "@/lib/types";
import { changedText } from "../components/labels/logic";
import { type MockState, png, recordingFiles } from "./handlers";
import { keyOf, versionOf } from "./measure";
import { FS, ORIGIN, recording, seedOf } from "./signal";

const API = "*/api";

/** A file-name glob (`*`, `?`) as a test, `*.mp4` when none is given. */
function globTest(glob = "*.mp4"): (name: string) => boolean {
  const re = new RegExp(`^${glob.replace(/[.+^${}()|[\]\\]/g, "\\$&").replace(/\*/g, ".*").replace(/\?/g, ".")}$`);
  return (name) => re.test(name);
}

// ---- the made-up project --------------------------------------------------------------

/** The labelled list's sessions: four with a sensor, one without (it is not labelled). */
export const TRAIN_STEMS = ["806527_2024-05-14", "806527_2024-05-15", "808728_2024-05-14", "808728_2024-05-16", "811302_2024-05-15"];
const NO_SENSOR = "811302_2024-05-15";
const TRAIN_FOLDER = "/home/ana/videos/2024-05-sessions";
export const TRAIN_LIST = "sessions-2024-05";
export const TRAIN_EXPERIMENT = "held-out-808728";
const NATIVE: [number, number] = [640, 480];
const DIVISORS: [string, number][] = [["native", 1], ["1/2", 2], ["1/3", 3], ["1/4", 4]];
const STEP = 8;
const MIN_BOX = 16;
const BAND: [number, number] = [2, 15];
const MARKER_MAX_WINDOW_S = 60;

const DETECTORS: DetectorSchema[] = [
  {
    name: "adaptive_prominence",
    doc: "Peaks of the high-passed trace whose prominence is a fraction of the local range, in a sliding window.",
    params: [
      { name: "highpass_hz", default: 1, gt: 0, ge: null, lt: null, le: null },
      { name: "distance_s", default: 0.05, gt: 0, ge: null, lt: null, le: null },
      { name: "prominence_frac", default: 0.2, gt: 0, ge: null, lt: 1, le: null },
      { name: "window_s", default: 1.5, gt: 0, ge: null, lt: null, le: null },
    ],
  },
  {
    name: "hysteresis_cycles",
    doc: "One inhale and one exhale per cycle of the trace through two thresholds.",
    params: [
      { name: "highpass_hz", default: 1, gt: 0, ge: null, lt: null, le: null },
      { name: "hysteresis_frac", default: 0.25, gt: 0, ge: null, lt: 1, le: null },
      { name: "window_s", default: 1.5, gt: 0, ge: null, lt: null, le: null },
    ],
  },
  {
    name: "peak_detection",
    doc: "Peaks and troughs of the band-passed trace above a fixed prominence.",
    params: [
      { name: "lowpass_hz", default: 15, gt: 0, ge: null, lt: null, le: null },
      { name: "highpass_hz", default: 1, gt: 0, ge: null, lt: null, le: null },
      { name: "distance_s", default: 0.05, gt: 0, ge: null, lt: null, le: null },
      { name: "prominence", default: 0.1, gt: 0, ge: null, lt: null, le: null },
    ],
  },
];
const DEFAULT_DETECTOR: Detector = {
  method: "adaptive_prominence",
  params: { highpass_hz: 1, distance_s: 0.05, prominence_frac: 0.2, window_s: 1.5 },
};
const THRESHOLDS: ThresholdSchema[] = [
  { name: "window_s", label: "window (s)", default: 10 },
  { name: "min_span_s", label: "min include span (s)", default: 30 },
  { name: "max_outside", label: "max out-of-band frac", default: 0.2 },
  { name: "max_breaks", label: "max break frac", default: 0.1 },
  { name: "outlier_z", label: "outlier z", default: 3 },
  { name: "min_snr_gap_db", label: "min SNR gap (dB)", default: 3 },
  { name: "min_amplitude", label: "min amplitude", default: 0.05 },
  { name: "artifact_z", label: "artifact z", default: 6 },
  { name: "artifact_pad_s", label: "artifact pad (s)", default: 0.5 },
];
const METRICS = ["inhales", "exhales", "mean_rate", "outside", "ie_median", "ei_median", "ii_breaks", "ee_breaks", "amplitude", "snr_db", "spans"];
const MEASURES = [
  { name: "correlation", label: "correlation" },
  { name: "inhale_f1", label: "inhale F1" },
  { name: "exhale_f1", label: "exhale F1" },
  { name: "kl_ibi", label: "KL-IBI" },
  { name: "head_inhale_f1", label: "head inhale F1" },
];

/** The labelled list's summary, as `ProjectInfo.lists` first shows it. */
export function trainListSummary(root: string): ListSummary {
  return {
    name: TRAIN_LIST,
    path: `${root}/${TRAIN_LIST}.toml`,
    clips: TRAIN_STEMS.length,
    sensed: TRAIN_STEMS.length - 1,
    boxed: TRAIN_STEMS.length,
    groups: TRAIN_STEMS.length,
    error: null,
    steps: {
      clips: { state: "done", detail: `${TRAIN_STEMS.length} clips in ${TRAIN_STEMS.length} sessions` },
      boxes: { state: "done", detail: `${TRAIN_STEMS.length} of ${TRAIN_STEMS.length} boxed` },
      labels: { state: "partly", detail: "2 of 4 reviewed" },
    },
  };
}

/** Switches for screenshots and tests. */
export const trainMock = {
  /** Change a list "on disk" (Labels' Save and the list editor then answer `409 list_changed`). */
  touchList: (_name: string) => undefined as void,
  /** Stop a seed's run "on the server" (its next summary says stopped, so Resume shows). */
  stopRun: (_seed: number) => undefined as void,
  /** Seconds between epochs of a run training in the mock. */
  epochSeconds: 2,
};

declare global {
  interface Window {
    zephyrTrain?: typeof trainMock;
  }
}
if (typeof window !== "undefined") window.zephyrTrain = trainMock;

// ---- small numeric helpers ---------------------------------------------------------------

const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x));
const median = (xs: number[]) => {
  if (!xs.length) return null;
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m]! : (s[m - 1]! + s[m]!) / 2;
};
const mean = (xs: number[]) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null);
const hash = (s: string, k: number) => ((seedOf(s) ^ Math.imul(k + 1, 2654435761)) >>> 0) / 4294967296;
const round = (x: number, d = 4) => Math.round(x * 10 ** d) / 10 ** d;

function frameChoices(native: [number, number] | null): FrameChoice[] {
  return DIVISORS.map(([label, divisor]) => ({
    label,
    divisor,
    size: native ? [Math.floor(native[0] / divisor), Math.floor(native[1] / divisor)] : null,
  }));
}

/** The raw thermistor of a stem (counts, with a slow drift) and its processed trace. */
const rawCache = new Map<string, Float32Array>();
function rawOf(stem: string): Float32Array {
  const hit = rawCache.get(stem);
  if (hit) return hit;
  const { y } = recording(stem);
  const raw = new Float32Array(y.length);
  for (let i = 0; i < y.length; i++) raw[i] = 512 + 38 * y[i]! + 14 * Math.sin((2 * Math.PI * i) / FS / 73);
  rawCache.set(stem, raw);
  return raw;
}

/** Min/max per bucket over `[t0, t1]` (the server's `decimate.envelope`): the samples themselves when they fit. */
function envelopeOf(y: Float32Array, t0: number, t1: number, px: number): Envelope {
  const a = Math.max(0, Math.ceil(t0 * FS - 1e-9));
  const b = Math.min(y.length - 1, Math.floor(t1 * FS + 1e-9));
  const t: number[] = [];
  const lo: number[] = [];
  const hi: number[] = [];
  if (b < a) return { t, lo, hi };
  if (b - a + 1 <= px) {
    for (let i = a; i <= b; i++) {
      t.push(i / FS);
      lo.push(y[i]!);
      hi.push(y[i]!);
    }
    return { t, lo, hi };
  }
  const w = (t1 - t0) / px;
  let k = -1;
  for (let i = a; i <= b; i++) {
    const kk = Math.min(px - 1, Math.floor((i / FS - t0) / w));
    const v = y[i]!;
    if (kk !== k) {
      k = kk;
      t.push(t0 + (k + 0.5) * w);
      lo.push(v);
      hi.push(v);
    } else {
      const j = t.length - 1;
      if (v < lo[j]!) lo[j] = v;
      if (v > hi[j]!) hi[j] = v;
    }
  }
  return { t, lo, hi };
}

const at = (y: Float32Array, t: number) => y[clamp(Math.round(t * FS), 0, y.length - 1)]!;
const inSpans = (t: number, spans: [number, number][]) => spans.some(([a, b]) => t >= a && t <= b);

// ---- the label editor's draft ----------------------------------------------------------

type VideoState = { method: string; params: Record<string, number>; custom: boolean; selection: Selection; reviewed: boolean; dirty: boolean; spans: Spans; undo: Spans[] };
type Draft = { videos: Map<string, VideoState>; listEvents: Detector; pending: boolean; removed: Set<string>; added: number; suggestions: Suggestions | null };

const copySpans = (s: Spans): Spans => ({ exclude: s.exclude.map(([a, b]) => [a, b]), include: s.include.map(([a, b]) => [a, b]) });
const copyVideo = (v: VideoState): VideoState => ({ ...v, params: { ...v.params }, spans: copySpans(v.spans), undo: [] });

function freshDraft(): Draft {
  const videos = new Map<string, VideoState>();
  TRAIN_STEMS.filter((s) => s !== NO_SENSOR).forEach((stem, i) => {
    videos.set(stem, {
      ...DEFAULT_DETECTOR,
      params: { ...DEFAULT_DETECTOR.params },
      custom: i === 2,
      selection: i === 3 ? "exclude" : null,
      reviewed: i < 2,
      dirty: false,
      spans: i === 0 ? { exclude: [[95, 99.5]], include: [] } : { exclude: [], include: [] },
      undo: [],
    });
  });
  const third = videos.get(TRAIN_STEMS[2]!)!;
  third.params = { ...third.params, prominence_frac: 0.3 };
  return { videos, listEvents: { ...DEFAULT_DETECTOR, params: { ...DEFAULT_DETECTOR.params } }, pending: false, removed: new Set(), added: 0, suggestions: null };
}

/** The events a detector finds in a stem: the signal's own inhales, thinned as the parameters ask and the noisy stretches lose some. */
function eventsOf(stem: string, v: VideoState): { inhale: number[]; exhale: number[] } {
  const rec = recording(stem);
  const p = v.params;
  const strict =
    v.method === "peak_detection" ? (p.prominence ?? 0.1) * 2 : v.method === "hysteresis_cycles" ? (p.hysteresis_frac ?? 0.25) * 0.8 : (p.prominence_frac ?? 0.2);
  const spacing = p.distance_s ?? 0.05;
  const inhale: number[] = [];
  const exhale: number[] = [];
  rec.inhales.forEach((t, k) => {
    const noisy = rec.noisy.has(Math.floor(t / 10));
    const drop = clamp((strict - 0.2) * 1.4 + (noisy ? 0.3 : 0), 0, 0.92);
    if (hash(stem, k) < drop) return;
    if (inhale.length && t - inhale[inhale.length - 1]! < spacing) return;
    if (inSpans(t, v.spans.exclude) || (v.spans.include.length && !inSpans(t, v.spans.include))) return;
    inhale.push(t);
    const peak = rec.peaks[k];
    if (peak !== undefined && !(noisy && hash(stem, k + 7919) < 0.15)) exhale.push(peak);
  });
  return { inhale, exhale };
}

/** Breath statistics as `TuneState.breath_stats` gives them, for *band*. */
function statsOf(ev: { inhale: number[]; exhale: number[] }, band: [number, number]) {
  const rates: number[] = [];
  const flagged: number[] = [];
  let ii = 0;
  let ee = 0;
  const ie: number[] = [];
  const ei: number[] = [];
  let j = 0;
  for (let k = 0; k + 1 < ev.inhale.length; k++) {
    const a = ev.inhale[k]!;
    const b = ev.inhale[k + 1]!;
    const hz = Math.min(20, 1 / (b - a));
    rates.push(hz);
    if (hz < band[0] || hz > band[1]) flagged.push(a);
    while (j < ev.exhale.length && ev.exhale[j]! < a) j++;
    if (j < ev.exhale.length && ev.exhale[j]! < b) {
      ie.push(ev.exhale[j]! - a);
      ei.push(b - ev.exhale[j]!);
      if (j + 1 < ev.exhale.length && ev.exhale[j + 1]! < b) ee++;
    } else ii++;
  }
  return { rates, flagged, ii, ee, ie, ei, outside: flagged.length };
}

function histograms(stats: ReturnType<typeof statsOf>, band: [number, number]) {
  const edges = Array.from({ length: 41 }, (_, i) => i * 0.5);
  const counts = new Array<number>(40).fill(0);
  for (const r of stats.rates) counts[Math.min(39, Math.floor(r / 0.5))]! += 1;
  const inside = counts.map((c, i) => (edges[i]! + 0.25 >= band[0] && edges[i]! + 0.25 <= band[1] ? c : 0));
  const outside = counts.map((c, i) => c - inside[i]!);
  const interval = (data: number[]) => {
    if (!data.length) return { edges: [0, 1], counts: [0], median: null };
    const sorted = [...data].sort((a, b) => a - b);
    const top = Math.max(0.2, sorted[Math.floor(0.99 * (sorted.length - 1))]! * 1.1);
    const e = Array.from({ length: 41 }, (_, i) => round((top * i) / 40, 5));
    const c = new Array<number>(40).fill(0);
    for (const x of data) c[Math.min(39, Math.floor((clamp(x, 0, top) / top) * 40))]! += 1;
    return { edges: e, counts: c, median: median(data) };
  };
  return { rate: { edges, inside, outside, mean: mean(stats.rates) }, ie: interval(stats.ie), ei: interval(stats.ei) };
}

// ---- experiments and runs ---------------------------------------------------------------

type Experiment = { name: string; text: string; train: string[]; val: string[]; test: string[]; seeds: number[]; epochs: number; steps: number; device: string | null; amp: string | null; workers: number | null };
type Run = {
  id: string;
  experiment: string;
  seed: number;
  smoke: boolean;
  planned: number;
  rows: HistoryRow[];
  /** While training: when it started (epochs come every `trainMock.epochSeconds`). */
  startedAt: number | null;
  stoppedAt: number | null;
  scored: boolean;
  extra: string[];
  job: string | null;
};

function experimentText(e: Experiment): string {
  const quoted = (xs: string[]) => `[${xs.map((x) => `"${x}"`).join(", ")}]`;
  const lines = [
    `# Experiment ${e.name}, written by the zephyr app.`,
    `seeds = [${e.seeds.join(", ")}]`,
    `output_dir = "../runs/${e.name}"`,
    'features_dir = "../cache"',
  ];
  if (e.device) lines.push(`device = "${e.device}"`);
  if (e.amp) lines.push(`amp = "${e.amp}"`);
  if (e.workers !== null) lines.push(`num_workers = ${e.workers}`);
  lines.push("", "[[fold]]", `name = "${e.name}"`, "", "[[fold.train]]", `clips = "../${TRAIN_LIST}.toml"`, `groups = ${quoted(e.train)}`);
  if (e.val.length) lines.push("", "[fold.val]", `clips = "../${TRAIN_LIST}.toml"`, `groups = ${quoted(e.val)}`);
  lines.push("", "[fold.test]", `test = { clips = "../${TRAIN_LIST}.toml", groups = ${quoted(e.test)} }`);
  if (e.epochs !== 40 || e.steps !== 500 || e.val.length) {
    lines.push("", "[fold.train_params]");
    if (e.epochs !== 40) lines.push(`epochs = ${e.epochs}`);
    if (e.steps !== 500) lines.push(`steps_per_epoch = ${e.steps}`);
    // the server's grid, swept on the validation sessions (calibration)
    if (e.val.length) lines.push(`head_thresholds = [${Array.from({ length: 14 }, (_, k) => (20 + 5 * k) / 100).join(", ")}]`);
  }
  return lines.join("\n") + "\n";
}

/** Enough of the experiment's checks to word an editor error as the server would; null when it loads. */
function experimentError(text: string): string | null {
  const lines = text.split("\n");
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]!.trim();
    if (!line || line.startsWith("#") || /^\[\[?[A-Za-z_.]+\]\]?$/.test(line)) continue;
    if (!/^[A-Za-z_]+\s*=\s*.+$/.test(line))
      return `Expected '=' after a key in a key/value pair (at line ${i + 1}, column ${Math.max(1, line.search(/\s|$/) + 1)})`;
  }
  if (!/^\[\[fold\]\]/m.test(text)) return "1 validation error for Experiment\nfold\n  Field required [type=missing]";
  if (!/^seeds\s*=/m.test(text)) return "1 validation error for Experiment\nseeds\n  Field required [type=missing]";
  return null;
}

/** A finished history: losses falling, scores rising, the best epoch kept. */
function historyRows(n: number, seed: number, from = 0): HistoryRow[] {
  const rows: HistoryRow[] = [];
  let best = Infinity;
  let since = 0;
  for (let e = from; e < from + n; e++) {
    const wobble = (hash(`h${seed}`, e) - 0.5) * 0.03;
    const val = 0.62 * Math.exp(-e / 9) + 0.21 + wobble + (e > 30 ? (e - 30) * 0.002 : 0);
    if (val < best) {
      best = val;
      since = 0;
    } else since += 1;
    const xcorr = clamp(0.93 - 0.55 * Math.exp(-e / 7) + wobble, 0, 1);
    rows.push({
      epoch: e,
      train_loss: round(0.7 * Math.exp(-e / 8) + 0.16 + wobble / 2),
      val_loss: round(val),
      xcorr: round(xcorr),
      inhale_f1: round(clamp(0.9 - 0.6 * Math.exp(-e / 6) + wobble, 0, 1)),
      exhale_f1: round(clamp(0.86 - 0.6 * Math.exp(-e / 6) + wobble, 0, 1)),
      ema_xcorr: round(clamp(0.92 - 0.6 * Math.exp(-e / 8), 0, 1)),
      since_best: since,
      seconds: round(41 + 6 * hash(`s${seed}`, e), 1),
    });
  }
  return rows;
}

function scoresOf(run: Run, source: string, root: string): RunScores {
  const groups = source === "test" ? ["808728_2024-05-16"] : ["806527_2024-05-14", "806527_2024-05-15", "808728_2024-05-14"];
  const value = (name: string, k: number) => {
    const h = hash(`${run.id}${source}${name}`, k);
    return name === "kl_ibi" ? round(0.04 + 0.1 * h) : round(clamp(0.78 + 0.18 * h - (run.smoke ? 0.4 : 0), 0, 1));
  };
  const clips = groups.flatMap((g, gi) =>
    [1, 2].map((part, k) => ({
      group: g,
      clip_id: `${g}_part_${part}`,
      values: Object.fromEntries(MEASURES.map((m) => [m.name, value(m.name, gi * 2 + k)])),
    })),
  );
  const avg = (name: string, rows: typeof clips) => round(mean(rows.map((c) => c.values[name]!)) ?? 0);
  return {
    source,
    file: `${root}/runs/${run.experiment}/${run.smoke ? "smoke/" : ""}${run.experiment}/seed-${run.seed}/${source === "test" ? "evaluation.json" : `scores/${source}.json`}`,
    head_threshold: 0.5,
    measures: MEASURES,
    groups: groups.map((g) => {
      const rows = clips.filter((c) => c.group === g);
      return { name: g, recordings: 1, summary: Object.fromEntries(MEASURES.map((m) => [m.name, avg(m.name, rows)])) };
    }),
    clips,
    summary: Object.fromEntries(MEASURES.map((m) => [m.name, avg(m.name, clips)])),
  };
}

function snippetOf(epoch: number): Snippet {
  return {
    epoch,
    clips: ["808728_2024-05-14", "806527_2024-05-15"].map((stem) => {
      const rec = recording(stem);
      const t0 = 30;
      const time: number[] = [];
      const truth: number[] = [];
      const signal: number[] = [];
      const onset: number[] = [];
      for (let i = Math.round(t0 * FS); i < Math.round((t0 + 20) * FS); i += 2) {
        const t = i / FS;
        time.push(round(t, 3));
        truth.push(round(rec.y[i]!));
        signal.push(round(rec.y[i]! * (0.6 + 0.4 * Math.min(1, epoch / 10)) + (hash(stem, i) - 0.5) * 0.3 * Math.exp(-epoch / 8)));
        onset.push(round(rec.onset[i]! * Math.min(1, 0.3 + epoch / 12)));
      }
      const inside = rec.inhales.filter((t) => t >= t0 && t <= t0 + 20);
      return {
        clip_id: `${stem}_part_1`,
        time,
        truth,
        signal,
        onset,
        truth_inhale: inside,
        inhale: inside.filter((_, k) => hash(stem, k + epoch) > Math.exp(-epoch / 5) * 0.5),
        scores: { correlation: round(clamp(0.95 - 0.6 * Math.exp(-epoch / 6), 0, 1)), inhale_f1: round(clamp(0.9 - 0.7 * Math.exp(-epoch / 6), 0, 1)) },
      };
    }),
  };
}

// ---- the handlers -----------------------------------------------------------------------

type TrainList = { name: string; boxes: BoxSet; text: string; summary: ListSummary; draft: Draft; saved: Draft;
  /** Changed on disk since the label editor read it (Save then answers `409 list_changed`). */
  touched: boolean };

export function trainHandlers(state: MockState) {
  const lists = new Map<string, TrainList>();
  const experiments = new Map<string, Experiment>();
  const runs: Run[] = [];
  const snippetsByJob = new Map<string, Snippet[]>();
  let seededFor: string | null = null;
  trainMock.touchList = (name) => {
    seed();
    const l = lists.get(name);
    if (l) {
      l.text += "# edited elsewhere\n";
      l.touched = true;
    }
  };
  trainMock.stopRun = (seedN) => {
    seed();
    for (const r of runs) if (r.seed === seedN && !r.smoke && r.stoppedAt === null) r.stoppedAt = Date.now();
  };

  const authed = (request: Request) =>
    request.headers.get("authorization") === `Bearer ${state.token}` || new URL(request.url).searchParams.get("token") === state.token;
  const err = (status: number, detail: string, extra: Record<string, unknown> = {}) => HttpResponse.json({ detail, ...extra }, { status });
  const ok = (body: JsonBodyType) => HttpResponse.json(body);
  const root = () => state.project?.root ?? "";

  const rowOf = (stem: string, i: number, frame: [number, number], box: number): TrainVideoRow => {
    const video = `${TRAIN_FOLDER}/${stem}_FaceCamera.mp4`;
    const placed = true;
    const cx = Math.round(frame[0] * (0.55 + 0.04 * (i % 3)));
    const cy = Math.round(frame[1] * 0.6);
    const b: [number, number, number, number] = [cx - box / 2, cy - box / 2, box, box];
    return {
      key: keyOf(video),
      stem: `${stem}_FaceCamera`,
      label: stem,
      group: stem,
      video,
      sensor: stem !== NO_SENSOR,
      placed,
      by: i === 0 ? "user" : "auto",
      score: i === 0 ? null : round(0.82 + 0.03 * (i % 4), 2),
      box: b,
      excluded: false,
      timestamps: true,
      frame_rate: null,
      duration: recording(stem).duration,
      frame: null,
      input_scale: 1,
      parts: [{ stem: `${stem}_FaceCamera`, video, own: false, box: b, frame }],
    };
  };

  const boxSetOf = (name: string, stems: string[], frame: [number, number], box: number, placed: boolean): BoxSet => {
    const videos = stems.map((s, i) => {
      const row = rowOf(s, i, frame, box);
      return placed ? row : { ...row, placed: false, by: null, score: null, box: null, parts: row.parts.map((p) => ({ ...p, box: null })) };
    });
    return { name, frame, native: NATIVE, box_size: box, step: STEP, min_box: MIN_BOX, divisors: frameChoices(NATIVE), placed: placed ? stems.length : 0, total: stems.length, missing: [], videos };
  };

  const listText = (l: TrainList) => {
    const out = [
      "# Clip list written by `zephyr clips scan`.",
      "# Only the videos are listed; timestamps, thermistor and group are derived from each file name (see [derive] in zephyr.config).",
      "[preprocess]",
      `target_size = [${l.boxes.frame[0]}, ${l.boxes.frame[1]}]`,
      "",
      "[derive]",
      'pattern = "(?P<group>.+)_FaceCamera"',
      'timestamps = "{stem}_timestamps.csv"',
      'thermistor = "{group}_thermistor.parquet"',
      "",
      "[events]",
      `method = "${l.saved.listEvents.method}"`,
      `params = { ${Object.entries(l.saved.listEvents.params).map(([k, v]) => `${k} = ${v}`).join(", ")} }`,
    ];
    for (const v of l.boxes.videos) {
      out.push("", "[[clip]]", `video = "${v.video.replace(`${TRAIN_FOLDER}/`, "../../videos/2024-05-sessions/")}"`);
      if (v.box) out.push(`box = [${v.box.join(", ")}]`);
      if (v.excluded) out.push('selection = "exclude"');
      const s = l.saved.videos.get(v.label);
      if (s) {
        if (s.custom) out.push(`events = { method = "${s.method}", params = { ${Object.entries(s.params).map(([k, x]) => `${k} = ${x}`).join(", ")} } }`);
        if (s.selection && !v.excluded) out.push(`selection = "${s.selection}"`);
        if (s.reviewed) out.push("reviewed = true");
        if (s.spans.exclude.length) out.push(`excluded = [${s.spans.exclude.map(([a, b]) => `[${round(a + ORIGIN, 3)}, ${round(b + ORIGIN, 3)}]`).join(", ")}]`);
        if (s.spans.include.length) out.push(`included = [${s.spans.include.map(([a, b]) => `[${round(a + ORIGIN, 3)}, ${round(b + ORIGIN, 3)}]`).join(", ")}]`);
      }
    }
    return out.join("\n") + "\n";
  };

  const summarise = (l: TrainList) => {
    const videos = l.boxes.videos.filter((v) => !v.excluded);
    const reviewed = [...l.saved.videos.values()].filter((v) => v.reviewed).length;
    l.summary = {
      name: l.name,
      path: `${root()}/${l.name}.toml`,
      clips: videos.length,
      sensed: videos.filter((v) => v.sensor).length,
      boxed: videos.filter((v) => v.placed).length,
      groups: new Set(videos.map((v) => v.group)).size,
      error: null,
      steps: {
        clips: { state: "done", detail: `${videos.length} clips in ${new Set(videos.map((v) => v.group)).size} sessions` },
        boxes: { state: l.boxes.placed === l.boxes.total ? "done" : l.boxes.placed ? "partly" : "todo", detail: `${l.boxes.placed} of ${l.boxes.total} boxed` },
        labels: { state: reviewed === l.saved.videos.size ? "done" : reviewed ? "partly" : "todo", detail: `${reviewed} of ${l.saved.videos.size} reviewed` },
      },
    };
    if (state.project) {
      state.project = {
        ...state.project,
        lists: [...lists.values()].map((x) => x.summary),
        experiments: [...experiments.keys()],
      };
      state.projects.set(state.project.root, state.project);
    }
  };

  /** The open project's Train data, made the first time it is asked for. */
  const seed = () => {
    const project = state.project;
    if (!project || seededFor === project.root) return;
    seededFor = project.root;
    lists.clear();
    experiments.clear();
    runs.length = 0;
    if (!project.lists?.some((l) => l.name === TRAIN_LIST)) return;
    const draft = freshDraft();
    const l: TrainList = {
      name: TRAIN_LIST,
      boxes: boxSetOf(TRAIN_LIST, TRAIN_STEMS, [320, 240], 96, true),
      text: "",
      summary: trainListSummary(project.root),
      draft,
      saved: cloneDraft(draft),
      touched: false,
    };
    l.text = listText(l);
    lists.set(l.name, l);
    const e: Experiment = {
      name: TRAIN_EXPERIMENT,
      text: "",
      train: ["806527_2024-05-14", "806527_2024-05-15", "808728_2024-05-14"],
      val: ["811302_2024-05-15"],
      test: ["808728_2024-05-16"],
      seeds: [1, 2],
      epochs: 40,
      steps: 500,
      device: "cuda",
      amp: "bf16",
      workers: 4,
    };
    e.text = experimentText(e);
    experiments.set(e.name, e);
    const id = (s: number, smoke = false) => keyOf(`${project.root}/runs/${e.name}/${smoke ? "smoke/" : ""}${e.name}/seed-${s}`);
    runs.push({ id: id(1), experiment: e.name, seed: 1, smoke: false, planned: 40, rows: historyRows(40, 1), startedAt: null, stoppedAt: null, scored: true, extra: [TRAIN_LIST], job: null });
    runs.push({ id: id(2), experiment: e.name, seed: 2, smoke: false, planned: 40, rows: [], startedAt: Date.now() - 23 * trainMock.epochSeconds * 1000, stoppedAt: null, scored: false, extra: [], job: null });
    runs.push({ id: id(1, true), experiment: e.name, seed: 1, smoke: true, planned: 2, rows: historyRows(2, 9), startedAt: null, stoppedAt: null, scored: true, extra: [], job: null });
  };

  function cloneDraft(d: Draft): Draft {
    return {
      videos: new Map([...d.videos].map(([k, v]) => [k, copyVideo(v)])),
      listEvents: { method: d.listEvents.method, params: { ...d.listEvents.params } },
      pending: d.pending,
      removed: new Set(d.removed),
      added: d.added,
      suggestions: null,
    };
  }

  /** A training run's rows so far (epochs arrive with time) and whether it ended. */
  const advance = (run: Run) => {
    if (run.startedAt === null) return;
    const until = run.stoppedAt ?? Date.now();
    const due = Math.min(run.planned, Math.floor((until - run.startedAt) / (trainMock.epochSeconds * 1000)));
    if (due > run.rows.length) run.rows.push(...historyRows(due - run.rows.length, run.seed, run.rows.length));
    if (run.rows.length >= run.planned && run.stoppedAt === null) {
      run.startedAt = null;
      run.scored = true;
    }
  };

  const summaryOf = (run: Run): RunSummary => {
    advance(run);
    const best = run.rows.filter((r) => r.since_best === 0).map((r) => r.epoch + 1);
    const secs = run.rows.map((r) => r.seconds).filter((x): x is number => typeof x === "number");
    const running = run.startedAt !== null && run.stoppedAt === null;
    const trained = run.rows.length > 0;
    const status = trained ? `${run.rows.length} of ${run.planned} epochs${best.length ? `, best.pt from epoch ${best.at(-1)}` : ""}, ${run.scored ? "scored" : "not scored"}` : "";
    const path = `${root()}/runs/${run.experiment}/${run.smoke ? "smoke/" : ""}${run.experiment}/seed-${run.seed}`;
    return {
      id: run.id,
      label: `${run.experiment} · seed ${run.seed}${run.smoke ? " · smoke" : ""}`,
      path,
      experiment: run.experiment,
      fold: run.experiment,
      seed: run.seed,
      smoke: run.smoke,
      inside: true,
      status,
      epochs: run.rows.length,
      planned: run.planned,
      best_epoch: best.at(-1) ?? null,
      seconds_per_epoch: secs.length ? round(mean(secs)!, 1) : null,
      trained,
      finished: run.scored,
      stopped: !running && !run.scored && trained,
      queued: false,
      running,
      checkpoint: trained ? `${path}/best.pt` : null,
      scores: run.scored ? ["test", ...run.extra] : [...run.extra],
      modified: new Date().toISOString(),
    };
  };

  const experimentSummary = (e: Experiment): ExperimentSummary => {
    const mine = runs.filter((r) => r.experiment === e.name);
    mine.forEach(advance);
    const real = mine.filter((r) => !r.smoke && (r.rows.length || r.startedAt !== null));
    const error = experimentError(e.text);
    return {
      name: e.name,
      path: `${root()}/experiments/${e.name}.toml`,
      error,
      folds: error ? [] : [{ name: e.name, train: e.train, val: e.val.length ? e.val : null, val_fraction: e.val.length ? null : 0.1, test: { test: e.test }, epochs: e.epochs, steps_per_epoch: e.steps }],
      seeds: e.seeds,
      lists: [`${root()}/${TRAIN_LIST}.toml`],
      output_dir: `${root()}/runs/${e.name}`,
      inside: true,
      runs: { real: real.length, smoke: mine.filter((r) => r.smoke).length, trained: real.filter((r) => r.rows.length).length, scored: real.filter((r) => r.scored).length },
      machine: error ? null : { device: e.device, amp: e.amp, num_workers: e.workers },
    };
  };

  const needProject = () => (state.project ? null : err(400, "open a project first", { reason: "no_project" }));
  const needList = (name: string) => {
    seed();
    return lists.get(name) ?? null;
  };
  const guarded =
    <T extends Record<string, string>>(fn: (args: { request: Request; params: T }) => Response | Promise<Response>) =>
    (args: { request: Request; params: Record<string, string | readonly string[] | undefined> }) => {
      if (!authed(args.request)) return err(401, "Open the link zephyr app printed");
      const missing = needProject();
      if (missing) return missing;
      seed();
      return fn(args as unknown as { request: Request; params: T });
    };
  const withList =
    (fn: (l: TrainList, args: { request: Request; params: Record<string, string> }) => Response | Promise<Response>) =>
    guarded<Record<string, string>>((args) => {
      const l = needList(args.params.name!);
      return l ? fn(l, args) : err(404, `no clip list ${args.params.name}.toml`);
    });
  const body = async <T,>(request: Request): Promise<T> => ((await request.json().catch(() => ({}))) as T) ?? ({} as T);

  // ---- labels helpers ----
  const labelStems = (l: TrainList) => [...l.draft.videos.keys()].filter((s) => !l.draft.removed.has(s));
  const keyOfStem = (stem: string) => keyOf(`${TRAIN_FOLDER}/${stem}_FaceCamera.mp4`);
  const stemOfKey = (l: TrainList, key: string) => labelStems(l).find((s) => keyOfStem(s) === key) ?? null;
  const modified = (l: TrainList) => l.draft.pending || l.draft.added > 0 || l.draft.removed.size > 0 || [...l.draft.videos.values()].some((v) => v.dirty);
  const bandOf = (request: Request): [number, number] => {
    const q = new URL(request.url).searchParams;
    return [Number(q.get("band_lo") ?? BAND[0]), Number(q.get("band_hi") ?? BAND[1])];
  };

  const videoRow = (l: TrainList, stem: string): LabelVideo => {
    const v = l.draft.videos.get(stem)!;
    const changed = changedText(DETECTORS.find((d) => d.name === v.method), v.params);
    return {
      key: keyOfStem(stem),
      name: `${stem}_FaceCamera`,
      stem: `${stem}_FaceCamera`,
      group: stem,
      video: `${TRAIN_FOLDER}/${stem}_FaceCamera.mp4`,
      thermistor: `${TRAIN_FOLDER}/${stem}_thermistor.parquet`,
      method: v.method,
      changed,
      custom: v.custom,
      selection: v.selection,
      reviewed: v.reviewed,
      dirty: v.dirty,
      spans: { exclude: v.spans.exclude.length, include: v.spans.include.length },
    };
  };
  const labelsOf = (l: TrainList): Labels => ({
    name: l.name,
    path: `${root()}/${l.name}.toml`,
    modified: modified(l),
    stale: l.touched,
    list_events: l.draft.listEvents,
    pending_events: l.draft.pending,
    default_detector: DEFAULT_DETECTOR,
    band: BAND,
    added: l.draft.added,
    removed: l.draft.removed.size,
    detectors: DETECTORS,
    thresholds: THRESHOLDS,
    videos: labelStems(l).map((s) => videoRow(l, s)),
    work: null,
  });
  const analysisOf = (l: TrainList, stem: string, band: [number, number]): LabelAnalysis => {
    const v = l.draft.videos.get(stem)!;
    const ev = eventsOf(stem, v);
    const st = statsOf(ev, band);
    const h = histograms(st, band);
    const all = [...ev.inhale.map((t) => ({ t, kind: "inhale" as const })), ...ev.exhale.map((t) => ({ t, kind: "exhale" as const }))].sort((a, b) => a.t - b.t);
    const flagged = new Set(st.flagged);
    const rateAt = (t: number) => {
      const k = ev.inhale.indexOf(t);
      return k >= 0 && k + 1 < ev.inhale.length ? round(1 / (ev.inhale[k + 1]! - t)) : null;
    };
    const row = videoRow(l, stem);
    return {
      key: row.key,
      origin: ORIGIN,
      band,
      counts: { inhales: ev.inhale.length, exhales: ev.exhale.length, breaths: st.rates.length, mean_rate: mean(st.rates), outside: st.outside, ii_breaks: st.ii, ee_breaks: st.ee },
      rate_hist: h.rate,
      ie_hist: h.ie,
      ei_hist: h.ei,
      events: {
        t: all.map((e) => round(e.t)),
        kind: all.map((e) => e.kind),
        rate: all.map((e) => (e.kind === "inhale" ? rateAt(e.t) : null)),
        flagged: all.map((e) => e.kind === "inhale" && flagged.has(e.t)),
      },
      spans: copySpans(v.spans),
      detector: { method: v.method, params: { ...v.params }, custom: v.custom, changed: row.changed },
      selection: v.selection,
      reviewed: v.reviewed,
      dirty: v.dirty,
      can_undo: v.undo.length > 0,
      modified: modified(l),
    };
  };
  const traceOf = (l: TrainList, stem: string, request: Request): LabelTrace | Response => {
    const q = new URL(request.url).searchParams;
    const rec = recording(stem);
    const duration = rec.duration;
    const a = Math.max(0, Number(q.get("t0") ?? 0));
    const b = Math.min(duration, q.get("t1") === null ? duration : Number(q.get("t1")));
    const px = clamp(Math.floor(Number(q.get("px") ?? 1200)), 1, 20000);
    if (!(b > a)) return err(400, `span ${a} to ${b} s is empty`);
    const band = bandOf(request);
    const v = l.draft.videos.get(stem)!;
    const ev = eventsOf(stem, v);
    const st = statsOf(ev, band);
    const raw = rawOf(stem);
    const width = Math.pow(2, Math.round(Math.log2(Math.max((b - a) / 120, 1e-3))));
    const med = median(ev.inhale.slice(1).map((t, k) => t - ev.inhale[k]!)) ?? 1;
    let rate: LabelTrace["rate"];
    if (width > med) {
      const bins = new Map<number, number[]>();
      st.rates.forEach((hz, k) => {
        const i = Math.floor(ev.inhale[k]! / width);
        bins.set(i, [...(bins.get(i) ?? []), hz]);
      });
      const keys = [...bins.keys()].sort((x, y) => x - y).filter((i) => (i + 0.5) * width >= a - width && (i + 0.5) * width <= b + width);
      rate = { t: keys.map((i) => (i + 0.5) * width), hz: keys.map((i) => round(mean(bins.get(i)!)!)), binned: true, width };
    } else {
      const ks = st.rates.map((_, k) => k).filter((k) => ev.inhale[k]! >= a - width && ev.inhale[k]! <= b + width);
      rate = { t: ks.map((k) => ev.inhale[k]!), hz: ks.map((k) => round(st.rates[k]!)), binned: false, width };
    }
    const ampT: number[] = [];
    const ampV: number[] = [];
    const ampStep = Math.max(0.5, width);
    for (let t = Math.floor(a / ampStep) * ampStep; t <= b; t += ampStep) {
      let lo = Infinity;
      let hi = -Infinity;
      for (let i = Math.round(t * FS); i < Math.round((t + 1) * FS) && i < raw.length; i++) {
        lo = Math.min(lo, raw[i]!);
        hi = Math.max(hi, raw[i]!);
      }
      if (hi > lo) {
        ampT.push(round(t + 0.5, 3));
        ampV.push(round(hi - lo, 2));
      }
    }
    const inside = (t: number) => t >= a && t <= b;
    const flags = st.rates.map((hz, k) => ({ hz, t: (ev.inhale[k]! + ev.inhale[k + 1]!) / 2 })).filter((f) => (f.hz < band[0] || f.hz > band[1]) && inside(f.t));
    const markers = b - a <= MARKER_MAX_WINDOW_S;
    const marks = (times: number[]) => {
      const ts = times.filter(inside);
      return { t: ts, raw: ts.map((t) => at(raw, t)), proc: ts.map((t) => at(rec.y, t)) };
    };
    return {
      key: keyOfStem(stem),
      origin: ORIGIN,
      duration,
      fs: FS,
      raw: envelopeOf(raw, a, b, px),
      proc: envelopeOf(rec.y, a, b, px),
      rate,
      amplitude: { t: ampT, v: ampV },
      rate_flags: { t: flags.map((f) => f.t), hz: flags.map((f) => round(f.hz)) },
      flagged: { t: st.flagged.filter(inside), proc: st.flagged.filter(inside).map((t) => at(rec.y, t)) },
      markers,
      inhale: markers ? marks(ev.inhale) : null,
      exhale: markers ? marks(ev.exhale) : null,
      spans: copySpans(v.spans),
    };
  };
  const touch = (v: VideoState, spans = false) => {
    if (spans) {
      v.undo.push(copySpans(v.spans));
      if (v.undo.length > 50) v.undo.shift();
    }
    v.dirty = true;
  };
  const checkParams = (method: string, params: Record<string, number>): string | null => {
    const schema = DETECTORS.find((d) => d.name === method);
    if (!schema) return `no detector ${method}; known: ${DETECTORS.map((d) => d.name).join(", ")}`;
    for (const [k, x] of Object.entries(params)) {
      const p = schema.params.find((q) => q.name === k);
      if (!p) return `${k}: Extra inputs are not permitted`;
      if (typeof x !== "number" || !Number.isFinite(x)) return `${k}: Input should be a valid number`;
      if ((p.gt !== null && !(x > p.gt)) || (p.ge !== null && !(x >= p.ge))) return `${k}: Input should be greater than ${p.gt ?? p.ge}`;
      if ((p.lt !== null && !(x < p.lt)) || (p.le !== null && !(x <= p.le))) return `${k}: Input should be less than ${p.lt ?? p.le}`;
    }
    return null;
  };
  const giveDetector = (l: TrainList, stems: string[], method: string, params: Record<string, number>) => {
    const full = { ...Object.fromEntries(DETECTORS.find((d) => d.name === method)!.params.map((p) => [p.name, p.default])), ...params };
    for (const s of stems) {
      const v = l.draft.videos.get(s)!;
      v.method = method;
      v.params = { ...full };
      v.custom = true;
      touch(v);
    }
  };

  const LB = `${API}/train/lists/:name/labels`;

  const runEvents = () =>
    sse<{ history: string; status: string }>(`${API}/train/runs/:id/events`, ({ request, params, client }) => {
      if (!authed(request)) {
        client.error();
        return;
      }
      seed();
      const run = runs.find((r) => r.id === params.id);
      if (!run) {
        client.close();
        return;
      }
      let sent = Number(new URL(request.url).searchParams.get("after") ?? 0);
      let last = "";
      const tick = () => {
        try {
          const s = summaryOf(run);
          if (run.rows.length > sent) {
            client.send({ event: "history", data: JSON.stringify({ rows: run.rows.slice(sent), next: run.rows.length }) });
            sent = run.rows.length;
          }
          const { modified: _m, ...status } = s;
          const text = JSON.stringify(status);
          if (text !== last) {
            last = text;
            client.send({ event: "status", data: text });
          }
        } catch {
          clearInterval(timer);
        }
      };
      tick();
      const timer = setInterval(tick, 1000);
      request.signal.addEventListener("abort", () => clearInterval(timer));
    });

  /** Start a mock job that trains *run* epoch by epoch, sending snippets as it scores. */
  const train = (label: string, args: string, chosen: Run[], cache: boolean) => {
    const epochs = Math.max(...chosen.map((r) => r.planned));
    const output = [
      ...(cache ? ["preprocess: 4 clips to cache", "cached 4 of 4 clips"] : []),
      ...chosen.flatMap((r) => [
        `=== ${r.experiment}  seed ${r.seed}  -> ${summaryOf(r).path}`,
        ...Array.from({ length: r.planned }, (_, e) => `epoch ${e + 1}/${r.planned}`),
        "scoring the test groups",
      ]),
    ];
    const job = state.startJob(label, "run", args, { output, ms: trainMock.epochSeconds * 1000 });
    const list: Snippet[] = [];
    snippetsByJob.set(job.job.id, list);
    for (const r of chosen) {
      r.rows = [];
      r.scored = false;
      r.stoppedAt = null;
      r.startedAt = Date.now() + (cache ? 2 : 1) * trainMock.epochSeconds * 1000;
      r.job = job.job.id;
    }
    let shown = 0;
    const timer = setInterval(() => {
      const r = chosen[0]!;
      advance(r);
      if (r.rows.length > shown && r.rows.length <= epochs) {
        shown = r.rows.length;
        const s = snippetOf(shown);
        list.push(s);
        if (list.length > 50) list.shift();
        job.emitSnippets(s);
      }
      if (["done", "failed", "cancelled"].includes(job.job.state)) {
        clearInterval(timer);
        if (job.job.state === "cancelled") for (const x of chosen) x.stoppedAt = Date.now();
      }
    }, 500);
    return job;
  };

  return [
    ...(typeof EventSource === "undefined" ? [] : [runEvents()]),

    http.get(`${API}/jobs/:id/snippets`, ({ request, params }) => {
      if (!authed(request)) return err(401, "Open the link zephyr app printed");
      if (!state.jobs.some((j) => j.job.id === params.id)) return err(404, "no such job");
      return ok({ snippets: snippetsByJob.get(String(params.id)) ?? [] });
    }),

    // ---- lists and crops ----
    http.post(
      `${API}/train/preview`,
      guarded(async ({ request }) => {
        const b = await body<{ folder?: string; glob?: string; pattern?: string }>(request);
        const node = b.folder ? state.node(b.folder) : null;
        if (!node || node.kind !== "dir") return err(404, `${b.folder} is not a folder`);
        if (b.pattern !== undefined && !b.pattern.includes("(?P<group>"))
          return err(400, "file names: pattern must hold a (?P<group>...) group", { reason: "bad_naming" });
        const names = Object.keys(node.children ?? {});
        // A pattern given is searched in the stem as the server does (Python's (?P<…>)
        // as JavaScript's (?<…>)); a name it misses has no session and no files looked for.
        const pattern = b.pattern ? new RegExp(b.pattern.replace(/\(\?P</g, "(?<")) : null;
        const videos = names
          .filter(globTest(b.glob))
          .sort(new Intl.Collator(undefined, { numeric: true }).compare)
          .map((n) => {
            const stem = n.replace(/\.mp4$/, "");
            if (pattern && !pattern.test(stem))
              return { path: `${b.folder}/${n}`, name: n, group: null, has_timestamps: false, has_sensor: false };
            const group = stem.replace(/_(Face|Front|Side)Camera$/, "");
            return {
              path: `${b.folder}/${n}`,
              name: n,
              group,
              has_timestamps: names.includes(`${stem}_timestamps.csv`),
              has_sensor: names.includes(`${group}_thermistor.parquet`),
            };
          });
        return ok({ videos, groups: new Set(videos.filter((v) => v.group !== null).map((v) => v.group)).size, native: videos.length ? NATIVE : null, frames: frameChoices(videos.length ? NATIVE : null) });
      }),
    ),

    http.post(
      `${API}/train/lists`,
      guarded(async ({ request }) => {
        const b = await body<{ name?: string; folder?: string; glob?: string; divisor?: number; target_size?: [number, number]; frame_rate?: number }>(request);
        const name = b.name ?? "";
        if (!/^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,62}[A-Za-z0-9])?$/.test(name))
          return err(400, `list name '${name}': 1 to 64 letters, digits, '.', '_' or '-', starting and ending with a letter or digit`);
        const node = b.folder ? state.node(b.folder) : null;
        if (!node || node.kind !== "dir") return err(404, `${b.folder} is not a folder`);
        const names = Object.keys(node.children ?? {});
        const mp4 = names.filter(globTest(b.glob));
        if (!mp4.length) return err(400, `no videos match ${b.glob ?? "*.mp4"} in ${b.folder}`);
        const unsensed = mp4.filter((n) => !names.includes(`${n.replace(/\.mp4$/, "").replace(/_(Face|Front|Side)Camera$/, "")}_thermistor.parquet`));
        if (unsensed.length)
          return err(400, `${unsensed.length} video(s) have no breathing file; make the list of those with one (narrow the files), then add the others: ${unsensed.slice(0, 10).join(", ")}`, {
            reason: "no_sensor",
            videos: unsensed,
          });
        const lacking = mp4.filter((n) => !names.includes(n.replace(/\.mp4$/, "_timestamps.csv")));
        if (lacking.length && !b.frame_rate)
          return err(400, `${lacking.length} video(s) have no timestamps file; give their frames per second: ${lacking.slice(0, 10).join(", ")}`, {
            reason: "no_timestamps",
            videos: lacking,
          });
        if (lists.has(name)) return err(409, `${name}.toml exists: choose another name`, { reason: "list_exists" });
        const frame: [number, number] = b.target_size ?? [Math.floor(NATIVE[0] / (b.divisor ?? 1)), Math.floor(NATIVE[1] / (b.divisor ?? 1))];
        const stems = mp4.slice(0, 40).map((n) => n.replace(/_(Face|Front|Side)Camera\.mp4$|\.mp4$/, ""));
        const job = state.startJob(`Reading the videos of ${name}`, "clips", `scan ${b.folder} --glob ${b.glob ?? "*.mp4"} -o ${name}.toml && zephyr annotate ${name}.toml --prepare`, {
          steps: 6,
          ms: 300,
          onDone: () => {
            const draft: Draft = { videos: new Map(), listEvents: { ...DEFAULT_DETECTOR }, pending: false, removed: new Set(), added: 0, suggestions: null };
            const l: TrainList = { name, boxes: boxSetOf(name, stems, frame, Math.min(128, frame[1]), false), text: "", summary: trainListSummary(root()), draft, saved: cloneDraft(draft), touched: false };
            l.text = listText(l);
            lists.set(name, l);
            summarise(l);
          },
        });
        state.addLog("app", "info", `Made the clip list ${name}.toml: ${mp4.length} video(s)`);
        return ok({ job: job.job });
      }),
    ),

    http.get(`${API}/train/lists/:name/list`, withList((l) => ok({ text: l.text, version: versionOf(l.text) }))),
    http.put(
      `${API}/train/lists/:name/list`,
      withList(async (l, { request }) => {
        const b = await body<{ text: string; version: string; overwrite?: boolean }>(request);
        if (!/\[\[clip\]\]/.test(b.text ?? "")) return err(400, `${l.name}.toml is not saved: 1 validation error for ClipList\nclip\n  Field required`, { reason: "invalid_list" });
        if (versionOf(l.text) !== b.version && !b.overwrite)
          return err(409, `${l.name}.toml changed on disk since it was read`, { reason: "list_changed", version: versionOf(l.text) });
        l.text = b.text;
        l.touched = true; // the label editor's draft was read before this save
        state.addLog("app", "info", `Saved ${l.name}.toml from the editor`);
        return ok({ text: b.text, version: versionOf(b.text), outdated: [], job: null });
      }),
    ),
    http.post(
      `${API}/train/lists/:name/check`,
      withList((l) => {
        // `clips check`'s report (`print_checks`): one line per clip in use, its problems under it.
        const output: string[] = [];
        let bad = 0;
        const used = l.boxes.videos.filter((v) => !v.excluded);
        used.forEach((v, i) => {
          const problems: string[] = [];
          if (i === 3) problems.push("the video has 3601 frames but its timestamps 3600 rows: one row per frame is needed");
          if (!v.placed) problems.push("no crop box: place one in `zephyr app` (Snout)");
          const folder = v.video.split("/").at(-2);
          const facts = `timestamps 3600 camera_hz 60.0 duration_s 59.98 frames ${i === 3 ? 3601 : 3600}${v.sensor ? " sensor_hz 500.0 overlap_s 59.98" : ""}`;
          output.push(`${problems.length ? "BAD" : "ok "} ${folder}/${v.stem}  [${v.group}]  ${facts}`);
          for (const p of problems) output.push(`      - ${p}`);
          bad += Number(problems.length > 0);
        });
        output.push(`${used.length - bad} of ${used.length} clip(s) ok`);
        return ok({ job: state.startJob(`Checking the files of ${l.name}`, "clips", `check ${l.name}.toml`, { output, ms: 60 }).job });
      }),
    ),
    http.post(
      `${API}/train/lists/:name/videos`,
      withList(async (l, { request }) => {
        const b = await body<{ paths?: string[]; frame_rate?: number }>(request);
        const known = new Set(l.boxes.videos.map((v) => v.video));
        const fresh = (b.paths ?? []).filter((p) => !known.has(p));
        if (!fresh.length) return err(400, `every video given is in ${l.name}.toml already`);
        const lacking = fresh.filter((p) => !state.node(p.replace(/\.mp4$/, "_timestamps.csv")));
        if (lacking.length && !b.frame_rate)
          return err(400, `${lacking.length} video(s) have no timestamps file; give their frames per second`, { reason: "no_timestamps", videos: lacking.map((p) => p.split("/").at(-1)) });
        const job = state.startJob(`Reading the videos added to ${l.name}`, "annotate", `${l.name}.toml --prepare`, {
          steps: 3,
          ms: 200,
          onDone: () => {
            for (const path of fresh) {
              const stem = path.split("/").at(-1)!.replace(/\.mp4$/, "");
              const group = stem.replace(/_(Face|Front|Side)Camera$/, "");
              const folder = path.slice(0, path.lastIndexOf("/"));
              const row = rowOf(group, l.boxes.videos.length, l.boxes.frame, l.boxes.box_size);
              l.boxes.videos.push({
                ...row,
                key: keyOf(path),
                stem,
                video: path,
                sensor: !!state.node(`${folder}/${group}_thermistor.parquet`),
                placed: false,
                by: null,
                score: null,
                box: null,
                timestamps: b.frame_rate ? null : true,
                frame_rate: b.frame_rate ?? null,
                parts: [{ stem, video: path, own: false, box: null, frame: l.boxes.frame }],
              });
            }
            const used = l.boxes.videos.filter((v) => !v.excluded);
            l.boxes = { ...l.boxes, placed: used.filter((v) => v.placed).length, total: used.length };
            l.text = listText(l);
            summarise(l);
          },
        });
        state.addLog("app", "info", `Added ${fresh.length} video(s) to ${l.name}.toml`);
        return ok({ job: job.job });
      }),
    ),
    http.get(
      `${API}/train/lists/:name/recording`,
      withList((_l, { request }) => recordingFiles(state, request, true)),
    ),
    http.post(
      `${API}/train/lists/:name/clip`,
      withList(async (l, { request }) => {
        const b = await body<{ video?: string; group?: string; thermistor?: string; timestamps?: string; frame_rate?: number }>(request);
        const video = b.video ?? "";
        if (!video.startsWith("/") || video.split("/").includes("..")) return err(400, `video ${JSON.stringify(video)} must be an absolute path`);
        if (!state.node(video)) return err(404, `no video file ${video}`);
        const name = video.split("/").at(-1)!;
        if (l.boxes.videos.some((v) => v.parts.some((p) => p.video === video))) return err(400, `${name} is in ${l.name}.toml already`, { reason: "listed" });
        if (!!b.timestamps === !!b.frame_rate)
          return err(400, `${name}: give its timestamps file or its frames per second`, b.timestamps ? {} : { reason: "no_timestamps", videos: [name] });
        for (const [what, path] of [["sensor", b.thermistor], ["timestamps", b.timestamps]] as const)
          if (path && !state.node(path)) return err(404, `no ${what} file ${path}`);
        const stem = name.replace(/\.[^.]+$/, "");
        const group = b.group?.trim() || stem;
        const job = state.startJob(`Reading the videos added to ${l.name}`, "annotate", `${l.name}.toml --prepare`, {
          steps: 3,
          ms: 200,
          onDone: () => {
            const row = rowOf(group, l.boxes.videos.length, l.boxes.frame, l.boxes.box_size);
            l.boxes.videos.push({
              ...row,
              key: keyOf(video),
              stem,
              group,
              video,
              sensor: !!b.thermistor,
              placed: false,
              by: null,
              score: null,
              box: null,
              timestamps: b.frame_rate ? null : true,
              frame_rate: b.frame_rate ?? null,
              parts: [{ stem, video, own: false, box: null, frame: l.boxes.frame }],
            });
            const used = l.boxes.videos.filter((v) => !v.excluded);
            l.boxes = { ...l.boxes, placed: used.filter((v) => v.placed).length, total: used.length };
            l.text = listText(l);
            summarise(l);
          },
        });
        state.addLog("app", "info", `Added ${name} to ${l.name}.toml by its files: session ${group}`);
        return ok({ job: job.job });
      }),
    ),
    http.post(
      `${API}/train/lists/:name/videos/remove`,
      withList(async (l, { request }) => {
        const keys = new Set((await body<{ keys?: string[] }>(request)).keys ?? []);
        const unknown = [...keys].filter((k) => !l.boxes.videos.some((v) => v.key === k));
        if (unknown.length) return err(404, `no video ${unknown.join(", ")} in ${l.name}.toml`);
        if (keys.size >= l.boxes.videos.length) return err(400, `${l.name}.toml keeps one video at least`);
        l.boxes.videos = l.boxes.videos.filter((v) => !keys.has(v.key));
        const used = l.boxes.videos.filter((v) => !v.excluded);
        l.boxes = { ...l.boxes, placed: used.filter((v) => v.placed).length, total: used.length };
        l.text = listText(l);
        summarise(l);
        state.addLog("app", "info", `Took ${keys.size} video(s) out of ${l.name}.toml (the files are kept)`);
        return ok(l.boxes);
      }),
    ),
    http.get(
      `${API}/train/lists/:name/groups`,
      withList((l) => {
        const groups = new Map<string, { name: string; clips: number; sensed: number; excluded: number }>();
        for (const v of l.boxes.videos) {
          const g = groups.get(v.group) ?? { name: v.group, clips: 0, sensed: 0, excluded: 0 };
          if (v.excluded) g.excluded += 1;
          else {
            g.clips += 1;
            g.sensed += Number(v.sensor);
          }
          groups.set(v.group, g);
        }
        return ok({ list: l.name, groups: [...groups.values()].filter((g) => g.clips) });
      }),
    ),
    http.get(`${API}/train/lists/:name/boxes`, withList((l) => ok(l.boxes))),
    http.post(
      `${API}/train/lists/:name/frames/prepare`,
      withList((l) => ok({ job: state.startJob(`Reading the videos of ${l.name}`, "annotate", `${l.name}.toml --prepare`, { steps: 4, ms: 300 }).job })),
    ),

    ...boxRoutes(),

    // ---- labels ----
    http.get(LB, withList((l) => (l.draft.videos.size ? ok(labelsOf(l)) : err(400, `${l.name}.toml: no labelled clips`, { reason: "no_sensor" })))),
    http.get(`${LB}/work`, withList(() => ok(null))),
    http.get(
      `${LB}/videos/:key/trace`,
      withList((l, { request, params }) => {
        const stem = stemOfKey(l, params.key!);
        if (!stem) return err(404, `no labelled video '${params.key}' in this list`);
        const out = traceOf(l, stem, request);
        return out instanceof Response ? out : ok(out);
      }),
    ),
    http.get(
      `${LB}/videos/:key/analysis`,
      withList((l, { request, params }) => {
        const stem = stemOfKey(l, params.key!);
        return stem ? ok(analysisOf(l, stem, bandOf(request))) : err(404, `no labelled video '${params.key}' in this list`);
      }),
    ),
    http.put(
      `${LB}/videos/:key/detector`,
      withList(async (l, { request, params }) => {
        const stem = stemOfKey(l, params.key!);
        if (!stem) return err(404, `no labelled video '${params.key}' in this list`);
        const b = await body<Detector>(request);
        const why = checkParams(b.method, b.params ?? {});
        if (why) return err(400, `bad parameters: ${why}`, { reason: "bad_params" });
        const started = performance.now();
        giveDetector(l, [stem], b.method, b.params ?? {});
        const out = analysisOf(l, stem, bandOf(request));
        return ok({ ...out, took_ms: round(performance.now() - started + 38, 1) });
      }),
    ),
    http.post(
      `${LB}/detector`,
      withList(async (l, { request }) => {
        const b = await body<Detector & { keys?: string[]; all?: boolean }>(request);
        const stems = b.all ? labelStems(l).filter((s) => l.draft.videos.get(s)!.selection !== "exclude") : (b.keys ?? []).map((k) => stemOfKey(l, k));
        if (!b.all && !b.keys?.length) return err(400, "give keys or all");
        if (stems.some((s) => s === null)) return err(404, "no labelled video in this list");
        const why = checkParams(b.method, b.params ?? {});
        if (why) return err(400, `bad parameters: ${why}`, { reason: "bad_params" });
        giveDetector(l, stems as string[], b.method, b.params ?? {});
        state.addLog("app", "info", `Gave ${stems.length} video(s) of ${l.name}.toml ${b.method}`);
        return ok(labelsOf(l));
      }),
    ),
    http.post(
      `${LB}/auto`,
      withList((l) => {
        for (const s of labelStems(l)) {
          const v = l.draft.videos.get(s)!;
          Object.assign(v, { method: DEFAULT_DETECTOR.method, params: { ...DEFAULT_DETECTOR.params }, custom: false });
          touch(v);
        }
        l.draft.listEvents = { method: DEFAULT_DETECTOR.method, params: { ...DEFAULT_DETECTOR.params } };
        l.draft.pending = true;
        return ok(labelsOf(l));
      }),
    ),
    http.post(
      `${LB}/marks`,
      withList(async (l, { request }) => {
        const b = await body<{ keys: string[]; selection?: Selection; reviewed?: boolean }>(request);
        if (!("selection" in b) && !("reviewed" in b)) return err(400, "give selection or reviewed");
        const stems = (b.keys ?? []).map((k) => stemOfKey(l, k));
        if (!stems.length || stems.some((s) => s === null)) return err(404, "no labelled video in this list");
        if ("selection" in b) {
          if (![null, "include", "exclude"].includes(b.selection ?? null)) return err(400, "selection: null, include or exclude");
          const left = labelStems(l).filter((s) => !(stems as string[]).includes(s) && l.draft.videos.get(s)!.selection !== "exclude");
          if (b.selection === "exclude" && !left.length) return err(400, "not changed: every clip would be excluded");
        }
        for (const s of stems as string[]) {
          const v = l.draft.videos.get(s)!;
          if ("selection" in b) v.selection = b.selection ?? null;
          if (typeof b.reviewed === "boolean") v.reviewed = b.reviewed;
          touch(v);
        }
        return ok(labelsOf(l));
      }),
    ),
    http.post(
      `${LB}/videos/:key/spans`,
      withList(async (l, { request, params }) => {
        const stem = stemOfKey(l, params.key!);
        if (!stem) return err(404, `no labelled video '${params.key}' in this list`);
        const b = await body<{ kind?: "exclude" | "include"; start: number; end: number }>(request);
        const kind = b.kind ?? "exclude";
        if (kind !== "exclude" && kind !== "include") return err(400, "kind: exclude or include");
        const [a, z] = [Math.min(b.start, b.end), Math.max(b.start, b.end)];
        if (!(z > a)) return err(400, "span not changed: a span needs a length");
        const v = l.draft.videos.get(stem)!;
        touch(v, true);
        v.spans[kind] = [...v.spans[kind], [round(a), round(z)] as [number, number]].sort((x, y) => x[0] - y[0]);
        return ok(analysisOf(l, stem, bandOf(request)));
      }),
    ),
    http.put(
      `${LB}/videos/:key/spans/:kind/:index`,
      withList(async (l, { request, params }) => {
        const stem = stemOfKey(l, params.key!);
        if (!stem) return err(404, `no labelled video '${params.key}' in this list`);
        const kind = params.kind as "exclude" | "include";
        if (kind !== "exclude" && kind !== "include") return err(400, "kind: exclude or include");
        const v = l.draft.videos.get(stem)!;
        const i = Number(params.index);
        if (!(i >= 0 && i < v.spans[kind].length)) return err(400, `span not changed: no ${kind} span ${params.index}`);
        const b = await body<{ start: number; end: number }>(request);
        touch(v, true);
        v.spans[kind][i] = [round(Math.min(b.start, b.end)), round(Math.max(b.start, b.end))];
        v.spans[kind].sort((x, y) => x[0] - y[0]);
        return ok(analysisOf(l, stem, bandOf(request)));
      }),
    ),
    http.post(
      `${LB}/videos/:key/spans/remove`,
      withList(async (l, { request, params }) => {
        const stem = stemOfKey(l, params.key!);
        if (!stem) return err(404, `no labelled video '${params.key}' in this list`);
        const b = await body<{ at?: number; kind?: "exclude" | "include"; spans?: { kind: "exclude" | "include"; index: number }[] }>(request);
        if ((b.at === undefined) === !b.spans?.length) return err(400, "give at or spans");
        const v = l.draft.videos.get(stem)!;
        const before = JSON.stringify(v.spans);
        const next = copySpans(v.spans);
        if (b.at !== undefined) {
          for (const kind of b.kind ? [b.kind] : (["exclude", "include"] as const)) {
            const i = next[kind].findIndex(([x, y]) => b.at! >= x && b.at! <= y);
            if (i >= 0) {
              next[kind].splice(i, 1);
              break;
            }
          }
        } else
          for (const kind of ["exclude", "include"] as const) {
            const gone = new Set(b.spans!.filter((s) => s.kind === kind).map((s) => s.index));
            next[kind] = next[kind].filter((_, i) => !gone.has(i));
          }
        if (JSON.stringify(next) === before) return err(400, "span not changed: no span there");
        touch(v, true);
        v.spans = next;
        return ok(analysisOf(l, stem, bandOf(request)));
      }),
    ),
    http.post(
      `${LB}/videos/:key/spans/undo`,
      withList((l, { request, params }) => {
        const stem = stemOfKey(l, params.key!);
        if (!stem) return err(404, `no labelled video '${params.key}' in this list`);
        const v = l.draft.videos.get(stem)!;
        const last = v.undo.pop();
        if (!last) return err(400, "span not changed: nothing to undo");
        v.spans = last;
        v.dirty = true;
        return ok(analysisOf(l, stem, bandOf(request)));
      }),
    ),
    http.post(
      `${LB}/spans/clear`,
      withList(async (l, { request }) => {
        const b = await body<{ keys?: string[]; unreviewed?: boolean }>(request);
        const stems = b.unreviewed ? labelStems(l).filter((s) => !l.draft.videos.get(s)!.reviewed) : (b.keys ?? []).map((k) => stemOfKey(l, k)).filter((s): s is string => !!s);
        if (!stems.length) return err(400, "no videos to clear");
        let cleared = 0;
        for (const s of stems) {
          const v = l.draft.videos.get(s)!;
          if (v.spans.exclude.length || v.spans.include.length) {
            touch(v, true);
            v.spans = { exclude: [], include: [] };
            cleared += 1;
          }
        }
        return ok({ ...labelsOf(l), cleared });
      }),
    ),
    http.get(
      `${LB}/metrics`,
      withList((l, { request }) => {
        const band = bandOf(request);
        const rows = labelStems(l).map((s) => {
          const a = analysisOf(l, s, band);
          const v = l.draft.videos.get(s)!;
          return {
            key: a.key,
            inhales: a.counts.inhales,
            exhales: a.counts.exhales,
            mean_rate: a.counts.mean_rate,
            outside: a.counts.outside,
            ie_median: a.ie_hist.median,
            ei_median: a.ei_hist.median,
            ii_breaks: a.counts.ii_breaks,
            ee_breaks: a.counts.ee_breaks,
            amplitude: round(70 + 20 * hash(s, 1), 1),
            snr_db: round(recording(s).noisy.size > 3 ? 2 + 3 * hash(s, 2) : 9 + 6 * hash(s, 2), 1),
            spans: v.spans.exclude.length + v.spans.include.length,
            selection: v.selection,
          };
        });
        const used = rows.filter((r) => r.selection !== "exclude");
        const meanOf = (k: string) => mean(used.map((r) => (r as unknown as Record<string, number | null>)[k]).filter((x): x is number => typeof x === "number"));
        return ok({
          metrics: METRICS,
          rows: rows.map(({ selection: _s, ...r }) => r),
          mean: Object.fromEntries(METRICS.map((k) => [k, meanOf(k) === null ? null : round(meanOf(k)!, 3)])),
          used: used.length,
          excluded: rows.length - used.length,
          took_s: 0.42,
        });
      }),
    ),
    http.post(
      `${LB}/suggestions`,
      withList(async (l, { request }) => {
        const b = await body<{ thresholds?: Record<string, number> }>(request);
        const unknown = Object.keys(b.thresholds ?? {}).filter((k) => !THRESHOLDS.some((t) => t.name === k));
        if (unknown.length) return err(400, `no threshold ${unknown.sort().join(", ")}`);
        const cut = 6 + (b.thresholds?.min_snr_gap_db ?? 3) - 3;
        const rows = labelStems(l).map((s, i) => {
          const v = l.draft.videos.get(s)!;
          const snr = round(i === 1 ? 4.2 : 9 + 5 * hash(s, 3), 1);
          const reason = snr < cut ? `SNR ${snr.toFixed(1)} dB below ${cut.toFixed(1)}` : "";
          return {
            key: keyOfStem(s),
            current: v.selection,
            reviewed: v.reviewed,
            suggested: (reason ? "exclude" : "include") as "include" | "exclude",
            snr_db: snr,
            consistency_z: round(-1 + 2 * hash(s, 4), 2),
            good_frac: round(reason ? 0.31 : 0.8 + 0.15 * hash(s, 5), 2),
            artifacts: Math.floor(4 * hash(s, 6)),
            accepted_s: round(recording(s).duration * (reason ? 0.2 : 0.85), 1),
            include_spans: reason ? 0 : 2,
            reason,
          };
        });
        const out: Suggestions = { rows, snr_threshold: cut, include: rows.filter((r) => r.suggested === "include").length, exclude: rows.filter((r) => r.suggested === "exclude").length };
        l.draft.suggestions = out;
        return ok({ ...out, took_s: 1.8 });
      }),
    ),
    http.get(`${LB}/suggestions`, withList((l) => (l.draft.suggestions ? ok(l.draft.suggestions) : err(404, "run the suggestions first", { reason: "no_suggestions" })))),
    http.post(
      `${LB}/suggestions/apply`,
      withList((l) => {
        const s = l.draft.suggestions;
        if (!s) return err(400, "run the suggestions first", { reason: "no_suggestions" });
        let changed = 0;
        for (const row of s.rows) {
          const stem = stemOfKey(l, row.key);
          const v = stem ? l.draft.videos.get(stem) : undefined;
          if (!v || v.reviewed || v.selection === row.suggested) continue;
          v.selection = row.suggested;
          touch(v);
          changed += 1;
        }
        return ok({ ...labelsOf(l), changed });
      }),
    ),
    http.post(
      `${LB}/videos`,
      withList(async (l, { request }) => {
        const b = await body<{ paths?: string[] }>(request);
        if (!b.paths?.length) return err(400, "paths: give at least one video");
        l.draft.added += b.paths.length;
        return ok({ ...labelsOf(l), added_now: b.paths.length });
      }),
    ),
    http.post(
      `${LB}/videos/remove`,
      withList(async (l, { request }) => {
        const b = await body<{ keys?: string[] }>(request);
        const stems = (b.keys ?? []).map((k) => stemOfKey(l, k)).filter((s): s is string => !!s);
        if (labelStems(l).filter((s) => !stems.includes(s) && l.draft.videos.get(s)!.selection !== "exclude").length === 0)
          return err(400, "cannot remove: a clip list needs at least one video in use");
        for (const s of stems) l.draft.removed.add(s);
        l.draft.suggestions = null;
        return ok(labelsOf(l));
      }),
    ),
    http.post(
      `${LB}/save`,
      withList(async (l, { request }) => {
        const b = await body<{ overwrite?: boolean }>(request);
        if (l.touched && !b.overwrite) return err(409, `${l.name}.toml changed on disk since the editor read it`, { reason: "list_changed" });
        for (const v of l.draft.videos.values()) {
          v.dirty = false;
          v.undo = [];
        }
        for (const s of l.draft.removed) l.draft.videos.delete(s);
        l.draft.removed.clear();
        l.draft.added = 0;
        l.draft.pending = false;
        l.saved = cloneDraft(l.draft);
        l.text = listText(l);
        l.touched = false;
        summarise(l);
        const saved = [...l.draft.videos.values()].filter((v) => v.custom).length;
        state.addLog("app", "info", `Saved the labels of ${l.name}.toml: ${saved} video(s) with a detector of their own`);
        return ok({ ...labelsOf(l), saved });
      }),
    ),
    http.post(
      `${LB}/reload`,
      withList((l) => {
        l.draft = cloneDraft(l.saved);
        l.touched = false;
        return ok(labelsOf(l));
      }),
    ),

    // ---- split ----
    http.post(
      `${API}/train/split`,
      guarded(async ({ request }) => {
        const b = await body<{ list: string; shares?: [number, number, number]; draw?: number }>(request);
        const l = needList(b.list);
        if (!l) return err(404, `no clip list ${b.list}.toml`);
        const groups = [...new Set(l.boxes.videos.filter((v) => !v.excluded).map((v) => v.group))];
        const shares = b.shares ?? [60, 20, 20];
        if (shares[0] <= 0 || shares[2] <= 0 || shares[1] < 0) return err(400, "cannot split: train and test need a share above 0, validation 0 or more");
        const wanted = shares.filter((s) => s > 0).length;
        if (groups.length < wanted) return err(400, `cannot split: ${groups.length} group(s) cannot fill ${wanted} sides; add sessions or drop validation`);
        const total = shares[0] + shares[1] + shares[2];
        const counts = shares.map((s) => Math.floor((s / total) * groups.length));
        let left = groups.length - counts.reduce((a, c) => a + c, 0);
        for (const k of [0, 2, 1]) if (left > 0) (counts[k]! += 1), (left -= 1);
        for (const k of [0, 1, 2]) if (shares[k]! > 0 && counts[k] === 0) (counts[k] = 1), (counts[counts.indexOf(Math.max(...counts))]! -= 1);
        const draw = b.draw ?? 1;
        const order = groups.map((g, i) => ({ g, r: hash(`${g}`, draw * 101 + i) })).sort((x, y) => x.r - y.r).map((x) => x.g);
        const side = (a: number, z: number) => order.slice(a, z).sort((x, y) => groups.indexOf(x) - groups.indexOf(y));
        return ok({ train: side(0, counts[0]!), val: side(counts[0]!, counts[0]! + counts[1]!), test: side(counts[0]! + counts[1]!, groups.length), name: `split-${draw}` });
      }),
    ),
    http.get(`${API}/train/experiments`, guarded(() => ok([...experiments.values()].map(experimentSummary)))),
    http.post(
      `${API}/train/experiments`,
      guarded(async ({ request }) => {
        const b = await body<{ name: string; list: string; train: string[]; val?: string[]; test: string[] | Record<string, string[]>; seeds?: number[]; epochs?: number; steps_per_epoch?: number; device?: string; amp?: string; num_workers?: number; confirm_no_validation?: boolean }>(request);
        if (!/^[A-Za-z0-9._-]+$/.test(b.name ?? "")) return err(400, `experiment name '${b.name}': letters, digits, '.', '_' or '-'`);
        const l = needList(b.list);
        if (!l) return err(404, `no clip list ${b.list}.toml`);
        if (experiments.has(b.name)) return err(409, `experiments/${b.name}.toml exists: give the new one another name (or edit that one as text)`, { reason: "experiment_exists" });
        if (!b.val?.length && !b.confirm_no_validation)
          return err(409, "no session is set aside for stopping early: no calibration will be made (no quality-control reference; the onset threshold stays 0.5)", { reason: "no_validation" });
        const unboxed = l.boxes.videos.filter((v) => !v.placed && !v.excluded);
        if (unboxed.length)
          return err(400, `experiments/${b.name}.toml: 1 validation error for Experiment\nfold.0\n  Value error, ${unboxed.length} clip(s) have no box; place them in Snout`, { reason: "invalid_experiment" });
        const test = Array.isArray(b.test) ? b.test : Object.values(b.test ?? {}).flat();
        const known = new Set(l.boxes.videos.map((v) => v.group));
        const unknown = [...b.train, ...(b.val ?? []), ...test].filter((g) => !known.has(g));
        if (unknown.length) return err(400, `experiments/${b.name}.toml: groups not in ${l.name}.toml: ${unknown.join(", ")}`, { reason: "invalid_experiment" });
        const e: Experiment = { name: b.name, text: "", train: b.train, val: b.val ?? [], test, seeds: b.seeds?.length ? b.seeds : [1], epochs: b.epochs ?? 40, steps: b.steps_per_epoch ?? 500, device: b.device ?? null, amp: b.amp ?? null, workers: b.num_workers ?? null };
        e.text = experimentText(e);
        experiments.set(e.name, e);
        summarise(l);
        state.addLog("app", "info", `Wrote experiments/${e.name}.toml: train ${e.train.join(", ")}; test ${e.test.join(", ")}`);
        return ok(experimentSummary(e));
      }),
    ),
    http.get(
      `${API}/train/experiments/:name/cache`,
      guarded(({ params }) => {
        const e = experiments.get(String(params.name));
        if (!e) return err(404, `no experiment experiments/${params.name}.toml`);
        runs.forEach(advance);
        const cached = runs.some((r) => r.rows.length) && e.name === TRAIN_EXPERIMENT;
        return ok(cached ? { need_bytes: 0, free_bytes: 182_000_000_000, todo: 0, cached: 5, unknown: 0 } : { need_bytes: 2_140_000_000, free_bytes: 182_000_000_000, todo: 4, cached: 1, unknown: 0 });
      }),
    ),
    http.get(
      `${API}/train/experiments/:name/text`,
      guarded(({ params }) => {
        const e = experiments.get(String(params.name));
        return e ? ok({ text: e.text, version: versionOf(e.text) }) : err(404, `no experiment experiments/${params.name}.toml`);
      }),
    ),
    http.put(
      `${API}/train/experiments/:name/text`,
      guarded(async ({ request, params }) => {
        const name = String(params.name);
        const b = await body<{ text: string; version: string | null; overwrite?: boolean; replace?: boolean }>(request);
        const why = experimentError(b.text ?? "");
        if (why) return err(400, `experiments/${name}.toml is not saved: ${why}`, { reason: "invalid_experiment" });
        const e = experiments.get(name);
        if (e) {
          if (b.version !== null && b.version !== versionOf(e.text) && !b.overwrite)
            return err(409, `experiments/${name}.toml changed on disk since it was read`, { reason: "experiment_changed", version: versionOf(e.text) });
          if (!b.replace) {
            runs.forEach(advance);
            const real = runs.filter((r) => r.experiment === name && !r.smoke && r.rows.length).length;
            return err(409, `experiments/${name}.toml exists; saving replaces it${real ? ` (${real} run(s) were trained from it; they keep their own config.json)` : ""}`, {
              reason: "experiment_exists",
              runs: real,
            });
          }
          e.text = b.text;
        } else experiments.set(name, { name, text: b.text, train: [], val: [], test: [], seeds: [1], epochs: 40, steps: 500, device: null, amp: null, workers: null });
        const saved = experiments.get(name)!;
        const seeds = /^seeds\s*=\s*\[([^\]]*)\]/m.exec(b.text);
        if (seeds) saved.seeds = seeds[1]!.split(",").map(Number).filter(Number.isFinite);
        for (const l of lists.values()) summarise(l);
        state.addLog("app", "info", `${e ? "Replaced" : "Wrote"} experiments/${name}.toml from the editor`);
        return ok({ text: b.text, version: versionOf(b.text), experiment: experimentSummary(saved) });
      }),
    ),

    // ---- preprocess, train ----
    http.post(
      `${API}/train/preprocess`,
      guarded(async ({ request }) => {
        const b = await body<{ experiment?: string; list?: string; confirm_cache?: boolean }>(request);
        if (!b.experiment === !b.list) return err(400, "give experiment or list");
        if (!b.confirm_cache)
          return err(409, "preprocessing writes about 2.1 GB into cache/ for 4 clip(s)", { reason: "cache_space", need_bytes: 2_140_000_000, free_bytes: 182_000_000_000, todo: 4, cached: 1, unknown: 0 });
        return ok({ job: state.startJob(`Preprocessing the clips of ${b.experiment ?? b.list}`, "preprocess", `${TRAIN_LIST}.toml --cache cache`, { steps: 8, ms: 300 }).job });
      }),
    ),
    http.post(
      `${API}/train/runs`,
      guarded(async ({ request }) => {
        const b = await body<{ experiment: string; mode: "smoke" | "run" | "resume"; device?: string; restart?: boolean; rescore?: boolean; confirm_cache?: boolean; snippets?: unknown }>(request);
        const e = experiments.get(b.experiment);
        if (!e) return err(404, `no experiment experiments/${b.experiment}.toml`);
        const why = experimentError(e.text);
        if (why) return err(400, `${e.name}.toml does not load: ${why}`, { reason: "invalid_experiment" });
        if (!["smoke", "run", "resume"].includes(b.mode)) return err(400, "mode: smoke, run or resume");
        const smoke = b.mode === "smoke";
        runs.forEach(advance);
        const mine = runs.filter((r) => r.experiment === e.name && r.smoke === smoke);
        const started = mine.filter((r) => r.rows.length || r.startedAt !== null);
        if (b.mode !== "resume" && started.length && !b.restart)
          return err(409, `${started.length} ${smoke ? "smoke " : ""}run(s) exist; running again deletes them (checkpoints, history and scores) and trains from scratch`, {
            reason: "runs_exist",
            smoke,
            runs: started.map((r) => ({ label: summaryOf(r).label, status: summaryOf(r).status })),
          });
        const scored = mine.filter((r) => r.scored);
        if (b.mode === "resume" && scored.length && !b.rescore)
          return err(409, `resume also scores ${scored.length} finished run(s) again, replacing their evaluation.json`, { reason: "rescore", runs: scored.map((r) => summaryOf(r).label) });
        const cacheNeeded = !runs.some((r) => r.rows.length) || e.name !== TRAIN_EXPERIMENT;
        if (cacheNeeded && !b.confirm_cache)
          return err(409, "preprocessing writes about 2.1 GB into cache/ for 4 clip(s)", { reason: "cache_space", need_bytes: 2_140_000_000, free_bytes: 182_000_000_000, todo: 4, cached: 1, unknown: 0 });
        const chosen = e.seeds.map((seedN) => {
          const id = keyOf(`${root()}/runs/${e.name}/${smoke ? "smoke/" : ""}${e.name}/seed-${seedN}`);
          let r = runs.find((x) => x.id === id);
          if (!r) {
            r = { id, experiment: e.name, seed: seedN, smoke, planned: smoke ? 2 : e.epochs, rows: [], startedAt: null, stoppedAt: null, scored: false, extra: [], job: null };
            runs.push(r);
          }
          return r;
        });
        const toTrain = b.mode === "resume" ? chosen.filter((r) => !r.scored) : chosen;
        const label = { smoke: `Smoke run of ${e.name}`, run: `Training ${e.name}`, resume: `Resuming ${e.name}` }[b.mode];
        const flags = smoke ? "--smoke --restart" : b.mode === "run" ? "--restart" : "--resume";
        const job = train(label, `experiments/${e.name}.toml --save-traces ${flags}${b.device ? ` --device ${b.device}` : ""}`, toTrain.length ? toTrain : chosen, cacheNeeded);
        state.addLog("app", "info", `Asked for: ${label}`);
        return ok({ job: job.job, runs: chosen.map((r) => r.id) });
      }),
    ),
    http.get(
      `${API}/train/runs`,
      guarded(({ request }) => {
        const experiment = new URL(request.url).searchParams.get("experiment");
        const out = [...runs]
          .sort((a, b) => Number(a.smoke) - Number(b.smoke))
          .map(summaryOf)
          .filter((r) => r.trained || r.running || r.status);
        return ok(experiment ? out.filter((r) => r.experiment === experiment) : out);
      }),
    ),
    http.get(
      `${API}/train/runs/:id`,
      guarded(({ params }) => {
        const r = runs.find((x) => x.id === params.id);
        return r ? ok(summaryOf(r)) : err(404, "no run there");
      }),
    ),
    http.get(
      `${API}/train/runs/:id/history`,
      guarded(({ request, params }) => {
        const r = runs.find((x) => x.id === params.id);
        if (!r) return err(404, "no run there");
        advance(r);
        const after = Number(new URL(request.url).searchParams.get("after") ?? 0);
        return ok({ rows: r.rows.slice(after), next: r.rows.length });
      }),
    ),
    http.get(
      `${API}/train/runs/:id/scores/:source`,
      guarded(({ params }) => {
        const r = runs.find((x) => x.id === params.id);
        if (!r) return err(404, "no run there");
        advance(r);
        const source = String(params.source);
        const have = (source === "test" && r.scored) || r.extra.includes(source);
        return have ? ok(scoresOf(r, source, root())) : err(404, `no scores '${source}' for this run`);
      }),
    ),
    http.get(
      `${API}/train/runs/:id/trace`,
      guarded(({ request, params }) => {
        const r = runs.find((x) => x.id === params.id);
        if (!r) return err(404, "no run there");
        const q = new URL(request.url).searchParams;
        const clip = q.get("clip") ?? "";
        if (!r.scored) return err(404, `no trace saved for ${clip}: score the run's test groups again`);
        const stem = clip.replace(/_part_\d+$/, "");
        const rec = recording(TRAIN_STEMS.includes(stem) ? stem : TRAIN_STEMS[3]!);
        const px = clamp(Number(q.get("px") ?? 1200), 1, 20000);
        const a = Math.max(0, Number(q.get("t0") ?? 0));
        const b = Math.min(rec.duration, q.get("t1") === null ? rec.duration : Number(q.get("t1")));
        const predicted = new Float32Array(rec.y.length);
        for (let i = 0; i < rec.y.length; i++) predicted[i] = rec.y[i]! * 0.92 + (hash(clip, i % 997) - 0.5) * 0.18;
        const onset = envelopeOf(rec.onset, a, b, px);
        const out: ScoredTrace = {
          clip,
          origin: ORIGIN,
          duration: rec.duration,
          prediction: envelopeOf(predicted, a, b, px),
          truth: envelopeOf(rec.y, a, b, px),
          onset: { t: onset.t, hi: onset.hi },
          threshold: 0.5,
          inhale: rec.inhales.filter((t, k) => t >= a && t <= b && hash(clip, k) > 0.06),
          truth_inhale: rec.inhales.filter((t) => t >= a && t <= b),
        };
        return ok(out);
      }),
    ),
    http.post(
      `${API}/train/runs/:id/evaluate`,
      guarded(async ({ request, params }) => {
        const r = runs.find((x) => x.id === params.id);
        if (!r) return err(404, "no run there");
        const b = await body<{ list?: string; rescore?: boolean; confirm_cache?: boolean }>(request);
        if (!r.rows.length) return err(400, `seed-${r.seed} has no best.pt yet`, { reason: "no_checkpoint" });
        const source = b.list ?? "test";
        if (b.list && !lists.has(b.list)) return err(404, `no clip list ${b.list}.toml`);
        const exists = source === "test" ? r.scored : r.extra.includes(source);
        const s = summaryOf(r);
        if (exists && !b.rescore)
          return err(409, `${s.label} has ${source === "test" ? "evaluation.json" : `${source}.json`} already; scoring again replaces it`, {
            reason: "rescore",
            file: source === "test" ? `${s.path}/evaluation.json` : `${s.path}/scores/${source}.json`,
          });
        const label = source === "test" ? `Scoring ${s.label} on its test groups` : `Scoring ${s.label} on ${source}`;
        const job = state.startJob(label, source === "test" ? "run" : "evaluate", source === "test" ? `experiments/${r.experiment}.toml --evaluate-only --folds ${r.experiment} --seeds ${r.seed} --save-traces` : `--checkpoint ${s.path}/best.pt --clips ${source}.toml --out ${s.path}/scores/${source}.json`, {
          steps: 6,
          ms: 400,
          onDone: () => {
            if (source === "test") r.scored = true;
            else if (!r.extra.includes(source)) r.extra.push(source);
          },
        });
        return ok({ job: job.job });
      }),
    ),
  ];

  /** The crop routes of a Train list: every change saved at once. */
  function boxRoutes() {
    const B = `${API}/train/lists/:name/boxes`;
    const recount = (l: TrainList) => {
      const used = l.boxes.videos.filter((v) => !v.excluded);
      l.boxes = { ...l.boxes, placed: used.filter((v) => v.placed).length, total: used.length };
      l.text = listText(l);
      summarise(l);
      return ok(l.boxes);
    };
    const video = (l: TrainList, key: string) => l.boxes.videos.find((v) => v.key === key) ?? null;
    const place = (v: TrainVideoRow, cx: number, cy: number, size: number, frame: [number, number], by: "user" | "auto", score: number | null) => {
      const x = clamp(Math.round(cx - size / 2), 0, frame[0] - size);
      const y = clamp(Math.round(cy - size / 2), 0, frame[1] - size);
      v.box = [x, y, size, size];
      v.placed = true;
      v.by = by;
      v.score = score;
      v.parts = v.parts.map((p) => (p.own ? p : { ...p, box: v.box }));
    };
    const keyed = (fn: (l: TrainList, v: TrainVideoRow, request: Request) => Response | Promise<Response>) =>
      withList((l, { request, params }) => {
        const v = video(l, params.key!);
        return v ? fn(l, v, request) : err(404, `no recording ${params.key} in ${l.name}.toml`);
      });
    return [
      http.get(
        `${API}/train/lists/:name/frames/:file`,
        withList(async (l, { request, params }) => {
          const i = l.boxes.videos.findIndex((v) => `${v.key}.png` === params.file);
          if (i < 0) return err(404, "no such recording");
          const part = Number(new URL(request.url).searchParams.get("part") ?? 0);
          const p = l.boxes.videos[i]!.parts[part];
          if (!p) return err(404, `no part ${part} of ${l.boxes.videos[i]!.label}`);
          const [w, h] = l.boxes.videos[i]!.frame ?? p.frame;
          const bytes = await png(w, h, i);
          return bytes ? HttpResponse.arrayBuffer(bytes, { headers: { "Content-Type": "image/png" } }) : err(404, "no canvas");
        }),
      ),
      http.post(
        `${B}/auto`,
        withList((l) => {
          const done = l.boxes.videos.filter((v) => v.placed && v.by === "user");
          if (!done.length) return err(400, "place a box by hand first: it is what Auto looks for");
          const ref = done[0]!.box!;
          l.boxes.videos.forEach((v, i) => {
            if (!v.placed) place(v, ref[0] + ref[2] / 2 + ((i * 7) % 11) - 5, ref[1] + ref[3] / 2 + ((i * 5) % 9) - 4, l.boxes.box_size, l.boxes.frame, "auto", round(0.78 + 0.2 * hash(v.stem, 1), 2));
          });
          state.addLog("app", "info", `Auto placed crops in ${l.name}.toml`);
          return recount(l);
        }),
      ),
      http.post(
        `${B}/size`,
        withList(async (l, { request }) => {
          const b = await body<{ box_size?: number; delta?: number }>(request);
          if ((b.box_size === undefined) === (b.delta === undefined)) return err(400, "give box_size or delta");
          const size = clamp((b.box_size ?? l.boxes.box_size + b.delta!) - ((b.box_size ?? l.boxes.box_size + b.delta!) % 1), MIN_BOX, Math.min(...l.boxes.frame));
          for (const v of l.boxes.videos)
            if (v.box) {
              const [x, y, w] = v.box;
              place(v, x + w / 2, y + w / 2, size, l.boxes.frame, v.by ?? "user", v.score);
            }
          l.boxes = { ...l.boxes, box_size: size };
          return recount(l);
        }),
      ),
      http.post(
        `${B}/target`,
        withList(async (l, { request }) => {
          const b = await body<{ size?: [number, number]; divisor?: number }>(request);
          if ((b.size === undefined) === (b.divisor === undefined)) return err(400, "give size or divisor");
          const frame: [number, number] = b.size ?? [Math.floor(NATIVE[0] / b.divisor!), Math.floor(NATIVE[1] / b.divisor!)];
          if (Math.min(...frame) < MIN_BOX) return err(400, `frame ${frame.join("x")}: at least ${MIN_BOX} pixels`);
          // As `BoxState.set_target`: the crops move with the image and keep their size
          // (the network's input), cut to the frame.
          const scale = frame[0] / l.boxes.frame[0];
          const size = Math.min(l.boxes.box_size, ...frame);
          for (const v of l.boxes.videos) {
            if (v.box) {
              const [x, y, w] = v.box;
              place(v, (x + w / 2) * scale, (y + w / 2) * scale, size, frame, v.by ?? "user", v.score);
            }
            v.parts = v.parts.map((p) => ({ ...p, frame }));
          }
          l.boxes = { ...l.boxes, frame, box_size: size };
          return recount(l);
        }),
      ),
      http.put(
        `${B}/:key`,
        keyed(async (l, v, request) => {
          const b = await body<{ cx: number; cy: number }>(request);
          place(v, b.cx, b.cy, l.boxes.box_size, l.boxes.frame, "user", null);
          return recount(l);
        }),
      ),
      http.delete(
        `${B}/:key`,
        keyed((l, v) => {
          Object.assign(v, { placed: false, by: null, score: null, box: null });
          v.parts = v.parts.map((p) => ({ ...p, box: null, own: false }));
          return recount(l);
        }),
      ),
      http.post(
        `${B}/:key/exclude`,
        keyed(async (l, v, request) => {
          v.excluded = !!(await body<{ value: boolean }>(request)).value;
          return recount(l);
        }),
      ),
      http.post(
        `${B}/:key/copy-previous`,
        keyed((l, v) => {
          const i = l.boxes.videos.indexOf(v);
          const prev = l.boxes.videos.slice(0, i).reverse().find((x) => x.box);
          if (!prev) return err(400, "no crop before this one to copy");
          place(v, prev.box![0] + prev.box![2] / 2, prev.box![1] + prev.box![3] / 2, l.boxes.box_size, l.boxes.frame, "user", null);
          return recount(l);
        }),
      ),
      http.post(
        `${B}/:key/own`,
        keyed(async (l, v, request) => {
          const b = await body<{ value: boolean; part?: number }>(request);
          const part = v.parts[b.part ?? 0];
          if (!part) return err(400, `part ${b.part}: the recording has ${v.parts.length}`);
          part.own = !!b.value;
          if (!part.own) part.box = v.box;
          return recount(l);
        }),
      ),
      http.post(
        `${API}/train/lists/:name/videos/settings`,
        withList(async (l, { request }) => {
          const b = await body<{ keys: string[]; input_scale?: number; frame_rate?: number }>(request);
          if (b.input_scale === undefined && b.frame_rate === undefined) return err(400, "give input_scale or frame_rate");
          for (const key of b.keys ?? []) {
            const v = video(l, key);
            if (!v) return err(404, `no recording ${key} in ${l.name}.toml`);
            if (b.frame_rate !== undefined) Object.assign(v, { frame_rate: b.frame_rate, timestamps: null, duration: null });
            if (b.input_scale !== undefined) {
              v.input_scale = b.input_scale;
              v.frame = b.input_scale === 1 ? null : [Math.round(l.boxes.frame[0] * b.input_scale), Math.round(l.boxes.frame[1] * b.input_scale)];
            }
          }
          return recount(l);
        }),
      ),
    ];
  }
}

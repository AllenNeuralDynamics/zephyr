// The Train path's Labels step: the client's side of the server's draft (which lives on
// the server until Save). Owned by the Labels screen (components/labels/); add its state
// here, not to store.ts. Every change goes through the server, which answers with the
// list (`Labels`) or the video's `LabelAnalysis`; nothing about events is computed here.
import { create } from "zustand";
import { confirm } from "@/components/ConfirmDialog";
import {
  changedText,
  nextSelection,
  RATE_BAND,
  selectionLabel,
  stepKey,
  videos as videosText,
  walkOrder,
} from "@/components/labels/logic";
import { ApiError } from "@/lib/api";
import {
  addLabelVideos,
  addSpan as addSpanApi,
  applySuggestions as applySuggestionsApi,
  autoDetector,
  type Band,
  clearSpans as clearSpansApi,
  getLabelAnalysis,
  getLabelMetrics,
  getLabels,
  getLabelTrace,
  getLabelWork,
  getSuggestions,
  moveSpan as moveSpanApi,
  reloadLabels,
  removeLabelVideos,
  removeSpans,
  runSuggestions as runSuggestionsApi,
  saveLabels,
  setDetector,
  setMarks,
  setVideoDetector,
  type SpanKind,
  undoSpan as undoSpanApi,
} from "@/lib/api/labels";
import { refreshProject } from "@/lib/project";
import type { Detector, LabelAnalysis, LabelMetrics, Labels, LabelTrace, LabelVideo, Selection, Suggestions, Work } from "@/lib/types";
import { useApp } from "@/store";

export type LabelsTab = "editor" | "methods" | "selection";
export type LimitName = "raw" | "proc" | "rate" | "amp";
/** A y range typed per track: min and max as typed ("" follows the data). */
export type Limits = Record<LimitName, [string, string]>;

/** Bucket count of the whole-video trace the overview draws. */
export const OVERVIEW_PX = 1600;
/** Quiet time after the last parameter typed before the detector runs (ms). */
export const DETECTOR_DEBOUNCE = 250;
/** How often a bulk step's progress is read while it runs (ms). */
export const WORK_POLL = 300;

export type LabelsState = {
  /** The list the data below belong to. */
  name: string | null;
  labels: Labels | null;
  /** Why the list does not load (`no_sensor`, `invalid_list`, …). */
  failed: { detail: string; reason?: string } | null;
  /** The key of the video the Labels screen shows. */
  videoKey: string | null;
  analysis: LabelAnalysis | null;
  /** The whole video's trace at `OVERVIEW_PX` buckets (the overview, the time range). */
  overview: LabelTrace | null;
  band: [number, number];
  tab: LabelsTab;
  listTab: "events" | "spans";
  filters: { inhale: boolean; exhale: boolean; violations: boolean };
  limits: Limits;
  /** The keys in the order of the table last sorted (N / P walk it), or null. */
  sorted: string[] | null;
  /** Rows picked in the Methods and the Selection tables. */
  methodsPicked: string[];
  selectionPicked: string[];
  metrics: LabelMetrics | null;
  suggestions: Suggestions | null;
  /** The thresholds as typed (by name); empty: the default. */
  thresholds: Record<string, string>;
  /** The long step running (its words) and its progress from `/work`. */
  busy: string | null;
  work: Work | null;
  /** Bumped when the shown video's events or spans changed: the traces are read again. */
  rev: number;
  /** A span started with X or I, waiting for its end. */
  pending: { t: number; kind: SpanKind } | null;
  /** The last thing done, as the Qt page's status line says it. */
  message: string | null;
  /** The editor's detector card as typed. */
  card: { method: string; params: Record<string, string> } | null;
  /** The Methods tab's detector card as typed. */
  methodsCard: { method: string; params: Record<string, string> } | null;
};

const LIMITS: Limits = { raw: ["", ""], proc: ["", ""], rate: ["", ""], amp: ["", ""] };

export const useLabels = create<LabelsState>()(() => ({
  name: null,
  labels: null,
  failed: null,
  videoKey: null,
  analysis: null,
  overview: null,
  band: [...RATE_BAND],
  tab: "editor",
  listTab: "events",
  filters: { inhale: true, exhale: true, violations: false },
  limits: LIMITS,
  sorted: null,
  methodsPicked: [],
  selectionPicked: [],
  metrics: null,
  suggestions: null,
  thresholds: {},
  busy: null,
  work: null,
  rev: 0,
  pending: null,
  message: null,
  card: null,
  methodsCard: null,
}));

/** Where the pointer is over the traces (s from the origin), for X, I and Shift+X; null: off them. Not state: it changes on every move. */
export const pointer: { t: number | null } = { t: null };

const set = useLabels.setState;
const get = useLabels.getState;

/** The band as the routes take it. */
export const bandQuery = (band = get().band): Band => ({ band_lo: band[0], band_hi: band[1] });

function problem(e: unknown, fallback: string): string {
  return e instanceof ApiError ? e.detail : fallback;
}

/** Say what went wrong in the status bar (in `poor`). */
function fail(e: unknown, fallback: string) {
  if (e instanceof DOMException && e.name === "AbortError") return;
  useApp.getState().setNotice(problem(e, fallback));
}

function say(message: string) {
  useApp.getState().setNotice(null);
  set({ message });
}

export function currentVideo(s: LabelsState = get()): LabelVideo | null {
  return s.labels?.videos.find((v) => v.key === s.videoKey) ?? null;
}

/** The order N / P and < / > walk: the sorted table's, else the list's. */
export function order(s: LabelsState = get()): string[] {
  return walkOrder(s.labels?.videos ?? [], s.sorted);
}

// ---- loading --------------------------------------------------------------------------

let loadSeq = 0;
let analysisSeq = 0;
let overviewSeq = 0;

/** Read the list's draft (again), keep the video shown when it is still there. */
export async function loadLabels(name: string): Promise<void> {
  const n = ++loadSeq;
  if (get().name !== name)
    set({ name, labels: null, failed: null, analysis: null, overview: null, videoKey: null, sorted: null, metrics: null, suggestions: null, methodsPicked: [], selectionPicked: [], message: null, pending: null, card: null, methodsCard: null });
  try {
    const labels = await getLabels(name);
    if (n !== loadSeq) return;
    takeLabels(labels);
    const key = get().videoKey;
    const still = key && labels.videos.some((v) => v.key === key);
    await openVideo(still ? key : (labels.videos[0]?.key ?? null), { force: true });
  } catch (e) {
    if (n !== loadSeq) return;
    set({ failed: { detail: problem(e, "Could not read the labels"), reason: e instanceof ApiError ? e.reason : undefined } });
  }
}

/** The list as the server answered; the shown video's row patched into the analysis. */
function takeLabels(labels: Labels) {
  set((s) => {
    const row = labels.videos.find((v) => v.key === s.videoKey);
    const analysis =
      s.analysis && row
        ? { ...s.analysis, selection: row.selection, reviewed: row.reviewed, dirty: row.dirty, modified: labels.modified }
        : s.analysis;
    return { labels, analysis, failed: null };
  });
}

/** The analysis as the server answered; the video's row in the list patched to match. */
function takeAnalysis(a: LabelAnalysis, bump = true) {
  set((s) => {
    if (a.key !== s.videoKey) return {};
    const labels = s.labels && {
      ...s.labels,
      modified: a.modified,
      videos: s.labels.videos.map((v) =>
        v.key === a.key
          ? {
              ...v,
              method: a.detector.method,
              custom: a.detector.custom,
              changed: a.detector.changed,
              selection: a.selection,
              reviewed: a.reviewed,
              dirty: a.dirty,
              spans: { exclude: a.spans.exclude.length, include: a.spans.include.length },
            }
          : v,
      ),
    };
    return { analysis: a, labels, rev: bump ? s.rev + 1 : s.rev };
  });
}

/** Show a video: its analysis and its whole trace; the detector card follows it. */
export async function openVideo(key: string | null, { force = false } = {}): Promise<void> {
  const s = get();
  if (!force && key === s.videoKey) return;
  set({ videoKey: key, pending: null, ...(key !== s.videoKey ? { analysis: null, overview: null, card: null } : {}) });
  if (!key || !s.name) return;
  await Promise.all([loadAnalysis(), loadOverview()]);
}

export async function loadAnalysis(): Promise<void> {
  const { name, videoKey, band } = get();
  if (!name || !videoKey) return;
  const n = ++analysisSeq;
  try {
    const a = await getLabelAnalysis(name, videoKey, bandQuery(band));
    if (n !== analysisSeq) return;
    takeAnalysis(a, false);
    if (!get().card) syncCard();
  } catch (e) {
    if (n === analysisSeq) fail(e, "Could not read the video's events");
  }
}

export async function loadOverview(): Promise<void> {
  const { name, videoKey, band } = get();
  if (!name || !videoKey) return;
  const n = ++overviewSeq;
  try {
    const o = await getLabelTrace(name, videoKey, { px: OVERVIEW_PX, ...bandQuery(band) });
    if (n !== overviewSeq || o.key !== get().videoKey) return;
    set({ overview: o });
  } catch (e) {
    if (n === overviewSeq) fail(e, "Could not read the video's trace");
  }
}

/** The detector card shows the video's detector as it is now. */
export function syncCard() {
  const a = get().analysis;
  if (!a) return;
  set({ card: { method: a.detector.method, params: Object.fromEntries(Object.entries(a.detector.params).map(([k, v]) => [k, String(v)])) } });
}

// ---- the band -------------------------------------------------------------------------

let bandTimer: ReturnType<typeof setTimeout> | undefined;
let bandBusy = false;
let bandAgain = false;

/**
 * A new rate band: the analysis and the traces follow it, one request at a time (the
 * last band wins), so dragging an edge never sends one per mouse move.
 */
export function setBand(lo: number, hi: number, { now = false } = {}) {
  const band: [number, number] = [Math.min(lo, hi), Math.max(lo, hi)];
  set({ band });
  if (bandTimer !== undefined) clearTimeout(bandTimer);
  bandTimer = setTimeout(runBand, now ? 0 : 60);
}

async function runBand() {
  bandTimer = undefined;
  if (bandBusy) {
    bandAgain = true;
    return;
  }
  bandBusy = true;
  try {
    await Promise.all([loadAnalysis(), loadOverview()]);
    set((s) => ({ rev: s.rev + 1, metrics: null }));
    if (get().tab === "methods") void loadMetrics();
  } finally {
    bandBusy = false;
    if (bandAgain) {
      bandAgain = false;
      void runBand();
    }
  }
}

export const resetBand = () => setBand(RATE_BAND[0], RATE_BAND[1], { now: true });

// ---- bulk steps with progress ---------------------------------------------------------

/** Run a long step with its progress read from `/work` while it runs. */
async function withWork<T>(text: string, run: () => Promise<T>): Promise<T> {
  const name = get().name;
  set({ busy: text, work: null });
  let live = true;
  const poll = async () => {
    while (live && name) {
      await new Promise((r) => setTimeout(r, WORK_POLL));
      if (!live) break;
      try {
        const w = await getLabelWork(name);
        if (live) set({ work: w });
      } catch {
        // the step's own answer says what went wrong
      }
    }
  };
  void poll();
  try {
    return await run();
  } finally {
    live = false;
    set({ busy: null, work: null });
  }
}

/** After a change to many videos: the list, the shown video and the open table read again. */
async function afterBulk(labels: Labels) {
  takeLabels(labels);
  set((s) => ({ metrics: null, suggestions: s.suggestions }));
  await Promise.all([loadAnalysis(), loadOverview()]);
  set((s) => ({ rev: s.rev + 1 }));
  syncCard();
  refreshTab();
}

/** Read the open tab's table again (the Methods metrics, the Selection suggestions' marks). */
export function refreshTab() {
  const tab = get().tab;
  if (tab === "methods") void loadMetrics();
  else if (tab === "selection" && get().suggestions) void loadSuggestions({ run: false });
}

// ---- marks ----------------------------------------------------------------------------

/** The videos a command acts on: the open table's picked rows, else the video shown. */
export function targets(s: LabelsState = get()): string[] {
  if (s.tab === "methods") return s.methodsPicked;
  if (s.tab === "selection") return s.selectionPicked;
  return s.videoKey ? [s.videoKey] : [];
}

export async function mark(keys: string[], selection: Selection): Promise<void> {
  const name = get().name;
  if (!name) return;
  if (!keys.length) return say("no videos selected");
  try {
    takeLabels(await setMarks(name, { keys, selection }));
    say(`${videosText(keys.length)} marked ${selectionLabel(selection)}; save to keep it`);
    refreshTab();
  } catch (e) {
    fail(e, "Could not mark the videos");
  }
}

export async function review(keys: string[], reviewed: boolean): Promise<void> {
  const name = get().name;
  if (!name) return;
  if (!keys.length) return say("no videos selected");
  try {
    takeLabels(await setMarks(name, { keys, reviewed }));
    say(`${videosText(keys.length)} ${reviewed ? "reviewed" : "not reviewed"}; save to keep it`);
    refreshTab();
  } catch (e) {
    fail(e, "Could not mark the videos");
  }
}

const rowOf = (key: string) => get().labels?.videos.find((v) => v.key === key);

/** Ctrl+E: the targets all to the mark after the first one's. */
export function cycleMark() {
  const keys = targets();
  const first = keys[0] && rowOf(keys[0]);
  if (first) void mark(keys, nextSelection(first.selection));
}

/** Ctrl+R: the targets all to the opposite of the first one's reviewed. */
export function toggleReviewed() {
  const keys = targets();
  const first = keys[0] && rowOf(keys[0]);
  if (first) void review(keys, !first.reviewed);
}

// ---- the detector ---------------------------------------------------------------------

let detectorTimer: ReturnType<typeof setTimeout> | undefined;
let detectorBusy = false;
let detectorNext: { key: string; detector: Detector } | null = null;
/** How long the last recompute took on the server (ms), as `took_ms` says. */
export const detectorStats = { requests: 0, tookMs: null as number | null };

/** Run the detector on the shown video at once (Apply to this clip, Ctrl+Return). */
export function applyToClip(detector: Detector) {
  const key = get().videoKey;
  if (!key) return;
  if (detectorTimer !== undefined) clearTimeout(detectorTimer);
  detectorTimer = undefined;
  queueDetector({ key, detector });
}

/** A parameter changed: run the detector once typing has paused (live). */
export function applyLive(detector: Detector) {
  const key = get().videoKey;
  if (!key) return;
  if (detectorTimer !== undefined) clearTimeout(detectorTimer);
  detectorTimer = setTimeout(() => {
    detectorTimer = undefined;
    queueDetector({ key, detector });
  }, DETECTOR_DEBOUNCE);
}

/** One recompute at a time; the newest waiting one runs next, the ones between are dropped. */
function queueDetector(job: { key: string; detector: Detector }) {
  if (detectorBusy) {
    detectorNext = job;
    return;
  }
  void runDetector(job);
}

async function runDetector({ key, detector }: { key: string; detector: Detector }) {
  const { name, overview } = get();
  if (!name) return;
  detectorBusy = true;
  const filters = (d: Detector | undefined) => (d ? `${d.method}|${d.params.highpass_hz}|${d.params.lowpass_hz}` : "");
  const before = filters(get().analysis?.detector);
  try {
    detectorStats.requests += 1;
    const a = await setVideoDetector(name, key, detector, bandQuery());
    detectorStats.tookMs = a.took_ms ?? null;
    if (a.key === get().videoKey) {
      takeAnalysis(a);
      // The processed trace changes with the filters: the overview is read again then.
      if (!overview || filters(a.detector) !== before) void loadOverview();
      say(`${detector.method} on this video (${a.took_ms ?? "?"} ms); save to keep it`);
      set({ metrics: null });
      refreshTab();
    }
  } catch (e) {
    fail(e, "The detector did not run");
  } finally {
    detectorBusy = false;
    const next = detectorNext;
    detectorNext = null;
    if (next) void runDetector(next);
  }
}

/** Apply to the picked videos (Methods), or to every video in use. */
export async function applyMany(detector: Detector, scope: { keys: string[] } | { all: true }): Promise<void> {
  const name = get().name;
  if (!name) return;
  if ("keys" in scope && !scope.keys.length) return say("no videos selected");
  const count = "keys" in scope ? scope.keys.length : (get().labels?.videos.filter((v) => v.selection !== "exclude").length ?? 0);
  try {
    const labels = await withWork(`Applying ${detector.method} to ${videosText(count)}`, () => setDetector(name, { ...detector, ...scope }));
    await afterBulk(labels);
    say(`${detector.method} given to ${videosText(count)}; save to keep it`);
  } catch (e) {
    fail(e, "The detector did not run");
  }
}

/** Auto: the default detector for every video, as the list's `[events]` (written on Save). */
export async function auto(): Promise<void> {
  const name = get().name;
  const n = get().labels?.videos.length ?? 0;
  if (!name) return;
  try {
    const labels = await withWork(`Giving ${videosText(n)} the default detector`, () => autoDetector(name));
    await afterBulk(labels);
    say(`every video has ${labels.default_detector.method}; Save writes it as the list's`);
  } catch (e) {
    fail(e, "Auto did not run");
  }
}

// ---- spans ----------------------------------------------------------------------------

async function spanChange(run: (name: string, key: string) => Promise<LabelAnalysis>, done: string): Promise<boolean> {
  const { name, videoKey } = get();
  if (!name || !videoKey) return false;
  try {
    takeAnalysis(await run(name, videoKey));
    say(done);
    set({ metrics: null });
    refreshTab();
    return true;
  } catch (e) {
    fail(e, "The span did not change");
    // The span drawn where it was dropped goes back.
    set((s) => ({ rev: s.rev + 1 }));
    return false;
  }
}

export const addSpan = (kind: SpanKind, start: number, end: number) =>
  spanChange((n, k) => addSpanApi(n, k, { kind, start: Math.min(start, end), end: Math.max(start, end) }, bandQuery()), `${kind} span added; save to keep it`);

export const moveSpan = (kind: SpanKind, index: number, start: number, end: number) =>
  spanChange((n, k) => moveSpanApi(n, k, kind, index, Math.min(start, end), Math.max(start, end), bandQuery()), `${kind} span changed; save to keep it`);

/** Delete the span at a time (Shift+X, right-click). */
export const removeSpanAt = (at: number) => spanChange((n, k) => removeSpans(n, k, { at }, bandQuery()), "span deleted; save to keep it");

export const removeSpanRows = (spans: { kind: SpanKind; index: number }[]) =>
  spans.length ? spanChange((n, k) => removeSpans(n, k, { spans }, bandQuery()), `${spans.length} span(s) deleted; save to keep it`) : Promise.resolve(false);

export const undoSpan = () => spanChange((n, k) => undoSpanApi(n, k, bandQuery()), "span change undone");

/** X / I: start a span at the pointer, or end the one started. */
export function markSpan(kind: SpanKind) {
  const t = pointer.t;
  if (t === null) return say("point at a plot first");
  const p = get().pending;
  if (!p) {
    set({ pending: { t, kind } });
    return say(`${kind} span started: ${kind === "exclude" ? "X" : "I"} again to end it`);
  }
  set({ pending: null });
  if (Math.abs(t - p.t) > 1e-3) void addSpan(p.kind, p.t, t);
}

/** Add a span over the middle half of the view (then its start and end are typed). */
export function addSpanHere(kind: SpanKind, view: { t0: number; t1: number }) {
  const w = view.t1 - view.t0;
  void addSpan(kind, view.t0 + w / 4, view.t1 - w / 4);
}

/** Clear every span of the picked videos, or of every unreviewed one, after asking. */
export async function clearSpans(scope: "picked" | "unreviewed"): Promise<void> {
  const s = get();
  if (!s.name || !s.labels) return;
  const keys = scope === "picked" ? targets(s) : s.labels.videos.filter((v) => !v.reviewed).map((v) => v.key);
  if (!keys.length) return say(scope === "picked" ? "no videos selected" : "every video is reviewed");
  const choice = await confirm({
    title: `Remove every span of ${keys.length} ${scope === "picked" ? "selected" : "unreviewed"} video${keys.length === 1 ? "" : "s"}?`,
    detail: "In this draft only until you save; Ctrl+Z in the Editor brings a video's back.",
    confirmLabel: "Remove spans",
    danger: true,
  });
  if (choice !== "confirm") return;
  try {
    const out = await clearSpansApi(s.name, scope === "picked" ? { keys } : { unreviewed: true });
    await afterBulk(out);
    say(`spans removed from ${videosText(out.cleared)}; save to keep it`);
  } catch (e) {
    fail(e, "The spans were not cleared");
  }
}

// ---- Methods and Selection ----------------------------------------------------------

let metricsSeq = 0;

export async function loadMetrics(): Promise<void> {
  const name = get().name;
  if (!name) return;
  const n = ++metricsSeq;
  try {
    const m = await withWork("Computing metrics for every video", () => getLabelMetrics(name, bandQuery()));
    if (n === metricsSeq) set({ metrics: m });
  } catch (e) {
    if (n === metricsSeq) fail(e, "Could not compute the metrics");
  }
}

/** The thresholds typed, as numbers (the empty ones left to their defaults); null when one is not a number. */
export function thresholdValues(s: LabelsState = get()): Record<string, number> | null {
  const out: Record<string, number> = {};
  for (const [k, text] of Object.entries(s.thresholds)) {
    if (!text.trim()) continue;
    const x = Number(text);
    if (!Number.isFinite(x)) return null;
    out[k] = x;
  }
  return out;
}

/** The last suggestions; with `run`, run them when there are none (as the Qt page does on opening). */
export async function loadSuggestions({ run = true } = {}): Promise<void> {
  const name = get().name;
  if (!name) return;
  try {
    set({ suggestions: await getSuggestions(name) });
  } catch (e) {
    if (e instanceof ApiError && e.reason === "no_suggestions") {
      set({ suggestions: null });
      if (run) await runSuggestions();
    } else fail(e, "Could not read the suggestions");
  }
}

export async function runSuggestions(): Promise<void> {
  const name = get().name;
  if (!name) return;
  const thresholds = thresholdValues();
  if (!thresholds) return void useApp.getState().setNotice("bad threshold: give numbers");
  try {
    const s = await withWork("Scoring every video in rolling windows", () => runSuggestionsApi(name, thresholds));
    set({ suggestions: s });
    say(`suggested include ${s.include}, exclude ${s.exclude}`);
  } catch (e) {
    fail(e, "The suggestions did not run");
  }
}

export async function applySuggestions(): Promise<void> {
  const name = get().name;
  if (!name) return;
  if (!get().suggestions) return say("run the suggestions first");
  try {
    const out = await applySuggestionsApi(name);
    await afterBulk(out);
    await loadSuggestions({ run: false });
    say(`${videosText(out.changed)} unreviewed updated; save to keep them`);
  } catch (e) {
    fail(e, "The suggestions were not applied");
  }
}

// ---- videos ---------------------------------------------------------------------------

export async function addVideos(paths: string[]): Promise<void> {
  const name = get().name;
  if (!name || !paths.length) return;
  try {
    const out = await addLabelVideos(name, paths);
    await afterBulk(out);
    say(`added ${videosText(out.added_now)}; save to keep them`);
  } catch (e) {
    fail(e, "The videos were not added");
  }
}

/** Del: remove the picked videos (Methods) or the one shown, after asking. */
export async function removeVideos(): Promise<void> {
  const s = get();
  if (!s.name || !s.labels) return;
  const keys = s.tab === "editor" ? (s.videoKey ? [s.videoKey] : []) : targets(s);
  if (!keys.length) return;
  const names = s.labels.videos.filter((v) => keys.includes(v.key)).map((v) => v.name);
  const choice = await confirm({
    title: `Remove ${videosText(keys.length)} from the clip list?`,
    detail: names.slice(0, 8).join(", ") + (names.length > 8 ? ", …" : ""),
    confirmLabel: "Remove",
    danger: true,
  });
  if (choice !== "confirm") return;
  try {
    const labels = await removeLabelVideos(s.name, keys);
    set({ methodsPicked: [], selectionPicked: [], suggestions: null, sorted: null });
    takeLabels(labels);
    if (!labels.videos.some((v) => v.key === get().videoKey)) await openVideo(labels.videos[0]?.key ?? null);
    refreshTab();
    say(`removed ${videosText(keys.length)}; save to keep it`);
  } catch (e) {
    fail(e, "The videos were not removed");
  }
}

// ---- save -----------------------------------------------------------------------------

/** Save into the clip list; when it changed on disk since read, ask before writing over it. */
export async function save(overwrite = false): Promise<boolean> {
  const name = get().name;
  if (!name) return false;
  try {
    const out = await saveLabels(name, overwrite);
    takeLabels(out);
    set((s) => ({ analysis: s.analysis && { ...s.analysis, dirty: false, can_undo: false, modified: out.modified } }));
    say(`saved ${out.saved} clip detector setting(s) to ${out.path}`);
    void refreshProject();
    return true;
  } catch (e) {
    if (e instanceof ApiError && e.reason === "list_changed" && !overwrite) {
      const choice = await confirm({
        title: `${name}.toml changed on disk since it was read`,
        detail: "Saving writes the marks, spans and detectors over that change.",
        confirmLabel: "Save over it",
        alternativeLabel: "Discard my changes",
      });
      if (choice === "confirm") return save(true);
      if (choice === "alternative") await discard(false);
      return false;
    }
    fail(e, "Could not save");
    return false;
  }
}

/** Drop the unsaved changes (after asking, unless `ask` is false): the list as saved. */
export async function discard(ask = true): Promise<void> {
  const name = get().name;
  if (!name) return;
  if (ask) {
    const choice = await confirm({ title: "Drop the unsaved changes?", detail: "The marks, spans and detectors go back to the saved list.", confirmLabel: "Drop changes", danger: true });
    if (choice !== "confirm") return;
  }
  try {
    const labels = await reloadLabels(name);
    takeLabels(labels);
    set({ metrics: null, suggestions: null });
    await openVideo(labels.videos.some((v) => v.key === get().videoKey) ? get().videoKey : (labels.videos[0]?.key ?? null), { force: true });
    set((s) => ({ rev: s.rev + 1 }));
    syncCard();
    say("the saved list is shown again");
  } catch (e) {
    fail(e, "Could not read the list again");
  }
}

// ---- navigation -----------------------------------------------------------------------

export function step(d: number) {
  const next = stepKey(order(), get().videoKey, d);
  if (next) void openVideo(next);
}

/** Open a video from a table's row (double-click): the Editor shows it. */
export function openInEditor(key: string) {
  set({ tab: "editor" });
  void openVideo(key);
}

export function setTab(tab: LabelsTab) {
  if (get().tab === tab) return;
  set({ tab });
  if (tab === "methods") {
    if (get().methodsPicked.length === 0 && get().videoKey) set({ methodsPicked: [get().videoKey!] });
    void loadMetrics();
  } else if (tab === "selection") void loadSuggestions();
}

/** The status-bar words for the shown video, as the Qt page's status line. */
export function statusText(s: LabelsState = get()): string {
  const v = currentVideo(s);
  const a = s.analysis;
  if (!v || !a) return "";
  const note = v.selection === "include" ? "  video included" : v.selection === "exclude" ? "  video excluded" : "";
  const changed = changedText(v.changed);
  return `${v.name}  ${v.method}${changed ? ` ${changed}` : ""}  ${a.spans.exclude.length} excluded, ${a.spans.include.length} included span(s)${note}  ${s.labels?.modified ? "unsaved" : "saved"}`;
}

// ---- the unsaved-changes guard ----------------------------------------------------------

/**
 * Leaving the Labels step (or switching list there) with unsaved changes asks first:
 * Split and Train read the saved list. The draft stays on the server either way, so
 * "Keep unsaved" loses nothing; "Stay" goes back.
 */
async function askToSave(back: () => void) {
  const s = get();
  if (!s.labels?.modified || !s.name) return;
  const choice = await confirm({
    title: `Save the labels of ${s.name}.toml first?`,
    detail: "Split and Train read the saved list; unsaved marks, spans and detectors stay in this draft until you save.",
    confirmLabel: "Save",
    alternativeLabel: "Keep unsaved",
    cancelLabel: "Stay",
  });
  if (choice === "confirm") await save();
  else if (choice === null) back();
}

useApp.subscribe((s, prev) => {
  // Only within the same project: once it is closed there is nothing to save into.
  if (prev.screen === "labels" && s.screen !== "labels" && s.project && s.project === prev.project)
    void askToSave(() => useApp.getState().go("labels"));
});

if (typeof window !== "undefined") {
  window.addEventListener("beforeunload", (e) => {
    if (!get().labels?.modified) return;
    e.preventDefault();
    e.returnValue = ""; // older browsers need it set to ask
  });
}

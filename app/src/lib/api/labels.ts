// The Train path's Labels step (`/api/train/lists/{name}/labels`, server `app/labels.py`).
// The draft lives on the server until Save; every route but `trace` answers with `Labels`
// or `LabelAnalysis`, so the client never computes events. Times are seconds from the
// clip's first sensor sample. Save's `409 list_changed` is repeated with `overwrite`. The
// routes that answer with a `LabelAnalysis` take the rate band (`band_lo`, `band_hi`).
import { enc, request } from "../api";
import type {
  Detector,
  LabelAnalysis,
  LabelMetrics,
  LabelTrace,
  Labels,
  LabelsAdded,
  LabelsChanged,
  LabelsCleared,
  LabelsSaved,
  Selection,
  Suggestions,
  Work,
} from "../types";

/** The rate band in Hz; absent: the server's (2, 15), which "Reset band" goes back to. */
export type Band = { band_lo?: number; band_hi?: number };
export type SpanKind = "exclude" | "include";

const labelsPath = (name: string) => `/train/lists/${enc(name)}/labels`;
const videoPath = (name: string, key: string) => `${labelsPath(name)}/videos/${enc(key)}`;

/** `400 no_sensor` for a list without a sensor, `400 invalid_list` when it does not load. */
export const getLabels = (name: string) => request<Labels>("GET", labelsPath(name));

/** A bulk step's progress, polled while one runs; null when none. */
export const getLabelWork = (name: string) => request<Work | null>("GET", `${labelsPath(name)}/work`);

export const getLabelTrace = (
  name: string,
  key: string,
  span: { t0?: number; t1?: number; px?: number } & Band = {},
  signal?: AbortSignal,
) => request<LabelTrace>("GET", `${videoPath(name, key)}/trace`, { query: span, signal });

export const getLabelAnalysis = (name: string, key: string, band: Band = {}, signal?: AbortSignal) =>
  request<LabelAnalysis>("GET", `${videoPath(name, key)}/analysis`, { query: band, signal });

/** Apply to this clip: the analysis with `took_ms`; `400 bad_params`. */
export const setVideoDetector = (name: string, key: string, detector: Detector, band: Band = {}) =>
  request<LabelAnalysis>("PUT", `${videoPath(name, key)}/detector`, { body: detector, query: band });

/** Apply to the selected clips (`keys`) or to all. */
export const setDetector = (name: string, body: Detector & ({ keys: string[] } | { all: true })) =>
  request<Labels>("POST", `${labelsPath(name)}/detector`, { body });

/** Auto: the default detector for all; `[events]` is written on Save. */
export const autoDetector = (name: string) => request<Labels>("POST", `${labelsPath(name)}/auto`);

/** Include / exclude / unset and reviewed; all excluded: `400`. */
export const setMarks = (name: string, body: { keys: string[]; selection?: Selection; reviewed?: boolean }) =>
  request<Labels>("POST", `${labelsPath(name)}/marks`, { body });

export const addSpan = (name: string, key: string, span: { kind?: SpanKind; start: number; end: number }, band: Band = {}) =>
  request<LabelAnalysis>("POST", `${videoPath(name, key)}/spans`, { body: span, query: band });

export const moveSpan = (
  name: string,
  key: string,
  kind: SpanKind,
  index: number,
  start: number,
  end: number,
  band: Band = {},
) => request<LabelAnalysis>("PUT", `${videoPath(name, key)}/spans/${kind}/${index}`, { body: { start, end }, query: band });

/** Remove the span at a time, or the spans chosen. */
export const removeSpans = (
  name: string,
  key: string,
  body: { at: number; kind?: SpanKind } | { spans: { kind: SpanKind; index: number }[] },
  band: Band = {},
) => request<LabelAnalysis>("POST", `${videoPath(name, key)}/spans/remove`, { body, query: band });

export const undoSpan = (name: string, key: string, band: Band = {}) =>
  request<LabelAnalysis>("POST", `${videoPath(name, key)}/spans/undo`, { query: band });

/** Clear the spans of the clips chosen, or of every unreviewed one (ask first: in memory, unsaved). */
export const clearSpans = (name: string, body: { keys: string[] } | { unreviewed: true }) =>
  request<LabelsCleared>("POST", `${labelsPath(name)}/spans/clear`, { body });

/** The Methods table: each video's numbers for the band, and their mean over the videos in use. */
export const getLabelMetrics = (name: string, band: Band = {}) =>
  request<LabelMetrics>("GET", `${labelsPath(name)}/metrics`, { query: band });

/** Run the suggestions (the thresholds left out take their defaults). */
export const runSuggestions = (name: string, thresholds: Record<string, number> = {}) =>
  request<Suggestions>("POST", `${labelsPath(name)}/suggestions`, { body: { thresholds } });

/** The last suggestions; `404 no_suggestions` before any (or after the videos changed). */
export const getSuggestions = (name: string) => request<Suggestions>("GET", `${labelsPath(name)}/suggestions`);

/** Apply the suggestions to the unreviewed clips; every clip out: `400`. */
export const applySuggestions = (name: string) =>
  request<LabelsChanged>("POST", `${labelsPath(name)}/suggestions/apply`);

export const addLabelVideos = (name: string, paths: string[]) =>
  request<LabelsAdded>("POST", `${labelsPath(name)}/videos`, { body: { paths } });

export const removeLabelVideos = (name: string, keys: string[]) =>
  request<Labels>("POST", `${labelsPath(name)}/videos/remove`, { body: { keys } });

/** Save into the list (comments kept); `409 list_changed` when it changed on disk (then `overwrite`). */
export const saveLabels = (name: string, overwrite?: boolean) =>
  request<LabelsSaved>("POST", `${labelsPath(name)}/save`, { body: overwrite ? { overwrite } : {} });

/** Drop the unsaved changes. */
export const reloadLabels = (name: string) => request<Labels>("POST", `${labelsPath(name)}/reload`);

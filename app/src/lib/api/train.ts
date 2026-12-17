// The Train path's Split, Train and Results steps (`/api/train`, server `app/train.py`).
// Asks are `409`s with a `reason` and the numbers they carry (types.ts' `…Ask`); the
// caller asks the user, then repeats the call with the confirming field: `replace`
// (experiment_exists, from the text editor only), `confirm_no_validation`
// (no_validation), `overwrite` (experiment_changed),
// `restart` (runs_exist), `rescore` (rescore), `confirm_cache` (cache_space).
import { apiUrl, enc, request } from "../api";
import type {
  CacheNeed,
  ExperimentSaved,
  ExperimentSummary,
  ExperimentText,
  History,
  JobStarted,
  RunScores,
  RunStarted,
  RunSummary,
  ScoredTrace,
  Snippets,
  Split,
} from "../types";

/** Auto split of the list's sessions (train / validation / test percentages); nothing written. */
export const autoSplit = (body: { list: string; shares?: [number, number, number]; draw?: number }) =>
  request<Split>("POST", "/train/split", { body });

export const getExperiments = () => request<ExperimentSummary[]>("GET", "/train/experiments");

const experimentPath = (name: string) => `/train/experiments/${enc(name)}`;

export type NewExperiment = {
  name: string;
  list: string;
  train: string[];
  val?: string[];
  /** One group "test", or groups by name. */
  test: string[] | Record<string, string[]>;
  seeds?: number[];
  epochs?: number;
  steps_per_epoch?: number;
  device?: string;
  amp?: string;
  num_workers?: number;
  /** Write it without validation sessions: no calibration (answers `409 no_validation` until set). */
  confirm_no_validation?: boolean;
};
/**
 * Write experiment: `409 experiment_exists` (choose another name), `409 no_validation`
 * (`confirm_no_validation`), `400 invalid_experiment`.
 */
export const createExperiment = (body: NewExperiment) =>
  request<ExperimentSummary>("POST", "/train/experiments", { body });

export const readExperiment = (name: string) => request<ExperimentText>("GET", `${experimentPath(name)}/text`);

/** What preprocessing the experiment's lists would add to its cache; nothing written. */
export const getCacheNeed = (name: string) => request<CacheNeed>("GET", `${experimentPath(name)}/cache`);

type SaveExperiment = { text: string; version: string | null; overwrite?: boolean; replace?: boolean };
/**
 * Save the experiment's text (`version: null` makes a new one). In this order:
 * `400 invalid_experiment`, `409 experiment_changed` (`overwrite`), `409 experiment_exists`
 * with `runs` (`replace`, only when the user says so).
 */
export const saveExperiment = (name: string, body: SaveExperiment) =>
  request<ExperimentSaved>("PUT", `${experimentPath(name)}/text`, { body });

/** Fill the feature cache: a job; `409 cache_space` until `confirm_cache`. */
export const preprocess = (body: ({ experiment: string } | { list: string }) & { confirm_cache?: boolean }) =>
  request<JobStarted>("POST", "/train/preprocess", { body });

export type StartRun = {
  experiment: string;
  mode: "smoke" | "run" | "resume";
  /** Live validation snippets; null for none (absent: 4 clips of 20 s). */
  snippets?: { clips: number; seconds: number } | null;
  device?: string;
  amp?: string;
  restart?: boolean;
  rescore?: boolean;
  confirm_cache?: boolean;
};
/** Smoke run / Run / Resume. Asks: `runs_exist` (`restart`), `rescore`, `cache_space`; `400 runs_outside`. */
export const startRun = (body: StartRun) => request<RunStarted>("POST", "/train/runs", { body });

/** The last 50 snippets a run printed; live as `snippets` on the job's events (`jobEvents`). */
export const getSnippets = (jobId: string) => request<Snippets>("GET", `/jobs/${enc(jobId)}/snippets`);

/** Real runs first; queued runs of jobs started here included. */
export const getRuns = (experiment?: string) => request<RunSummary[]>("GET", "/train/runs", { query: { experiment } });

const runPath = (id: string) => `/train/runs/${enc(id)}`;

/** A run folder's id: its path (forward slashes), URL-safe base64 of its UTF-8, no padding. */
export function runIdOf(path: string): string {
  const bytes = new TextEncoder().encode(path.replace(/\\/g, "/").replace(/\/+$/, ""));
  let binary = "";
  for (const b of bytes) binary += String.fromCharCode(b);
  return btoa(binary).replace(/=+$/, "").replace(/\+/g, "-").replace(/\//g, "_");
}

export const getRun = (id: string) => request<RunSummary>("GET", runPath(id));

export const getHistory = (id: string, after = 0) => request<History>("GET", `${runPath(id)}/history`, { query: { after } });

/**
 * Follow `GET /train/runs/{id}/events`: new history rows and the run's status when it
 * changes. It never ends by itself; *error* is called once when it drops. Returns a
 * function that stops following.
 */
export function runEvents(
  id: string,
  on: { history?: (h: History) => void; status?: (s: Omit<RunSummary, "modified">) => void; error?: () => void },
  after = 0,
): () => void {
  const source = new EventSource(apiUrl(`${runPath(id)}/events`, { after }));
  let stopped = false;
  const parse = (e: Event) => JSON.parse((e as MessageEvent<string>).data) as unknown;
  source.addEventListener("history", (e) => on.history?.(parse(e) as History));
  source.addEventListener("status", (e) => on.status?.(parse(e) as Omit<RunSummary, "modified">));
  source.onerror = () => {
    source.close();
    if (!stopped) on.error?.();
    stopped = true;
  };
  return () => {
    stopped = true;
    source.close();
  };
}

/** `test` or a list's stem; `404` when not scored. */
export const getScores = (id: string, source: string) =>
  request<RunScores>("GET", `${runPath(id)}/scores/${enc(source)}`);

/** A test clip's saved trace against its sensor; `404` without. */
export const getScoredTrace = (id: string, clip: string, span: { px?: number; t0?: number; t1?: number } = {}) =>
  request<ScoredTrace>("GET", `${runPath(id)}/trace`, { query: { clip, ...span } });

export type Evaluate = { list?: string; rescore?: boolean; confirm_cache?: boolean; device?: string };
/** Score its test groups (no `list`) or another list: a job. Asks `rescore` (with `file`), `cache_space`. */
export const evaluateRun = (id: string, body: Evaluate = {}) =>
  request<JobStarted>("POST", `${runPath(id)}/evaluate`, { body });

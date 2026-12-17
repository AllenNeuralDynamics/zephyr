// One typed function per route of the API contract (lib/types.ts). The Train path's
// routes are in lib/api/lists.ts, labels.ts and train.ts, on this file's `request`.
import type { Clock, CopyMade, CopyPlan, Fragments, Outputs, Outside, Snippet, RecordingFiles } from "./types";
import type {
  ApiErrorBody,
  Job,
  JobStarted,
  ListSaved,
  ListText,
  Listing,
  LogChunk,
  LogEntry,
  LogPage,
  MeasureSet,
  Preview,
  ProjectInfo,
  Quality,
  Session,
  TourSettings,
  Trace,
  VideoRow,
  Windows,
} from "./types";

const TOKEN_KEY = "zephyr.token";
let token: string | null | undefined;

/** Read `?token=` once, keep it in sessionStorage and strip it from the address bar. */
export function initToken(): string | null {
  const url = new URL(window.location.href);
  const given = url.searchParams.get("token");
  if (given) {
    sessionStorage.setItem(TOKEN_KEY, given);
    url.searchParams.delete("token");
    window.history.replaceState(window.history.state, "", url.pathname + url.search + url.hash);
  }
  token = sessionStorage.getItem(TOKEN_KEY);
  return token;
}

function getToken(): string | null {
  if (token === undefined) initToken();
  return token ?? null;
}

/** For tests and the mock: set (or clear) the token directly. */
export function setToken(value: string | null): void {
  token = value;
  if (value === null) sessionStorage.removeItem(TOKEN_KEY);
  else sessionStorage.setItem(TOKEN_KEY, value);
}

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;
  readonly reason: string | undefined;
  readonly body: ApiErrorBody;

  constructor(status: number, body: ApiErrorBody) {
    super(body.detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = body.detail;
    this.reason = body.reason;
    this.body = body;
  }
}

/** The server's message of a refused request (an `ApiError`'s `detail`), else *fallback*. */
export function errorText(e: unknown, fallback: string): string {
  return e instanceof ApiError ? e.detail : fallback;
}

type Query = Record<string, string | number | boolean | null | undefined>;

function query(params: Query | undefined): string {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params ?? {})) {
    if (v !== undefined && v !== null) q.set(k, String(v));
  }
  const s = q.toString();
  return s ? `?${s}` : "";
}

/** A URL for `<img>`, `EventSource` and downloads, which cannot send a header. */
export function apiUrl(path: string, params?: Query): string {
  return `/api${path}${query({ ...params, token: getToken() })}`;
}

export const enc = encodeURIComponent;

/** One JSON request to `/api{path}`: the token as a bearer header, a non-2xx as an `ApiError`. */
export async function request<T>(
  method: string,
  path: string,
  opts: { query?: Query; body?: unknown; signal?: AbortSignal } = {},
): Promise<T> {
  const headers: Record<string, string> = { Accept: "application/json" };
  const t = getToken();
  if (t) headers.Authorization = `Bearer ${t}`;
  if (opts.body !== undefined) headers["Content-Type"] = "application/json";
  const res = await fetch(new URL(`/api${path}${query(opts.query)}`, window.location.href), {
    method,
    headers,
    body: opts.body === undefined ? undefined : JSON.stringify(opts.body),
    signal: opts.signal,
  });
  const text = await res.text();
  let data: unknown = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = text;
    }
  }
  if (!res.ok) {
    const body: ApiErrorBody =
      data && typeof data === "object" && "detail" in data
        ? { ...(data as ApiErrorBody), detail: String((data as ApiErrorBody).detail) }
        : { detail: typeof data === "string" && data ? data : res.statusText || `HTTP ${res.status}` };
    throw new ApiError(res.status, body);
  }
  return data as T;
}

// Session, files, project

export const getSession = () => request<Session>("GET", "/session");

export const listFiles = (path?: string) => request<Listing>("GET", "/files", { query: { path } });

export const openProject = (path: string, create?: boolean) =>
  request<ProjectInfo>("POST", "/project/open", { body: create ? { path, create } : { path } });

// Settings (the user's config file on the server: the browser's storage changes with the port)

export const getTourSettings = () => request<TourSettings>("GET", "/settings/tours");

export const putTourSettings = (tours: TourSettings) => request<TourSettings>("PUT", "/settings/tours", { body: tours });

// Jobs

export const listJobs = () => request<Job[]>("GET", "/jobs");

export const jobLog = (id: string, start = 0) =>
  request<LogChunk>("GET", `/jobs/${enc(id)}/log`, { query: { start } });

export const cancelJob = (id: string) => request<Job>("POST", `/jobs/${enc(id)}/cancel`);

type JobEventHandlers = {
  log?: (line: string) => void;
  progress?: (progress: number | null) => void;
  state?: (job: Job) => void;
  /** A `run`'s validation snippet, as it prints one (`GET /jobs/{id}/snippets` has the last 50). */
  snippets?: (snippet: Snippet) => void;
  error?: () => void;
};

/** Follow `GET /jobs/{id}/events`. Returns a function that stops following. */
export function jobEvents(id: string, on: JobEventHandlers): () => void {
  const source = new EventSource(apiUrl(`/jobs/${enc(id)}/events`));
  let finished = false;
  const parse = (e: Event) => JSON.parse((e as MessageEvent<string>).data) as unknown;
  source.addEventListener("log", (e) => on.log?.((parse(e) as { line: string }).line));
  source.addEventListener("progress", (e) =>
    on.progress?.((parse(e) as { progress: number | null }).progress),
  );
  source.addEventListener("snippets", (e) => on.snippets?.(parse(e) as Snippet));
  source.addEventListener("state", (e) => {
    const job = parse(e) as Job;
    on.state?.(job);
    if (job.state === "done" || job.state === "failed" || job.state === "cancelled") {
      finished = true;
      source.close();
    }
  });
  source.onerror = () => {
    // The server closes the stream after the final state; anything else is an error.
    if (!finished) on.error?.();
    source.close();
  };
  return () => {
    finished = true;
    source.close();
  };
}

// The app's log

/** `GET /log?after=`: the entries after *after* (all the server keeps when absent). */
export const getLog = (after?: number) => request<LogPage>("GET", "/log", { query: { after } });

/**
 * Follow `GET /log/events`, calling *entry* for each `LogEntry` and *error* once when
 * the stream drops (it never ends on its own). Returns a function that stops following.
 */
export function logEvents(on: { entry: (entry: LogEntry) => void; error?: () => void }): () => void {
  const source = new EventSource(apiUrl("/log/events"));
  let stopped = false;
  source.addEventListener("entry", (e) => on.entry(JSON.parse((e as MessageEvent<string>).data) as LogEntry));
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

// Measure

export const measurePreview = (folder: string, glob?: string, timestamps?: string) =>
  request<Preview>("POST", "/measure/preview", { body: { folder, glob, timestamps } });

export type CreateSet = {
  name: string;
  folder: string;
  glob?: string;
  /** Each video's timestamps file, `{stem}.parquet` when absent (`clips scan --timestamps`). */
  timestamps?: string;
  checkpoint: string;
  frame_rate?: number;
  replace?: boolean;
};
export const createSet = (body: CreateSet) => request<JobStarted>("POST", "/measure/sets", { body });

const setPath = (name: string) => `/measure/sets/${enc(name)}`;

export const getSet = (name: string) => request<MeasureSet>("GET", setPath(name));

export const frameUrl = (name: string, key: string) => apiUrl(`${setPath(name)}/frames/${enc(key)}.png`);

export const placeBox = (name: string, key: string, cx: number, cy: number) =>
  request<VideoRow>("PUT", `${setPath(name)}/boxes/${enc(key)}`, { body: { cx, cy } });

export const removeBox = (name: string, key: string) =>
  request<VideoRow>("DELETE", `${setPath(name)}/boxes/${enc(key)}`);

export const autoBoxes = (name: string) => request<MeasureSet>("POST", `${setPath(name)}/boxes/auto`);

export type PredictOptions = {
  quality?: boolean;
  keep_frames?: boolean;
  restart?: boolean;
  confirm_cache?: boolean;
  /** `predict --head-threshold`, inside (0, 1); absent: the network's own. */
  head_threshold?: number;
  /** `predict --device` ("cpu", "cuda", "cuda:N", "mps"); absent: the command's default. */
  device?: string;
};
export const predict = (name: string, body: PredictOptions = {}) =>
  request<JobStarted>("POST", `${setPath(name)}/predict`, { body });

export const getTrace = (
  name: string,
  stem: string,
  span: { t0?: number; t1?: number; px?: number } = {},
  signal?: AbortSignal,
) => request<Trace>("GET", `${setPath(name)}/videos/${enc(stem)}/trace`, { query: span, signal });

export const cropUrl = (name: string, stem: string, t: number) =>
  apiUrl(`${setPath(name)}/videos/${enc(stem)}/crop`, { t });

export const getQuality = (name: string, goodF1?: number) =>
  request<Quality>("GET", `${setPath(name)}/quality`, { query: { good_f1: goodF1 } });

export const getWindows = (name: string, stem: string, measure: string, goodF1?: number) =>
  request<Windows>("GET", `${setPath(name)}/videos/${enc(stem)}/windows`, {
    query: { measure, good_f1: goodF1 },
  });

/** Per video of the set, its windows beyond the good range: one request for the list. */
export const getOutside = (name: string, measure: string, goodF1?: number) =>
  request<Outside>("GET", `${setPath(name)}/outside`, { query: { measure, good_f1: goodF1 } });

export const exportUrl = (name: string) => apiUrl(`${setPath(name)}/export.zip`);

/** The files of the set's folder on the server (read-only). */
export const getOutputs = (name: string) => request<Outputs>("GET", `${setPath(name)}/outputs`);

/** The original video file, for a `<video>` element (the server answers `Range` requests). */
export const mediaUrl = (name: string, stem: string) => apiUrl(`${setPath(name)}/videos/${enc(stem)}/media`);

/** Where a fragmented MP4's pieces are, or null for a video the browser reads whole. */
export const getFragments = (name: string, stem: string, signal?: AbortSignal) =>
  request<Fragments | null>("GET", `${setPath(name)}/videos/${enc(stem)}/fragments`, { signal });

/** Trace time to the original video's frames; `404` before the video is predicted. */
export const getClock = (name: string, stem: string, signal?: AbortSignal) =>
  request<Clock>("GET", `${setPath(name)}/videos/${enc(stem)}/clock`, { signal });

export type AddVideos = { paths: string[]; frame_rate?: number };
/** Add videos to the set's list, then prepare their frames: a job. */
export const addVideos = (name: string, body: AddVideos) =>
  request<JobStarted>("POST", `${setPath(name)}/videos`, { body });

/** Add data: one video by its files (timestamps file or frame rate, one of them). */
export type AddClip = { video: string; timestamps?: string; frame_rate?: number };
/** What Add data prefills on picking a video for the set: its stated rate and timestamps file found by the naming. */
export const setRecording = (name: string, path: string) => request<RecordingFiles>("GET", `${setPath(name)}/recording`, { query: { path } });
/** Add data to the set: one `[[clip]]` written explicitly, then its frame prepared: a job. */
export const addSetClip = (name: string, body: AddClip) =>
  request<JobStarted>("POST", `${setPath(name)}/clip`, { body });

/** Take a video out of the set's list (its prediction files are kept). */
export const removeVideo = (name: string, key: string) =>
  request<MeasureSet>("DELETE", `${setPath(name)}/videos/${enc(key)}`);

/** Take many videos out of the set's list in one request (the files stay). */
export const removeVideos = (name: string, keys: string[]) =>
  request<MeasureSet>("POST", `${setPath(name)}/videos/remove`, { body: { keys } });

export type VideoSettings = {
  keys: string[];
  /** The video on this many times the list's frame (0.05..16); the crop keeps its pixels. */
  input_scale?: number;
  /** In place of its timestamps; null takes it off. */
  frame_rate?: number | null;
};
/** Set what videos have of their own. */
export const setVideoSettings = (name: string, body: VideoSettings) =>
  request<MeasureSet>("POST", `${setPath(name)}/videos/settings`, { body });

/** The set's clip list as text, and the version a save names. */
export const readList = (name: string) => request<ListText>("GET", `${setPath(name)}/list`);

type SaveList = { text: string; version: string; overwrite?: boolean };
/** Save the set's clip list: `400 invalid_list` with the loader's message, `409 list_changed` when the file changed since read. */
export const saveList = (name: string, body: SaveList) =>
  request<ListSaved>("PUT", `${setPath(name)}/list`, { body });

/** Read every file of the set's saved list (`zephyr clips check`): a job. */
export const checkFiles = (name: string) => request<JobStarted>("POST", `${setPath(name)}/check`);

/** What a copy of the set for *checkpoint* would hold; nothing is written. */
export const planCopy = (name: string, checkpoint: string) =>
  request<CopyPlan>("POST", `${setPath(name)}/copy/plan`, { body: { checkpoint } });

/** A new set of the same videos for another network; the set copied is only read. */
export const copySet = (name: string, body: { name: string; checkpoint: string }) =>
  request<CopyMade>("POST", `${setPath(name)}/copy`, { body });

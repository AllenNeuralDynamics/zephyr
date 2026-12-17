import { create } from "zustand";
import type { Job, LogEntry, ProjectInfo, Session, SetSummary } from "./lib/types";

/** The Measure path's steps. */
export type Step = "videos" | "snout" | "review";
/** The Train path's steps (lib/trainNav.ts says which are done and open). */
export type TrainStep = "train-videos" | "train-snout" | "labels" | "split" | "run" | "results";
export type Screen = "welcome" | Step | TrainStep;
export type StepMark = "done" | "now" | "todo";
/** The two paths through one project: measure with a network, or train one. */
export type Path = "measure" | "train";

export const STEPS: { id: Step; label: string }[] = [
  { id: "videos", label: "Videos" },
  { id: "snout", label: "Snout" },
  { id: "review", label: "Breathing" },
];

export const TRAIN_STEPS: { id: TrainStep; label: string }[] = [
  { id: "train-videos", label: "Videos" },
  { id: "train-snout", label: "Snout" },
  { id: "labels", label: "Labels" },
  { id: "split", label: "Split" },
  { id: "run", label: "Train" },
  { id: "results", label: "Results" },
];

const TRAIN_IDS = new Set<Screen>(TRAIN_STEPS.map((s) => s.id));

/** The path a screen is on; Welcome is on none. */
export function pathOf(screen: Screen): Path | null {
  if (screen === "welcome") return null;
  return TRAIN_IDS.has(screen) ? "train" : "measure";
}

const FINISHED: Job["state"][] = ["done", "failed", "cancelled"];
export const isFinished = (job: Job) => FINISHED.includes(job.state);

/** *next* unless it would take a finished job back to an unfinished state: the server
 * never does that, so it is a snapshot sent earlier that arrived late. */
const keepFinished = (old: Job | undefined, next: Job): Job => (old && isFinished(old) && !isFinished(next) ? old : next);

const SET_KEY = "zephyr.set:";

/** Log entries the app keeps, as the server: the most recent. */
export const LOG_KEEP = 5000;

/** What the log drawer shows: everything, commands and their output, or warnings and errors. */
export type LogFilter = "all" | "commands" | "warnings";

/**
 * *log* with *entries* added in `seq` order, each once, within the last *keep*. Entries
 * newer than the log's last (the stream's) are appended without sorting.
 */
export function mergeLog(log: LogEntry[], entries: LogEntry[], keep = LOG_KEEP): LogEntry[] {
  if (!entries.length) return log;
  let last = log.at(-1)?.seq ?? -Infinity;
  let merged: LogEntry[];
  if (entries.every((e) => e.seq > last && ((last = e.seq), true))) merged = log.concat(entries);
  else {
    const bySeq = new Map(log.map((e) => [e.seq, e]));
    for (const e of entries) bySeq.set(e.seq, e);
    merged = [...bySeq.values()].sort((a, b) => a.seq - b.seq);
  }
  return merged.length > keep ? merged.slice(merged.length - keep) : merged;
}

/** True when *entry* passes *filter* (and belongs to *job*, when one is given). */
export function logShows(entry: LogEntry, filter: LogFilter, job: string | null = null): boolean {
  if (job !== null && entry.job !== job) return false;
  if (filter === "commands") return entry.source !== "app";
  if (filter === "warnings") return entry.level !== "info";
  return true;
}

/** The set last used in this project (kept in localStorage), else the project's last set. */
export function rememberedSet(project: ProjectInfo | null): string | null {
  if (!project) return null;
  let kept: string | null = null;
  try {
    kept = localStorage.getItem(SET_KEY + project.root);
  } catch {
    kept = null;
  }
  if (kept && project.sets.some((s) => s.name === kept)) return kept;
  return project.sets.at(-1)?.name ?? null;
}

function rememberSet(project: ProjectInfo | null, name: string | null) {
  if (!project || !name) return;
  try {
    localStorage.setItem(SET_KEY + project.root, name);
  } catch {
    // Storage may be unavailable (private window); the default is the last set.
  }
}

type AppState = {
  session: Session | null;
  /** "token": the server refused the token (or there is none); "offline": no answer. */
  boot: "loading" | "ready" | "token" | "offline";
  project: ProjectInfo | null;
  setName: string | null;
  screen: Screen;
  /** Newest first, as `GET /jobs`. */
  jobs: Job[];
  /** The job the status bar and the log drawer show. */
  jobId: string | null;
  /** The app's log, in `seq` order, at most `LOG_KEEP` entries. */
  log: LogEntry[];
  logOpen: boolean;
  logFilter: LogFilter;
  /** When set, the log drawer shows only this job's entries (a failed job's, at first). */
  logJob: string | null;
  /** Short status-bar texts the current screen sets (e.g. "3 of 5 placed"). */
  hints: string[];
  /** A one-line problem shown in the status bar (in `poor`) until the next screen. */
  notice: string | null;

  setSession: (session: Session) => void;
  setBoot: (boot: AppState["boot"]) => void;
  setProject: (project: ProjectInfo | null) => void;
  /** Choose the current set (remembered for this project). */
  setSetName: (name: string | null) => void;
  /** Replace (or add) one set's counts in the project, after a change the server confirmed. */
  patchSet: (summary: SetSummary) => void;
  go: (screen: Screen) => void;
  upsertJob: (job: Job) => void;
  setJobs: (jobs: Job[]) => void;
  /** Add entries to the log (in batches: it copies the log), each once, see `mergeLog`. */
  addLog: (entries: LogEntry[]) => void;
  showJob: (id: string | null) => void;
  setLogOpen: (open: boolean) => void;
  setLogFilter: (filter: LogFilter) => void;
  /** Open the log on one job's entries, or (null) on every job's. */
  showJobLog: (job: string | null) => void;
  setHints: (hints: string[]) => void;
  setNotice: (notice: string | null) => void;
};

export const useApp = create<AppState>()((set) => ({
  session: null,
  boot: "loading",
  project: null,
  setName: null,
  screen: "welcome",
  jobs: [],
  jobId: null,
  log: [],
  logOpen: false,
  logFilter: "all",
  logJob: null,
  hints: [],
  notice: null,

  setSession: (session) =>
    set((s) => ({
      session,
      project: session.project,
      boot: "ready",
      setName:
        session.project && session.project.root === s.project?.root && s.setName
          ? s.setName
          : rememberedSet(session.project),
    })),
  setBoot: (boot) => set({ boot }),
  setProject: (project) =>
    set((s) => ({
      project,
      session: s.session ? { ...s.session, project } : s.session,
      setName: project && project.root === s.project?.root ? s.setName : null,
    })),
  setSetName: (setName) =>
    set((s) => {
      rememberSet(s.project, setName);
      return { setName };
    }),
  patchSet: (summary) =>
    set((s) => {
      if (!s.project) return {};
      const has = s.project.sets.some((x) => x.name === summary.name);
      const sets = has
        ? s.project.sets.map((x) => (x.name === summary.name ? summary : x))
        : [...s.project.sets, summary];
      const project = { ...s.project, sets };
      return { project, session: s.session ? { ...s.session, project } : s.session };
    }),
  go: (screen) => set({ screen, hints: [], notice: null }),
  upsertJob: (job) =>
    set((s) => {
      const i = s.jobs.findIndex((j) => j.id === job.id);
      job = keepFinished(s.jobs[i], job);
      const jobs = i < 0 ? [job, ...s.jobs] : s.jobs.map((j) => (j.id === job.id ? job : j));
      const failed = job.state === "failed" && s.jobs[i]?.state !== "failed";
      return {
        jobs,
        jobId: i < 0 || failed ? job.id : s.jobId,
        logOpen: failed ? true : s.logOpen,
        logJob: failed ? job.id : s.logJob,
        logFilter: failed ? "all" : s.logFilter,
      };
    }),
  setJobs: (jobs) =>
    set((s) => {
      const before = new Map(s.jobs.map((j) => [j.id, j]));
      const merged = jobs.map((j) => keepFinished(before.get(j.id), j));
      return { jobs: merged, jobId: s.jobId ?? merged[0]?.id ?? null };
    }),
  addLog: (entries) => set((s) => ({ log: mergeLog(s.log, entries) })),
  showJob: (jobId) => set({ jobId }),
  setLogOpen: (logOpen) => set({ logOpen }),
  setLogFilter: (logFilter) => set({ logFilter }),
  showJobLog: (logJob) =>
    set((s) => ({ logJob, logOpen: true, jobId: logJob ?? s.jobId, logFilter: logJob === null ? s.logFilter : "all" })),
  setHints: (hints) => set({ hints }),
  setNotice: (notice) => set({ notice }),
}));

export function currentSet(state: Pick<AppState, "project" | "setName">): SetSummary | null {
  if (!state.project || !state.setName) return null;
  return state.project.sets.find((s) => s.name === state.setName) ?? null;
}

/** Where to pick a set up again: Snout until every video is predicted, then Breathing. */
export function resumeStep(set: SetSummary | null): Step {
  if (!set || set.videos === 0) return "videos";
  return set.predicted >= set.videos ? "review" : "snout";
}

/** Which steps are done, current and still to do, from the store's state. */
export function stepMarks(state: Pick<AppState, "project" | "setName" | "screen">): Record<Step, StepMark> {
  const set = currentSet(state);
  const has = !!set && set.videos > 0;
  const done: Record<Step, boolean> = {
    videos: has,
    snout: has && set.placed >= set.videos,
    review: has && set.predicted >= set.videos,
  };
  const mark = (step: Step): StepMark => (state.screen === step ? "now" : done[step] ? "done" : "todo");
  return { videos: mark("videos"), snout: mark("snout"), review: mark("review") };
}

/**
 * Which steps can be opened from the rail: a done step, and one not done whose input
 * exists (Snout once the set has videos, Breathing once one is predicted), so a video
 * added to a finished set does not close the steps it still needs.
 */
export function stepOpen(state: Pick<AppState, "project" | "setName" | "screen">): Record<Step, boolean> {
  const set = currentSet(state);
  const has = !!set && set.videos > 0;
  return {
    videos: state.screen !== "videos" && !!state.project,
    snout: state.screen !== "snout" && has,
    review: state.screen !== "review" && has && set.predicted > 0,
  };
}

/** The job the status bar shows: the one chosen, else the newest. */
export function shownJob(state: Pick<AppState, "jobs" | "jobId">): Job | null {
  return state.jobs.find((j) => j.id === state.jobId) ?? state.jobs[0] ?? null;
}

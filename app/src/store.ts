import { create } from "zustand";
import type { Job, ProjectInfo, Session, SetSummary } from "./lib/types";

export type Step = "videos" | "snout" | "review";
export type Screen = "welcome" | Step;
export type StepMark = "done" | "now" | "todo";

export const STEPS: { id: Step; label: string }[] = [
  { id: "videos", label: "Videos" },
  { id: "snout", label: "Snout" },
  { id: "review", label: "Breathing" },
];

const FINISHED: Job["state"][] = ["done", "failed", "cancelled"];
export const isFinished = (job: Job) => FINISHED.includes(job.state);

const SET_KEY = "zephyr.set:";

/** Log lines kept per job, as the server: the first ones and the most recent. */
export const LOG_HEAD = 2000;
export const LOG_TAIL = 20000;
const DROPPED = /^… (\d+) lines dropped …$/;

/**
 * *lines* within the cap: the first *head*, one "… N lines dropped …" marker (adding
 * up with one already at *head*), then the last *tail*.
 */
export function capLog(lines: string[], head = LOG_HEAD, tail = LOG_TAIL): string[] {
  const marked = DROPPED.exec(lines[head] ?? "");
  const before = marked ? Number(marked[1]) : 0;
  const rest = lines.length - head - (marked ? 1 : 0);
  if (rest <= tail) return lines;
  const gap = before + rest - tail;
  return [...lines.slice(0, head), `… ${gap} lines dropped …`, ...lines.slice(lines.length - tail)];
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

export type AppState = {
  session: Session | null;
  /** "token": the server refused the token (or there is none); "offline": no answer. */
  boot: "loading" | "ready" | "token" | "offline";
  project: ProjectInfo | null;
  setName: string | null;
  screen: Screen;
  /** Newest first, as `GET /jobs`. */
  jobs: Job[];
  logs: Record<string, string[]>;
  /** The job the status bar and the log drawer show. */
  jobId: string | null;
  logOpen: boolean;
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
  /** Add lines to a job's log (in batches: it copies the log), kept within `capLog`. */
  appendLog: (id: string, lines: string[]) => void;
  /** Replace a job's log (the event stream replays it from the start on each connect). */
  setLog: (id: string, lines: string[]) => void;
  showJob: (id: string | null) => void;
  setLogOpen: (open: boolean) => void;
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
  logs: {},
  jobId: null,
  logOpen: false,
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
      const jobs = i < 0 ? [job, ...s.jobs] : s.jobs.map((j) => (j.id === job.id ? job : j));
      const failed = job.state === "failed" && s.jobs[i]?.state !== "failed";
      return {
        jobs,
        jobId: i < 0 || failed ? job.id : s.jobId,
        logOpen: failed ? true : s.logOpen,
      };
    }),
  setJobs: (jobs) => set((s) => ({ jobs, jobId: s.jobId ?? jobs[0]?.id ?? null })),
  appendLog: (id, lines) =>
    set((s) => ({ logs: { ...s.logs, [id]: capLog([...(s.logs[id] ?? []), ...lines]) } })),
  setLog: (id, lines) => set((s) => ({ logs: { ...s.logs, [id]: capLog(lines) } })),
  showJob: (jobId) => set({ jobId }),
  setLogOpen: (logOpen) => set({ logOpen }),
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

/** The job the status bar shows: the one chosen, else the newest. */
export function shownJob(state: Pick<AppState, "jobs" | "jobId">): Job | null {
  return state.jobs.find((j) => j.id === state.jobId) ?? state.jobs[0] ?? null;
}

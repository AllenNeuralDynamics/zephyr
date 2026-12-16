// Keeps the store's jobs and logs in step with the server.
import { isFinished, useApp } from "../store";
import { ApiError, jobEvents, jobLog, listJobs } from "./api";
import type { Job } from "./types";

const following = new Set<string>();
const waiters = new Map<string, ((job: Job) => void)[]>();

function settle(job: Job) {
  for (const resolve of waiters.get(job.id) ?? []) resolve(job);
  waiters.delete(job.id);
}

/** Milliseconds log lines wait to reach the store together (a timer, not an animation
 * frame, so a hidden tab still flushes and its buffer stays small). */
export const LOG_FLUSH_MS = 50;

/**
 * Follow a job's log, progress and state through `GET /jobs/{id}/events`. The stream
 * replays the log from the start on each connect, so the stored log is replaced then.
 * Lines reach the store in batches (each copies the log), at the latest with the state.
 */
export function followJob(job: Job): void {
  const app = useApp.getState();
  app.upsertJob(job);
  if (following.has(job.id)) return;
  following.add(job.id);
  let current = job;
  let fresh = true;
  let pending: string[] = [];
  let replace = false;
  let timer: ReturnType<typeof setTimeout> | null = null;
  const flush = () => {
    if (timer !== null) clearTimeout(timer);
    timer = null;
    if (!pending.length) return;
    const s = useApp.getState();
    if (replace) s.setLog(job.id, pending);
    else s.appendLog(job.id, pending);
    pending = [];
    replace = false;
  };
  const lines = (line: string) => {
    if (fresh) {
      pending = [];
      replace = true;
    }
    fresh = false;
    pending.push(line);
    timer ??= setTimeout(flush, LOG_FLUSH_MS);
  };
  jobEvents(job.id, {
    log: lines,
    progress: (progress) => {
      current = { ...current, progress };
      useApp.getState().upsertJob(current);
    },
    state: (next) => {
      flush();
      fresh = false;
      current = next;
      useApp.getState().upsertJob(next);
      if (isFinished(next)) {
        following.delete(job.id);
        settle(next);
      }
    },
    error: () => {
      flush();
      following.delete(job.id);
      recover(job.id);
    },
  });
}

/** Seconds between tries to reach the server again after a stream dropped. */
export const RETRY_S = [1, 2, 4, 8, 10];

/** End a job the server no longer has (it restarted): shown and settled as cancelled. */
function lost(id: string): void {
  const app = useApp.getState();
  const known = app.jobs.find((j) => j.id === id);
  if (!known || isFinished(known)) return;
  const gone: Job = { ...known, state: "cancelled", progress: null };
  app.upsertJob(gone);
  settle(gone);
}

/**
 * The stream dropped before the end (the server or the SSH tunnel went away): read the
 * job again, trying until the server answers, and reconnect if it still runs. Meanwhile
 * the status bar says the server is not reachable. A server without the job restarted:
 * the job ends as cancelled. A `401`: it restarted with a new token, so the page asks
 * for the new link and stops trying.
 */
function recover(id: string, attempt = 0): void {
  void listJobs()
    .then((jobs) => {
      const app = useApp.getState();
      if (app.boot === "offline") app.setBoot("ready");
      const latest = jobs.find((j) => j.id === id);
      if (!latest) lost(id);
      else if (isFinished(latest)) {
        app.upsertJob(latest);
        settle(latest);
        void loadLog(latest.id);
      } else followJob(latest);
    })
    .catch((e: unknown) => {
      if (e instanceof ApiError && e.status === 401) {
        useApp.getState().setBoot("token");
        lost(id);
        return;
      }
      useApp.getState().setBoot("offline");
      const wait = RETRY_S[Math.min(attempt, RETRY_S.length - 1)]!;
      setTimeout(() => recover(id, attempt + 1), wait * 1000);
    });
}

/** Read a finished job's whole log (for one that ended before this page loaded). */
export async function loadLog(id: string): Promise<void> {
  const chunk = await jobLog(id).catch(() => null);
  if (chunk) useApp.getState().setLog(id, chunk.lines);
}

/** Resolves with the job once it is done, failed or cancelled. */
export function waitForJob(job: Job): Promise<Job> {
  const known = useApp.getState().jobs.find((j) => j.id === job.id) ?? job;
  if (isFinished(known)) return Promise.resolve(known);
  return new Promise((resolve) => {
    waiters.set(job.id, [...(waiters.get(job.id) ?? []), resolve]);
  });
}

/** Follow a job the server just started (`{job}` from a POST) and wait for its end. */
export function runJob(job: Job): Promise<Job> {
  followJob(job);
  return waitForJob(job);
}

/** On load: list the server's jobs and follow those still running. */
export async function loadJobs(): Promise<void> {
  const jobs = await listJobs();
  useApp.getState().setJobs(jobs);
  for (const job of jobs) {
    if (!isFinished(job)) followJob(job);
  }
}

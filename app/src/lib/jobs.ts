// Keeps the store's jobs and logs in step with the server.
import { isFinished, useApp } from "../store";
import { jobEvents, jobLog, listJobs } from "./api";
import type { Job } from "./types";

const following = new Map<string, () => void>();
const waiters = new Map<string, ((job: Job) => void)[]>();

function settle(job: Job) {
  for (const resolve of waiters.get(job.id) ?? []) resolve(job);
  waiters.delete(job.id);
}

/**
 * Follow a job's log, progress and state. Pass `resume` for a job started before this page
 * loaded: its log so far is fetched first.
 */
export async function followJob(job: Job, resume = false): Promise<void> {
  const app = useApp.getState();
  app.upsertJob(job);
  if (following.has(job.id)) return;
  following.set(job.id, () => undefined);
  if (resume) {
    const chunk = await jobLog(job.id).catch(() => null);
    if (chunk) app.appendLog(job.id, chunk.lines);
  }
  if (isFinished(job)) {
    following.delete(job.id);
    settle(job);
    return;
  }
  let current = job;
  const stop = jobEvents(job.id, {
    log: (line) => useApp.getState().appendLog(job.id, [line]),
    progress: (progress) => {
      current = { ...current, progress };
      useApp.getState().upsertJob(current);
    },
    state: (next) => {
      current = next;
      useApp.getState().upsertJob(next);
      if (isFinished(next)) {
        following.delete(job.id);
        settle(next);
      }
    },
    error: () => {
      // The stream dropped: read the state once more from the job list.
      following.delete(job.id);
      void listJobs()
        .then((jobs) => {
          const latest = jobs.find((j) => j.id === job.id);
          if (latest) void followJob(latest, true);
        })
        .catch(() => undefined);
    },
  });
  following.set(job.id, stop);
}

/** Resolves with the job once it is done, failed or cancelled. */
export function waitForJob(job: Job): Promise<Job> {
  const known = useApp.getState().jobs.find((j) => j.id === job.id) ?? job;
  if (isFinished(known)) return Promise.resolve(known);
  return new Promise((resolve) => {
    waiters.set(job.id, [...(waiters.get(job.id) ?? []), resolve]);
  });
}

/** Start following a job the server just started (`{job}` from a POST) and wait for its end. */
export async function runJob(job: Job): Promise<Job> {
  void followJob(job);
  return waitForJob(job);
}

/** On load: list the server's jobs and follow those still running. */
export async function loadJobs(): Promise<void> {
  const jobs = await listJobs();
  useApp.getState().setJobs(jobs);
  for (const job of jobs) {
    if (!isFinished(job)) void followJob(job, true);
  }
}

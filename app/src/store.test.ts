import { describe, expect, it } from "vitest";
import type { Job, LogEntry, ProjectInfo } from "./lib/types";
import { logShows, mergeLog, resumeStep, stepMarks, useApp } from "./store";

const project = (videos: number, placed: number, predicted: number): ProjectInfo => ({
  root: "/p",
  name: "p",
  checkpoints: [],
  sets: [{ name: "s", videos, placed, predicted, checkpoint: null }],
  lists: [],
  experiments: [],
});

const job = (state: Job["state"]): Job => ({
  id: "j1",
  command: "predict",
  command_line: "zephyr predict",
  label: "Predicting",
  state,
  progress: null,
  returncode: state === "failed" ? 1 : null,
});

describe("stepMarks", () => {
  it("marks nothing done without a set", () => {
    expect(stepMarks({ project: project(5, 0, 0), setName: null, screen: "videos" })).toEqual({
      videos: "now",
      snout: "todo",
      review: "todo",
    });
  });

  it("marks Videos done once a set exists, the screen as current", () => {
    expect(stepMarks({ project: project(5, 3, 0), setName: "s", screen: "snout" })).toEqual({
      videos: "done",
      snout: "now",
      review: "todo",
    });
  });

  it("marks Snout done when every video is placed, Breathing when every one is predicted", () => {
    expect(stepMarks({ project: project(5, 5, 0), setName: "s", screen: "videos" })).toEqual({
      videos: "now",
      snout: "done",
      review: "todo",
    });
    expect(stepMarks({ project: project(5, 5, 5), setName: "s", screen: "snout" }).review).toBe("done");
  });

  it("resumes a set where it was left", () => {
    expect(resumeStep(null)).toBe("videos");
    expect(resumeStep({ name: "s", videos: 5, placed: 2, predicted: 0, checkpoint: null })).toBe("snout");
    expect(resumeStep({ name: "s", videos: 5, placed: 5, predicted: 5, checkpoint: null })).toBe("review");
  });
});

describe("jobs", () => {
  it("a job that fails becomes the shown job and opens the log on its lines", () => {
    const app = useApp.getState();
    app.upsertJob(job("running"));
    expect(useApp.getState().logOpen).toBe(false);
    app.setLogFilter("warnings");
    app.upsertJob(job("failed"));
    expect(useApp.getState().logOpen).toBe(true);
    expect(useApp.getState().logFilter).toBe("all");
    expect(useApp.getState().logJob).toBe("j1");
    expect(useApp.getState().jobId).toBe("j1");
  });

  it("a finished job never goes back to an earlier state from a late update", () => {
    const app = useApp.getState();
    app.upsertJob(job("running"));
    app.upsertJob(job("cancelled")); // the cancel's answer
    app.upsertJob(job("running")); // a snapshot sent before it, arriving after
    expect(useApp.getState().jobs.find((j) => j.id === "j1")?.state).toBe("cancelled");
    app.setJobs([job("running")]); // the same through a list of jobs
    expect(useApp.getState().jobs.find((j) => j.id === "j1")?.state).toBe("cancelled");
    app.upsertJob(job("done")); // finished states stand as the server sends them
    expect(useApp.getState().jobs.find((j) => j.id === "j1")?.state).toBe("done");
  });
});

describe("the log", () => {
  const e = (seq: number, patch: Partial<LogEntry> = {}): LogEntry => ({
    seq,
    time: "2026-12-16T14:00:00Z",
    source: "app",
    level: "info",
    text: `e${seq}`,
    job: null,
    ...patch,
  });
  const seqs = (log: LogEntry[]) => log.map((x) => x.seq);

  it("merges entries in seq order, each once, within the last ones kept", () => {
    expect(seqs(mergeLog([e(1), e(2)], [e(3), e(4)]))).toEqual([1, 2, 3, 4]);
    // a read overlapping the stream, arriving after it
    expect(seqs(mergeLog([e(1), e(4), e(5)], [e(2), e(3), e(4)]))).toEqual([1, 2, 3, 4, 5]);
    expect(seqs(mergeLog([e(1), e(2)], [e(3), e(4)], 3))).toEqual([2, 3, 4]);
    const log = [e(1)];
    expect(mergeLog(log, [])).toBe(log);
  });

  it("filters: commands are command lines and their output; warnings are warnings and errors", () => {
    const all = [e(1), e(2, { source: "command" }), e(3, { source: "output", job: "j1" }), e(4, { level: "warning" }), e(5, { level: "error", job: "j1" })];
    expect(seqs(all.filter((x) => logShows(x, "all")))).toEqual([1, 2, 3, 4, 5]);
    expect(seqs(all.filter((x) => logShows(x, "commands")))).toEqual([2, 3]);
    expect(seqs(all.filter((x) => logShows(x, "warnings")))).toEqual([4, 5]);
    expect(seqs(all.filter((x) => logShows(x, "all", "j1")))).toEqual([3, 5]);
  });
});

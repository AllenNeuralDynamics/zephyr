import { describe, expect, it } from "vitest";
import type { Job, ProjectInfo } from "./lib/types";
import { capLog, LOG_HEAD, LOG_TAIL, resumeStep, stepMarks, useApp } from "./store";

const project = (videos: number, placed: number, predicted: number): ProjectInfo => ({
  root: "/p",
  name: "p",
  checkpoints: [],
  sets: [{ name: "s", videos, placed, predicted }],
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
    expect(resumeStep({ name: "s", videos: 5, placed: 2, predicted: 0 })).toBe("snout");
    expect(resumeStep({ name: "s", videos: 5, placed: 5, predicted: 5 })).toBe("review");
  });
});

describe("jobs", () => {
  it("a job that fails becomes the shown job and opens the log", () => {
    const app = useApp.getState();
    app.upsertJob(job("running"));
    expect(useApp.getState().logOpen).toBe(false);
    app.upsertJob(job("failed"));
    expect(useApp.getState().logOpen).toBe(true);
    expect(useApp.getState().jobId).toBe("j1");
  });
});

describe("job logs", () => {
  const lines = (from: number, to: number) => Array.from({ length: to - from }, (_, k) => `line ${from + k}`);

  it("keep the first and the most recent lines with one marker, as the server", () => {
    expect(capLog(lines(0, 10), 3, 4)).toEqual([...lines(0, 3), "… 3 lines dropped …", ...lines(6, 10)]);
    // a marker already there (the server's, or an earlier cap) adds up
    const capped = capLog(lines(0, 10), 3, 4);
    expect(capLog([...capped, ...lines(10, 12)], 3, 4)).toEqual([
      ...lines(0, 3),
      "… 5 lines dropped …",
      ...lines(8, 12),
    ]);
    expect(capLog(lines(0, 7), 3, 4)).toEqual(lines(0, 7));
  });

  it("append in batches under the cap", () => {
    const app = useApp.getState();
    app.setLog("j1", lines(0, LOG_HEAD));
    app.appendLog("j1", lines(LOG_HEAD, LOG_HEAD + LOG_TAIL + 5));
    const log = useApp.getState().logs.j1!;
    expect(log.length).toBe(LOG_HEAD + 1 + LOG_TAIL);
    expect(log[LOG_HEAD]).toBe("… 5 lines dropped …");
    expect(log.at(-1)).toBe(`line ${LOG_HEAD + LOG_TAIL + 4}`);
  });
});

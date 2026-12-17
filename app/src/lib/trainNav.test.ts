import { describe, expect, it } from "vitest";
import { useLists } from "@/stores/lists";
import { useTrain } from "@/stores/train";
import { openProject } from "./api";
import type { Job, ListSummary, ProjectInfo, RunSummary } from "./types";
import { enterTrain, followRunningJob, resumeTrainStep, switchPath, trainMarks, trainOpen, type TrainNavState } from "./trainNav";
import { useApp } from "@/store";

const step = (state: "todo" | "partly" | "done") => ({ state, detail: "" });
const list = (over: Partial<ListSummary> = {}): ListSummary => ({
  name: "l1", path: "/p/l1.toml", clips: 4, sensed: 3, boxed: 4, groups: 4, error: null,
  steps: { clips: step("done"), boxes: step("done"), labels: step("partly") },
  ...over,
});
const project = (lists: ListSummary[], experiments: string[] = []): ProjectInfo => ({
  root: "/p", name: "p", checkpoints: [], sets: [], lists, experiments,
});
const run = (over: Partial<RunSummary> = {}) => ({ smoke: false, trained: false, scores: [], ...over }) as RunSummary;
const nav = (over: Partial<TrainNavState>): TrainNavState => ({
  project: project([list()]), screen: "train-videos", listName: "l1", experiments: null, runs: null, ...over,
});

describe("Train steps", () => {
  it("open nothing past Videos without a list", () => {
    const s = nav({ project: project([]), listName: null });
    expect(trainOpen(s)).toEqual({ "train-videos": false, "train-snout": false, labels: false, split: false, run: false, results: false });
    expect(trainOpen({ ...s, screen: "labels" })["train-videos"]).toBe(true);
    expect(resumeTrainStep(null)).toBe("train-videos");
  });

  it("open each step once its input exists: a list, a sensor, crops, an experiment, a run", () => {
    expect(trainOpen(nav({ project: project([list({ sensed: 0, boxed: 0 })]) }))).toMatchObject({
      "train-snout": true, labels: false, split: false, run: false, results: false,
    });
    expect(trainOpen(nav({ project: project([list({ boxed: 0 })]) }))).toMatchObject({ labels: true, split: false });
    expect(trainOpen(nav({}))).toMatchObject({ split: true, run: false, results: false });
    expect(trainOpen(nav({ project: project([list()], ["e1"]) }))).toMatchObject({ run: true, results: false });
    expect(trainOpen(nav({ runs: [run()] })).results).toBe(true);
    expect(trainOpen(nav({ project: project([list({ error: "bad" })]) }))["train-snout"]).toBe(false);
  });

  it("mark steps done from the list's steps, its experiments and the runs", () => {
    const experiments = [{ lists: ["/p/l1.toml"] }] as TrainNavState["experiments"];
    const marks = trainMarks(nav({ screen: "labels", experiments, runs: [run({ trained: true, scores: ["test"] })] }));
    expect(marks).toEqual({ "train-videos": "done", "train-snout": "done", labels: "now", split: "done", run: "done", results: "done" });
    expect(trainMarks(nav({ runs: [run({ smoke: true, trained: true })] })).run).toBe("todo");
    expect(resumeTrainStep(list())).toBe("labels");
    expect(resumeTrainStep(list({ steps: { clips: step("done"), boxes: step("partly"), labels: step("todo") } }))).toBe("train-snout");
  });
});

describe("Switching path", () => {
  it("picks each path up where it was left, and makes a list when there is none", () => {
    useApp.setState({ project: project([list()]), screen: "snout", setName: null });
    useLists.setState({ listName: "l1" });
    switchPath("train");
    expect(useApp.getState().screen).toBe("labels");
    switchPath("measure");
    expect(useApp.getState().screen).toBe("videos");

    useApp.setState({ project: project([]), screen: "videos" });
    switchPath("train");
    expect(useApp.getState().screen).toBe("train-videos");
    expect(useLists.getState().newList).toBe(true);
  });

  it("entering Train reads the experiments and runs; another project forgets them", async () => {
    useApp.getState().setProject(await openProject("/home/ana/projects/df-side-camera"));
    enterTrain();
    expect(useApp.getState().screen).toBe("train-videos");
    expect(useLists.getState().listName).toBe("sessions-2024-05");
    await expect.poll(() => useTrain.getState().runs?.length).toBeGreaterThan(0);
    useApp.getState().setProject(project([]));
    expect(useTrain.getState().runs).toBeNull();
    expect(useLists.getState().listName).toBeNull();
  });
});

describe("opening the page mid-job", () => {
  const job = (command: string, state: Job["state"] = "running") =>
    ({ id: "j1", command, command_line: `zephyr ${command}`, label: command, state, progress: null, returncode: null }) as Job;
  const at = (jobs: Job[]) => useApp.setState({ project: project([list()], ["e1"]), screen: "welcome", jobs });

  it("shows the Train step while a run trains, Results while one scores", async () => {
    at([job("run")]);
    await followRunningJob();
    expect(useApp.getState().screen).toBe("run");
    at([job("evaluate")]);
    await followRunningJob();
    expect(useApp.getState().screen).toBe("results");
  });

  it("stays on Welcome when nothing runs, and leaves a shown step alone", async () => {
    at([job("run", "done")]);
    await followRunningJob();
    expect(useApp.getState().screen).toBe("welcome");
    useApp.setState({ screen: "labels", jobs: [job("run")] });
    await followRunningJob();
    expect(useApp.getState().screen).toBe("labels");
  });
});

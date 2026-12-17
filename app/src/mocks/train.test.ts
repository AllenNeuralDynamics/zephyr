// The Train path's mock routes answer in the contract's shapes, with its ask-first 409s
// (PLAN.md, "The Train path"), so the screens built on them meet the real server.
import { describe, expect, it } from "vitest";
import type { BoxSet, ExperimentSummary, LabelAnalysis, LabelTrace, Labels, RunScores, RunSummary } from "@/lib/types";
import { mockState } from "@/test/setup";
import { TRAIN_EXPERIMENT, TRAIN_LIST, trainMock } from "./train";

const ROOT = "/home/ana/projects/df-side-camera";

async function call<T = unknown>(method: string, path: string, body?: unknown): Promise<{ status: number; data: T }> {
  const r = await fetch(`http://localhost/api${path}`, {
    method,
    headers: { Authorization: `Bearer ${mockState.token}`, "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  return { status: r.status, data: (await r.json()) as T };
}
const open = () => call("POST", "/project/open", { path: ROOT });
const L = `/train/lists/${TRAIN_LIST}`;

describe("Train mocks", () => {
  it("need a project, then show its list, experiment and runs", async () => {
    expect((await call<{ reason: string }>("GET", "/train/experiments")).data.reason).toBe("no_project");
    const project = (await open()).data as { lists: { name: string }[]; experiments: string[] };
    expect(project.lists.map((l) => l.name)).toEqual([TRAIN_LIST]);
    expect(project.experiments).toEqual([TRAIN_EXPERIMENT]);
    const runs = (await call<RunSummary[]>("GET", "/train/runs")).data;
    expect(runs.map((r) => [r.seed, r.smoke, r.finished, r.running])).toEqual([
      [1, false, true, false],
      [2, false, false, true],
      [1, true, true, false],
    ]);
    expect(runs[0]!.checkpoint).toMatch(/seed-1\/best\.pt$/);
    expect(runs[1]!.epochs).toBeGreaterThan(20);
  });

  it("place crops freely on a list without a network", async () => {
    await open();
    let boxes = (await call<BoxSet>("GET", `${L}/boxes`)).data;
    expect(boxes.frame).toEqual([320, 240]);
    expect(boxes.divisors.map((d) => d.size)).toEqual([[640, 480], [320, 240], [213, 160], [160, 120]]);
    boxes = (await call<BoxSet>("POST", `${L}/boxes/size`, { delta: 8 })).data;
    expect(boxes.box_size).toBe(104);
    boxes = (await call<BoxSet>("POST", `${L}/boxes/target`, { divisor: 1 })).data;
    expect([boxes.frame, boxes.box_size]).toEqual([[640, 480], 104]); // the crops keep their size, as the server
    const folder = "/home/ana/videos/2024-05-sessions";
    const unsensed = await call("POST", "/train/lists", { name: TRAIN_LIST, folder });
    expect(unsensed).toMatchObject({ status: 400, data: { reason: "no_sensor", videos: ["811302_2024-05-15_FaceCamera.mp4"] } });
    const created = await call("POST", "/train/lists", { name: TRAIN_LIST, folder, glob: "80*_FaceCamera.mp4" });
    expect(created).toMatchObject({ status: 409, data: { reason: "list_exists" } });
  });

  it("label: analysis, a detector change, marks, spans, and Save with its 409", async () => {
    await open();
    const labels = (await call<Labels>("GET", `${L}/labels`)).data;
    expect(labels.videos).toHaveLength(4);
    const key = labels.videos[0]!.key;
    const a = (await call<LabelAnalysis>("GET", `${L}/labels/videos/${key}/analysis`)).data;
    expect(a.counts.inhales).toBeGreaterThan(300);
    expect(a.rate_hist.inside.length).toBe(a.rate_hist.edges.length - 1);
    expect(new Set(a.events.kind)).toEqual(new Set(["inhale", "exhale"]));
    const trace = (await call<LabelTrace>("GET", `${L}/labels/videos/${key}/trace?t0=10&t1=20&px=200`)).data;
    expect(trace.raw.t.length).toBeLessThanOrEqual(200);
    expect(trace.markers && trace.inhale!.t.every((t) => t >= 10 && t <= 20)).toBe(true);

    const strict = { method: "adaptive_prominence", params: { prominence_frac: 0.6 } };
    const changed = (await call<LabelAnalysis>("PUT", `${L}/labels/videos/${key}/detector`, strict)).data;
    expect(changed.counts.inhales).toBeLessThan(a.counts.inhales);
    expect(changed.took_ms).toBeGreaterThan(0);
    const bad = await call("PUT", `${L}/labels/videos/${key}/detector`, { method: "adaptive_prominence", params: { window_s: -1 } });
    expect(bad).toMatchObject({ status: 400, data: { reason: "bad_params" } });

    const span = (await call<LabelAnalysis>("POST", `${L}/labels/videos/${key}/spans`, { start: 40, end: 50 })).data;
    expect(span.spans.exclude).toContainEqual([40, 50]);
    expect(span.can_undo).toBe(true);
    await call("POST", `${L}/labels/marks`, { keys: [key], reviewed: true });

    trainMock.touchList(TRAIN_LIST);
    expect((await call<Labels>("GET", `${L}/labels`)).data.stale).toBe(true);
    expect(await call("POST", `${L}/labels/save`, {})).toMatchObject({ status: 409, data: { reason: "list_changed" } });
    const saved = (await call<Labels & { saved: number }>("POST", `${L}/labels/save`, { overwrite: true })).data;
    expect([saved.modified, saved.saved]).toEqual([false, 2]);
    const text = (await call<{ text: string }>("GET", `${L}/list`)).data.text;
    expect(text).toContain("prominence_frac = 0.6");
    expect(text).toContain("excluded = [[52.5, 62.5], [107.5, 112]]"); // on the clip's clock (origin 12.5 s)
  });

  it("experiments: a form, its 409s, and the text editor's asks in the server's order", async () => {
    await open();
    const form = { name: TRAIN_EXPERIMENT, list: TRAIN_LIST, train: ["806527_2024-05-14"], test: ["808728_2024-05-16"] };
    expect(await call("POST", "/train/experiments", form)).toMatchObject({ status: 409, data: { reason: "experiment_exists" } });
    expect(await call("POST", "/train/experiments", { ...form, name: "quick", epochs: 5 })).toMatchObject({ status: 409, data: { reason: "no_validation" } });
    const made = (await call<ExperimentSummary>("POST", "/train/experiments", { ...form, name: "quick", epochs: 5, confirm_no_validation: true })).data;
    expect(made.folds[0]!.epochs).toBe(5);
    const calibrated = (await call<ExperimentSummary>("POST", "/train/experiments", { ...form, name: "calibrated", val: ["806527_2024-05-15"] }));
    expect(calibrated.status).toBe(200);
    const text = (await call<{ text: string }>("GET", "/train/experiments/calibrated/text")).data.text;
    expect(text).toContain("head_thresholds = [0.2, 0.25,");

    const read = (await call<{ text: string; version: string }>("GET", `/train/experiments/${TRAIN_EXPERIMENT}/text`)).data;
    const broken = await call("PUT", `/train/experiments/${TRAIN_EXPERIMENT}/text`, { text: "seeds = [1]\n", version: read.version, replace: true });
    expect(broken).toMatchObject({ status: 400, data: { reason: "invalid_experiment" } });
    const edited = read.text.replace("seeds = [1, 2]", "seeds = [1, 2, 3]");
    const asked = await call("PUT", `/train/experiments/${TRAIN_EXPERIMENT}/text`, { text: edited, version: read.version });
    expect(asked).toMatchObject({ status: 409, data: { reason: "experiment_exists", runs: 2 } });
    const saved = await call<{ experiment: ExperimentSummary }>("PUT", `/train/experiments/${TRAIN_EXPERIMENT}/text`, { text: edited, version: read.version, replace: true });
    expect(saved.data.experiment.seeds).toEqual([1, 2, 3]);
    const stale = await call("PUT", `/train/experiments/${TRAIN_EXPERIMENT}/text`, { text: edited, version: read.version, replace: true });
    expect(stale).toMatchObject({ status: 409, data: { reason: "experiment_changed" } });
  });

  it("training and scoring ask first: runs_exist, rescore, cache_space", async () => {
    await open();
    const run = { experiment: TRAIN_EXPERIMENT, mode: "run" };
    expect(await call("POST", "/train/runs", run)).toMatchObject({ status: 409, data: { reason: "runs_exist", smoke: false } });
    expect(await call("POST", "/train/runs", { ...run, mode: "resume" })).toMatchObject({ status: 409, data: { reason: "rescore" } });
    expect(await call("POST", "/train/preprocess", { experiment: TRAIN_EXPERIMENT })).toMatchObject({ status: 409, data: { reason: "cache_space" } });
    const runs = (await call<RunSummary[]>("GET", "/train/runs")).data;
    expect(await call("POST", `/train/runs/${runs[0]!.id}/evaluate`, {})).toMatchObject({ status: 409, data: { reason: "rescore" } });
    const scores = (await call<RunScores>("GET", `/train/runs/${runs[0]!.id}/scores/test`)).data;
    expect(scores.measures.map((m) => m.name)).toContain("inhale_f1");
    expect(scores.clips.length).toBeGreaterThan(0);
    const smoke = await call<{ job: { id: string }; runs: string[] }>("POST", "/train/runs", { ...run, mode: "smoke", restart: true });
    expect(smoke.status).toBe(200);
    expect(smoke.data.runs).toHaveLength(2);
    expect((await call<{ snippets: unknown[] }>("GET", `/jobs/${smoke.data.job.id}/snippets`)).data.snippets).toEqual([]);
  });
});

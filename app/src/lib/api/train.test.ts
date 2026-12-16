import { describe, expect, it } from "vitest";
import { TRAIN_EXPERIMENT } from "@/mocks/train";
import { ApiError, openProject } from "../api";
import { getRuns, startRun } from "./train";

describe("train client", () => {
  it("lists runs, and a run over existing ones asks runs_exist, then starts with restart", async () => {
    await openProject("/home/ana/projects/df-side-camera");
    expect((await getRuns()).length).toBeGreaterThan(0);
    const e = await startRun({ experiment: TRAIN_EXPERIMENT, mode: "smoke" }).catch((x: unknown) => x);
    expect(e).toBeInstanceOf(ApiError);
    expect((e as ApiError).reason).toBe("runs_exist");
    expect((e as ApiError).body.smoke).toBe(true);
    const started = await startRun({ experiment: TRAIN_EXPERIMENT, mode: "smoke", restart: true });
    expect(started.runs.length).toBeGreaterThan(0);
  });
});

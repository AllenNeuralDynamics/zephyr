import { describe, expect, it } from "vitest";
import { TRAIN_LIST } from "@/mocks/train";
import { openProject } from "../api";
import { getLabelAnalysis, getLabels } from "./labels";

describe("labels client", () => {
  it("reads the draft and one video's analysis", async () => {
    await openProject("/home/ana/projects/df-side-camera");
    const labels = await getLabels(TRAIN_LIST);
    expect(labels.videos.length).toBeGreaterThan(0);
    const a = await getLabelAnalysis(TRAIN_LIST, labels.videos[0]!.key, { band_lo: 2, band_hi: 15 });
    expect(a.key).toBe(labels.videos[0]!.key);
    expect(a.band).toEqual([2, 15]);
  });
});

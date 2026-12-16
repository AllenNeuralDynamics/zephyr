import { beforeEach, describe, expect, it } from "vitest";
import { qualityOf, windowsOf } from "@/mocks/signal";
import {
  ALL_SHOWN,
  breathRates,
  chooseMeasure,
  layoutTracks,
  loadMarks,
  loadShown,
  rateAt,
  rateRange,
  saveMarks,
  saveShown,
  toggleTrack,
  visibleTracks,
  windowLabel,
  windowsRange,
} from "./tracks";

describe("track layout", () => {
  it("gives the trace about half the height with all four tracks, in whole pixels", () => {
    const slots = layoutTracks(600, ["trace", "onset", "rate", "quality"]);
    expect(slots.map((s) => s.id)).toEqual(["trace", "onset", "rate", "quality"]);
    expect(slots.map((s) => s.height)).toEqual([300, 100, 100, 100]);
    expect(slots.map((s) => s.top)).toEqual([0, 300, 400, 500]);
  });

  it("gives a hidden track's height back to the others", () => {
    const slots = layoutTracks(601, ["trace", "rate"]);
    expect(slots.map((s) => s.height)).toEqual([451, 150]);
    expect(slots.at(-1)!.top + slots.at(-1)!.height).toBe(601);
    expect(layoutTracks(500, ["quality"])).toEqual([{ id: "quality", top: 0, height: 500 }]);
  });

  it("keeps the small tracks usable on a short screen, taking it from the trace", () => {
    const slots = layoutTracks(240, ["trace", "onset", "rate", "quality"]);
    expect(slots.map((s) => s.height)).toEqual([108, 44, 44, 44]);
    // Too short for that: the trace still keeps the most.
    expect(layoutTracks(150, ["trace", "onset", "rate", "quality"]).map((s) => s.height)).toEqual([60, 30, 30, 30]);
  });

  it("shows only the tracks chosen that the video has, and never none", () => {
    const noOnset = { ...ALL_SHOWN, onset: false };
    expect(visibleTracks(ALL_SHOWN, noOnset)).toEqual(["trace", "rate", "quality"]);
    const one = { trace: true, onset: false, rate: false, quality: false };
    expect(toggleTrack(one, "trace", ALL_SHOWN)).toBe(one);
    expect(toggleTrack(one, "rate", ALL_SHOWN)).toEqual({ ...one, rate: true });
  });
});

describe("remembered choices", () => {
  beforeEach(() => localStorage.clear());
  it("keeps the tracks and the marks", () => {
    expect(loadShown()).toEqual(ALL_SHOWN);
    saveShown({ ...ALL_SHOWN, rate: false });
    expect(loadShown().rate).toBe(false);
    localStorage.setItem("zephyr.tracks", "{bad");
    expect(loadShown()).toEqual(ALL_SHOWN);
    expect(loadMarks()).toBe("inhales");
    saveMarks("peaks");
    expect(loadMarks()).toBe("peaks");
  });
});

describe("rate", () => {
  // Bins 1-2, 2-3 and 8-9 s: 3 to 8 s is a gap.
  const rate = { start: [1, 2, 8], end: [2, 3, 9], hz: [4, 6, 5] };
  it("is its bin's value, and unknown outside the bins or in a gap", () => {
    expect(rateAt(rate, 2)).toBe(6);
    expect(rateAt(rate, 1.5)).toBe(4);
    expect(rateAt(rate, 8.99)).toBe(5);
    expect(rateAt(rate, 0.5)).toBeNull();
    expect(rateAt(rate, 9)).toBeNull();
    expect(rateAt(rate, 5)).toBeNull();
    expect(rateAt(undefined, 1)).toBeNull();
  });

  it("takes each breath's rate from the inhales, pauses left out", () => {
    expect(breathRates([0, 0.25, 0.75, 4, 4.5])).toEqual([4, 2, 2]);
    expect(breathRates([1])).toEqual([]);
  });

  it("ranges over the rates, padded", () => {
    const [lo, hi] = rateRange([2, 10]);
    expect(lo).toBeLessThan(2);
    expect(hi).toBeGreaterThan(10);
    expect(rateRange([])).toEqual([0, 10]);
    expect(rateRange([0.1])[0]).toBe(0);
  });
});

describe("quality measure", () => {
  const q = qualityOf(["a"], 0.8, true);
  it("defaults to the first measure and keeps a choice the quality lists", () => {
    expect(chooseMeasure(q, null)?.name).toBe(q.measures[0]!.name);
    expect(chooseMeasure(q, "rate_jumps")?.name).toBe("rate_jumps");
    expect(chooseMeasure(q, "gone")?.name).toBe(q.measures[0]!.name);
    expect(chooseMeasure(null, "rate_jumps")).toBeUndefined();
  });

  it("ranges over the windows and the good range, and names the window length", () => {
    const w = windowsOf("806527_span1", "peak_confidence", true);
    const [lo, hi] = windowsRange(w);
    for (const x of w.windows) expect(x.value! >= lo && x.value! <= hi).toBe(true);
    expect(lo).toBeLessThan(w.good_range![0]);
    expect(windowLabel(w)).toBe("per 10 s window");
    expect(windowsRange(null)).toEqual([0, 1]);
  });
});

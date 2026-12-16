import { describe, expect, it } from "vitest";
import {
  distinctKeep,
  formatCount,
  formatHz,
  formatPercent,
  formatTick,
  formatTime,
  formatValue,
  isSetName,
  splitTail,
  uniqueSetName,
} from "./format";

describe("format", () => {
  it("shows times as m:ss or h:mm:ss", () => {
    expect(formatTime(72.9)).toBe("1:12");
    expect(formatTime(300)).toBe("5:00");
    expect(formatTime(3723)).toBe("1:02:03");
    expect(formatTime(-1)).toBe("0:00");
    expect(formatTime(Number.NaN)).toBe("0:00");
  });

  it("gives axis ticks the decimals their spacing needs", () => {
    expect(formatTick(72, 5)).toBe("1:12");
    expect(formatTick(72.5, 0.5)).toBe("1:12.5");
    expect(formatTick(72.25, 0.05)).toBe("1:12.25");
  });

  it("shows values with about three significant digits", () => {
    expect(formatValue(0.9612)).toBe("0.96");
    expect(formatValue(0.01234)).toBe("0.012");
    expect(formatValue(12.345)).toBe("12.3");
    expect(formatValue(1234.5)).toBe("1,235");
    expect(formatValue(0)).toBe("0");
    expect(formatValue(null)).toBe("–");
  });

  it("shows rates and percentages", () => {
    expect(formatHz(5.234)).toBe("5.2 Hz");
    expect(formatHz(null)).toBe("– Hz");
    expect(formatPercent(0.884)).toBe("88%");
  });

  it("makes a set name the server accepts and no set has yet", () => {
    expect(uniqueSetName("2024-06", [])).toBe("2024-06");
    expect(uniqueSetName("2024-06", ["2024-06", "2024-06-2"])).toBe("2024-06-3");
    expect(uniqueSetName("day 1 (left)", [])).toBe("day-1-left");
    expect(uniqueSetName("..", [])).toBe("videos");
    expect(isSetName(uniqueSetName("é".repeat(100), []))).toBe(true);
    expect(isSetName("../x")).toBe(false);
  });

  it("separates thousands", () => {
    expect(formatCount(3312)).toBe("3,312");
    expect(formatCount(755418)).toBe("755,418");
    expect(formatCount(12)).toBe("12");
  });

  it("keeps a long name's differing end for cutting in the middle", () => {
    const [head, tail] = splitTail("806527_2026-02-02_17-13-41_span1_FaceCamera.mp4");
    expect(tail).toBe("span1_FaceCamera.mp4");
    expect(head + tail).toBe("806527_2026-02-02_17-13-41_span1_FaceCamera.mp4");
    expect(splitTail("a.mp4")).toEqual(["", "a.mp4"]);
  });
});

describe("distinctKeep", () => {
  it("keeps each name's end from where the list's names differ", () => {
    const names = ["807093_2026-02-03_16-56-54_span1_FaceCamera", "807093_2026-02-10_17-02-30_span1_FaceCamera"];
    const keep = distinctKeep(names);
    const [, tail] = splitTail(names[0]!, keep);
    expect(tail.startsWith("-03_16-56-54")).toBe(true);
    expect(distinctKeep(["a", "b"])).toBe(14);
    expect(distinctKeep(["only one name that is long"])).toBe(14);
  });
});

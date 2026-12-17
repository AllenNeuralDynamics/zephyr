import { describe, expect, it } from "vitest";
import { type Bin, binAt, binRects, binSpan, rateBins } from "./bins";

// 1 s = 10 px from x 0; value v is at y 100 - 10 v; the base is y 100.
const x = (t: number) => t * 10;
const y = (v: number) => 100 - v * 10;

describe("binRects", () => {
  it("draws each bin square from its own start to its own end, up from the base", () => {
    const bins: Bin[] = [
      { start: 0, end: 2, value: 5 },
      { start: 2, end: 3, value: 2 },
    ];
    expect(binRects(bins, x, y, 100, 0, 1000)).toEqual([
      { x: 0, y: 50, w: 20, h: 50, i: 0 },
      { x: 20, y: 80, w: 10, h: 20, i: 1 },
    ]);
  });

  it("leaves gaps where bins are missing or have no value, and draws overlaps as they are", () => {
    const bins: Bin[] = [
      { start: 0, end: 1, value: 1 },
      { start: 5, end: 6, value: null },
      { start: 10, end: 20, value: 3 },
      { start: 15, end: 25, value: 4 },
    ];
    const rects = binRects(bins, x, y, 100, 0, 1000);
    expect(rects.map((r) => [r.x, r.x + r.w, r.i])).toEqual([
      [0, 10, 0],
      [100, 200, 2],
      [150, 250, 3],
    ]);
  });

  it("gives up a gap between wide bars only, cuts to the plot and keeps a sliver visible", () => {
    const bins: Bin[] = [
      { start: 0, end: 10, value: 1 },
      { start: 10, end: 10.05, value: 1 },
      { start: -5, end: 1, value: 1 },
      { start: 200, end: 210, value: 1 },
    ];
    const rects = binRects(bins, x, y, 100, 0, 1000, 2);
    expect(rects[0]).toMatchObject({ x: 1, w: 98 });
    expect(rects[1]).toMatchObject({ x: 100, w: 1 }); // 0.5 px wide: no gap, 1 px
    expect(rects[2]).toMatchObject({ x: 0, w: 9 }); // cut at the left edge
    expect(rects).toHaveLength(3); // the last is past the right edge
  });
});

describe("binAt and binSpan", () => {
  const bins: Bin[] = [
    { start: 0, end: 10, value: 1 },
    { start: 10, end: 20, value: 2 },
    { start: 30, end: 40, value: 3 },
  ];
  it("finds the bin holding a time, none in a gap", () => {
    expect(binAt(bins, 0)).toBe(0);
    expect(binAt(bins, 10)).toBe(1);
    expect(binAt(bins, 25)).toBe(-1);
    expect(binAt(bins, 40)).toBe(-1);
    expect(binAt(bins, -1)).toBe(-1);
    expect(binAt([{ start: 0, end: 10, value: 1 }, { start: 5, end: 8, value: 2 }], 9)).toBe(0);
  });
  it("names a span with the decimals its length needs", () => {
    expect(binSpan({ start: 72.25, end: 72.5, value: 1 })).toBe("1:12.25–1:12.50");
    expect(binSpan({ start: 60, end: 62, value: 1 })).toBe("1:00.0–1:02.0");
    expect(binSpan({ start: 0, end: 30.1, value: 1 })).toBe("0:00–0:30");
  });
  it("reads the rate's bins from the trace", () => {
    expect(rateBins({ start: [1], end: [2], hz: [4] })).toEqual([{ start: 1, end: 2, value: 4 }]);
    expect(rateBins(undefined)).toEqual([]);
  });
});

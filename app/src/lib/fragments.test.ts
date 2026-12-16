import { describe, expect, it } from "vitest";
import { buffered, fragmentAt, insideOf, plan, spare } from "./fragments";
import type { Fragments } from "./types";

// Five fragments of about a second, as the 240 Hz recordings have.
const index: Fragments = {
  mime: 'video/mp4; codecs="avc1.64002a"',
  init: [0, 823],
  fragments: [
    [0, 823, 1000],
    [1.04, 1000, 2000],
    [2.08, 2000, 3000],
    [3.13, 3000, 4000],
    [4.17, 4000, 5000],
  ],
};

const ranges = (...spans: [number, number][]) => ({
  length: spans.length,
  start: (i: number) => spans[i]![0],
  end: (i: number) => spans[i]![1],
});

describe("fragments", () => {
  it("finds the fragment holding a time", () => {
    expect(fragmentAt(index, -1)).toBe(0);
    expect(fragmentAt(index, 0)).toBe(0);
    expect(fragmentAt(index, 1.039)).toBe(0);
    expect(fragmentAt(index, 1.04)).toBe(1);
    expect(fragmentAt(index, 99)).toBe(4);
    expect(insideOf(index, 1)).toBeCloseTo(1.56);
  });

  it("plans the fragment at the playhead first, then those ahead, skipping what is there", () => {
    expect(plan(index, 1.5, 0, () => false)).toEqual([1]);
    expect(plan(index, 1.5, 2, () => false)).toEqual([1, 2, 3]);
    expect(plan(index, 1.5, 2, (i) => i === 1)).toEqual([2, 3]);
    expect(plan(index, 4.5, 10, () => false)).toEqual([4]);
  });

  it("asks the buffer by a time inside each fragment", () => {
    const b = ranges([1.0, 2.1]);
    expect(buffered(b, insideOf(index, 1))).toBe(true);
    expect(buffered(b, insideOf(index, 2))).toBe(false);
  });

  it("lets go of what lies far from the playhead", () => {
    expect(spare(ranges([0, 100]), 50, 15, 45)).toEqual([
      [0, 35],
      [95, 100],
    ]);
    expect(spare(ranges([40, 60]), 50, 15, 45)).toEqual([]);
  });
});

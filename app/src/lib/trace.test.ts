import { describe, expect, it, vi } from "vitest";
import {
  bucketCount,
  centreOn,
  clampView,
  covers,
  envelopePath,
  fetchSpan,
  follow,
  lowerBound,
  nextRange,
  panBy,
  rateAt,
  TraceModel,
  valueRange,
  visibleRange,
  zoomAbout,
} from "./trace";

describe("view maths", () => {
  it("zooms about a point, keeping it where it is on screen", () => {
    const v = zoomAbout({ t0: 10, t1: 30 }, 15, 0.5, 300);
    expect(v.t1 - v.t0).toBeCloseTo(10);
    // 15 s was a quarter of the way across; it still is.
    expect((15 - v.t0) / (v.t1 - v.t0)).toBeCloseTo(0.25);
  });

  it("stops zooming in at the shortest span and out at the whole video", () => {
    const tight = zoomAbout({ t0: 10, t1: 11 }, 10.5, 0.01, 300);
    expect(tight.t1 - tight.t0).toBeCloseTo(0.5);
    expect(zoomAbout({ t0: 10, t1: 200 }, 100, 10, 300)).toEqual({ t0: 0, t1: 300 });
  });

  it("clamps to the video", () => {
    expect(clampView({ t0: -5, t1: 15 }, 300)).toEqual({ t0: 0, t1: 20 });
    expect(clampView({ t0: 290, t1: 310 }, 300)).toEqual({ t0: 280, t1: 300 });
    expect(clampView({ t0: 0, t1: 50 }, 30)).toEqual({ t0: 0, t1: 30 });
    expect(panBy({ t0: 0, t1: 20 }, -10, 300)).toEqual({ t0: 0, t1: 20 });
    expect(panBy({ t0: 0, t1: 20 }, 10, 300)).toEqual({ t0: 10, t1: 30 });
    expect(centreOn(299, 20, 300)).toEqual({ t0: 280, t1: 300 });
  });

  it("asks for one bucket per pixel", () => {
    expect(bucketCount(812.4)).toBe(812);
    expect(bucketCount(0)).toBe(2);
    expect(bucketCount(Number.NaN)).toBe(2);
  });

  it("fetches a view's width each side at the same resolution", () => {
    const f = fetchSpan({ t0: 100, t1: 110 }, 1000, 300);
    expect(f).toEqual({ t0: 90, t1: 120, px: 3000 });
    const start = fetchSpan({ t0: 0, t1: 10 }, 1000, 300);
    expect(start).toEqual({ t0: 0, t1: 20, px: 2000 });
  });

  it("knows when the data on screen still serves the view", () => {
    const f = fetchSpan({ t0: 100, t1: 110 }, 1000, 300);
    expect(covers(f, { t0: 100, t1: 110 }, 1000, 300)).toBe(true);
    expect(covers(f, { t0: 105, t1: 115 }, 1000, 300)).toBe(true); // panned a little
    expect(covers(f, { t0: 112, t1: 122 }, 1000, 300)).toBe(false); // panned off the margin
    expect(covers(f, { t0: 102, t1: 106 }, 1000, 300)).toBe(false); // zoomed in: too coarse
    expect(covers(null, { t0: 0, t1: 1 }, 1000, 300)).toBe(false);
  });

  it("pages the view along while playing", () => {
    expect(follow({ t0: 0, t1: 20 }, 10, 300)).toEqual({ t0: 0, t1: 20 });
    const next = follow({ t0: 0, t1: 20 }, 19.5, 300);
    expect(next.t0).toBeCloseTo(18.5);
    expect(next.t1 - next.t0).toBeCloseTo(20);
    expect(follow({ t0: 0, t1: 20 }, 299.9, 300)).toEqual({ t0: 280, t1: 300 });
  });
});

describe("rate", () => {
  it("is one over the median interval between nearby inhales", () => {
    const inhales = Array.from({ length: 50 }, (_, i) => i * 0.2); // 5 Hz
    expect(rateAt(inhales, 5)).toBeCloseTo(5);
    expect(rateAt(inhales, 100)).toBeNull();
    expect(lowerBound(inhales, 0.3)).toBe(2);
  });
});

describe("TraceModel", () => {
  it("tells subscribers about view and playhead changes, once each", () => {
    const m = new TraceModel(300, [], 20);
    const seen = vi.fn();
    m.subscribe(seen);
    m.zoom(10, 0.5);
    m.setView(m.view); // unchanged: no call
    m.setPlayhead(4);
    expect(seen.mock.calls).toEqual([["view"], ["playhead"]]);
    m.reset();
    expect(m.view).toEqual({ t0: 0, t1: 300 });
  });

  it("follows the playhead only when asked", () => {
    const m = new TraceModel(300, [], 20);
    m.setPlayhead(50);
    expect(m.view).toEqual({ t0: 0, t1: 20 });
    m.setPlayhead(50, true);
    expect(m.view.t0).toBeLessThan(50);
    expect(m.view.t1).toBeGreaterThan(50);
    m.setPlayhead(400);
    expect(m.playhead).toBe(300);
  });
});

describe("valueRange", () => {
  it("leaves a rare spike out of the vertical range", () => {
    const lo = Array.from({ length: 1000 }, () => -1);
    const hi = Array.from({ length: 1000 }, () => 1);
    hi[500] = 50;
    lo[200] = null as unknown as number;
    const [a, b] = valueRange(lo, hi);
    expect(a).toBeCloseTo(-1.1);
    expect(b).toBeCloseTo(1.1);
  });

  it("falls back for an empty or flat trace", () => {
    expect(valueRange([], [])).toEqual([-1, 1]);
    expect(valueRange([2], [2])).toEqual([1, 3]);
  });
});

describe("visibleRange", () => {
  // A quiet first half (±1) and a loud second half (±10).
  const t = Array.from({ length: 200 }, (_, i) => i);
  const lo = t.map((i) => (i < 100 ? -1 : -10));
  const hi = t.map((i) => (i < 100 ? 1 : 10));

  it("fits the stretch on screen, not the whole video", () => {
    const [a, b] = visibleRange(t, lo, hi, { t0: 10, t1: 60 })!;
    expect(a).toBeCloseTo(-1.1);
    expect(b).toBeCloseTo(1.1);
    expect(visibleRange(t, lo, hi, { t0: 0, t1: 199 })![1]).toBeCloseTo(11);
  });

  it("is null where no bucket falls", () => {
    expect(visibleRange(t, lo, hi, { t0: 300, t1: 400 })).toBeNull();
  });
});

describe("nextRange", () => {
  it("keeps the range for a small change and takes the needed one for a large one", () => {
    expect(nextRange([-1, 1], [-1.1, 0.95])).toEqual([-1, 1]);
    expect(nextRange([-1, 1], [-1, 2])).toEqual([-1, 2]); // the trace would leave the plot
    expect(nextRange([-10, 10], [-1, 1])).toEqual([-1, 1]); // a quiet stretch fills it again
    expect(nextRange([-1, 1], [3, 3])).toEqual([-1, 1]);
  });
});

describe("envelopePath", () => {
  const isSorted = (xs: number[]) => xs.every((x, i) => i === 0 || x >= xs[i - 1]!);

  it("climbs a rising slope and falls down a falling one as one line, no zigzag", () => {
    // Two or three samples per bucket on a slope: the case that read as two lines.
    const t = [0, 1, 2, 3];
    const [xr, yr] = envelopePath(t, [0, 2, 4, 6], [1, 3, 5, 7]);
    expect(yr).toEqual([0, 1, 2, 3, 4, 5, 6, 7]);
    expect(xr).toEqual([0, 0, 1, 1, 2, 2, 3, 3]);
    const [xf, yf] = envelopePath(t, [6, 4, 2, 0], [7, 5, 3, 1]);
    expect(yf).toEqual([7, 6, 5, 4, 3, 2, 1, 0]);
    expect(isSorted(xf)).toBe(true);
  });

  it("goes over a peak and down into a trough without doubling back", () => {
    const [, y] = envelopePath([0, 1, 2, 3, 4], [0, 2, 3, 1, -1], [2, 3, 4, 3, 1]);
    // Up to the peak bucket, then each bucket enters at its top on the way down.
    expect(y).toEqual([0, 2, 2, 3, 3, 4, 3, 1, 1, -1]);
    const steps = y.slice(1).map((v, i) => Math.sign(v! - y[i]!));
    expect(steps.filter((d, i) => i > 0 && d !== 0 && d === -steps[i - 1]! && steps[i - 1] !== 0).length).toBe(1);
  });

  it("is the samples themselves where lo equals hi", () => {
    expect(envelopePath([0, 0.5, 1], [1, 2, 3], [1, 2, 3])).toEqual([
      [0, 0.5, 1],
      [1, 2, 3],
    ]);
  });

  it("keeps a spike one sample wide when far out", () => {
    const n = 1000;
    const t = Array.from({ length: n }, (_, i) => i);
    const lo = new Array(n).fill(-1);
    const hi = new Array(n).fill(1);
    hi[537] = 9;
    const [, y] = envelopePath(t, lo, hi);
    expect(Math.max(...(y as number[]))).toBe(9);
    expect(y.length).toBe(2 * n);
  });

  it("leaves a gap at a null bucket", () => {
    const [x, y] = envelopePath([0, 1, 2], [0, null, 1], [0, null, 2]);
    expect(x).toEqual([0, 1, 2, 2]);
    expect(y).toEqual([0, null, 1, 2]);
  });
});

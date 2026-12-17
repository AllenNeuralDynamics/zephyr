import { describe, expect, it } from "vitest";
import type { DetectorSchema } from "@/lib/types";
import {
  boundText,
  changedText,
  labelCovers,
  labelFetch,
  MARKER_MAX_WINDOW_S,
  nextSelection,
  nextSort,
  paramProblem,
  parseParams,
  parseSeconds,
  pickRows,
  rateBinsOf,
  sortKeys,
  stepKey,
  typedRange,
  walkOrder,
} from "./logic";

type Param = DetectorSchema["params"][number];
const param = (over: Partial<Param>): Param => ({ name: "p", default: 1, gt: null, ge: null, lt: null, le: null, ...over }) as Param;
const schema = { method: "m", params: [param({ name: "a", default: 1, gt: 0 }), param({ name: "b", default: 0.5, gt: 0, lt: 1 })] } as unknown as DetectorSchema;

describe("marks", () => {
  it("cycles unset, include, exclude as Ctrl+E does", () => {
    expect([nextSelection(null), nextSelection("include"), nextSelection("exclude")]).toEqual(["include", "exclude", null]);
  });
});

describe("detector parameters", () => {
  it("words the bounds and checks a typed value against them", () => {
    expect(boundText(param({ gt: 0 }))).toBe("> 0");
    expect(boundText(param({ gt: 0, lt: 1 }))).toBe("(0, 1)");
    expect(boundText(param({ ge: 0, le: 5 }))).toBe("[0, 5]");
    expect(boundText(param({}))).toBe("");
    expect(paramProblem(param({ gt: 0 }), "0")).toBe("must be above 0");
    expect(paramProblem(param({ gt: 0 }), "x")).toBe("not a number");
    expect(paramProblem(param({ gt: 0 }), "")).toBe("give a number");
    expect(paramProblem(param({ gt: 0, lt: 1 }), "0.3")).toBeNull();
  });

  it("parses the card only when every field fits", () => {
    expect(parseParams(schema, { a: "2", b: "0.3" })).toEqual({ a: 2, b: 0.3 });
    expect(parseParams(schema, { a: "2", b: "1" })).toBeNull();
  });

  it("words the parameters off the defaults as the server's `changed` does", () => {
    expect(changedText(schema, { a: 1, b: 0.3 })).toBe("b=0.3");
    expect(changedText(schema, { a: 1 })).toBe("");
    expect(changedText(undefined, { a: 1 })).toBe("");
  });
});

describe("the trace fetch", () => {
  it("keeps a short view's fetch within the marks window, so the marks come with it", () => {
    const f = labelFetch({ t0: 100, t1: 110 }, 800, 600);
    expect(f.t1 - f.t0).toBeLessThanOrEqual(MARKER_MAX_WINDOW_S);
    expect(f.t0).toBeLessThan(100);
    expect(labelCovers(f, { t0: 101, t1: 111 }, 800, 600)).toBe(true);
    // Zoomed far out the old fetch no longer serves: wrong resolution.
    expect(labelCovers(f, { t0: 0, t1: 300 }, 800, 600)).toBe(false);
  });

  it("draws a binned rate as bars about each centre, else inhale to inhale", () => {
    expect(rateBinsOf({ t: [1, 2], hz: [5, 6], binned: true, width: 1 } as never)).toEqual([
      { start: 0.5, end: 1.5, value: 5 },
      { start: 1.5, end: 2.5, value: 6 },
    ]);
    expect(rateBinsOf({ t: [1, 1.25], hz: [4, 4], binned: false, width: 0.5 } as never).map((b) => b.end)).toEqual([1.25, 1.5]);
  });
});

describe("y limits", () => {
  it("takes both limits, or one with the other following the data", () => {
    expect(typedRange(["", ""], [0, 1])).toBeNull();
    expect(typedRange(["-1", "2"], null)).toEqual([-1, 2]);
    expect(typedRange(["2", "1"], null)).toBeNull();
    const [lo, hi] = typedRange(["0", ""], [0, 10])!;
    expect([lo, hi]).toEqual([0, 11.2]);
  });
});

describe("tables", () => {
  it("sorts descending, then ascending, then off, empty values last", () => {
    let s = nextSort(null, "x");
    expect(s).toEqual({ column: "x", desc: true });
    s = nextSort(s, "x");
    expect(s).toEqual({ column: "x", desc: false });
    expect(nextSort(s, "x")).toBeNull();
    const rows = [
      { key: "a", x: 2 },
      { key: "b", x: null },
      { key: "c", x: 5 },
    ];
    expect(sortKeys(rows, { column: "x", desc: true }, (r) => r.x)).toEqual(["c", "a", "b"]);
    expect(sortKeys(rows, { column: "x", desc: false }, (r) => r.x)).toEqual(["a", "c", "b"]);
  });

  it("picks rows with Ctrl and Shift", () => {
    const order = ["a", "b", "c", "d"];
    expect(pickRows(["a"], order, "c", "a", {})).toEqual(["c"]);
    expect(pickRows(["a"], order, "c", "a", { ctrl: true })).toEqual(["a", "c"]);
    expect(pickRows(["a", "c"], order, "c", "a", { ctrl: true })).toEqual(["a"]);
    expect(pickRows(["a"], order, "c", "a", { shift: true })).toEqual(["a", "b", "c"]);
  });

  it("walks the sorted table's order, wrapping round", () => {
    const videos = ["a", "b", "c"].map((key) => ({ key })) as never;
    expect(walkOrder(videos, ["c", "a", "b"])).toEqual(["c", "a", "b"]);
    expect(walkOrder(videos, ["c", "a"])).toEqual(["a", "b", "c"]);
    expect(stepKey(["a", "b", "c"], "c", 1)).toBe("a");
    expect(stepKey(["a", "b", "c"], "a", -1)).toBe("c");
  });

  it("reads a typed time", () => {
    expect([parseSeconds(" 12.5 s"), parseSeconds("x"), parseSeconds("")]).toEqual([12.5, null, null]);
  });
});

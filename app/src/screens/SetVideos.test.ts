import { describe, expect, it } from "vitest";
import type { VideoRow } from "@/lib/types";
import { gridLayout, stepFor, visibleRows } from "./SetVideos";

describe("video grid", () => {
  it("fits as many 170 px columns as the width takes", () => {
    expect(gridLayout(1000, 6, 4 / 3).cols).toBe(5);
    expect(gridLayout(150, 6, 4 / 3).cols).toBe(1);
    const g = gridLayout(1000, 360, 4 / 3);
    expect(g.rows).toBe(72);
    expect(g.imgH).toBe(Math.round(g.cardW * 0.75));
  });

  it("draws only the rows on screen, with one to spare each side", () => {
    const g = gridLayout(1000, 360, 4 / 3);
    const [a, b] = visibleRows(g, 0, 600);
    expect(a).toBe(0);
    expect(b).toBeLessThan(6);
    const [c, d] = visibleRows(g, g.rowH * 40, 600);
    expect(c).toBe(39 - 1);
    expect(d - c).toBeLessThan(8);
    expect(visibleRows(g, g.height, 600)[1]).toBe(72);
  });

  it("opens a predicted video on Breathing, any other on Snout", () => {
    const v = { predicted: true, placed: true } as VideoRow;
    expect(stepFor(v)).toBe("review");
    expect(stepFor({ ...v, predicted: false })).toBe("snout");
  });
});

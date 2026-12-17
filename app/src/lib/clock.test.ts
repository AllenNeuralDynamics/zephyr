import { describe, expect, it } from "vitest";
import { clockOf, LEAD, MEDIA } from "@/mocks/measure";
import { clockProblem, frameAt, seekTime, timeAtFrame, traceTime, videoTime } from "./clock";
import type { Clock } from "./types";

// 100 frames over 10 s of video; trace time 0 is frame 20; 5 frames dropped at t = 3.
const clock: Clock = { duration: 10, frames: 100, t: [0, 1, 2, 3, 3.001, 6], frame: [20, 30, 40, 50, 55, 85] };

describe("clock", () => {
  it("maps trace time to the video's time as frame / frames * duration", () => {
    expect(frameAt(clock, 0)).toBe(20);
    expect(frameAt(clock, 1.5)).toBeCloseTo(35);
    expect(videoTime(clock, 0)).toBeCloseTo(2);
    expect(videoTime(clock, 1.5)).toBeCloseTo(3.5);
    // Past the dropped frames the video is ahead by their time.
    expect(videoTime(clock, 4)).toBeCloseTo(6.5, 2);
  });

  it("maps the video's time back to trace time", () => {
    expect(traceTime(clock, 2)).toBeCloseTo(0);
    expect(traceTime(clock, 3.5)).toBeCloseTo(1.5);
    expect(traceTime(clock, 6.5)).toBeCloseTo(4, 2);
  });

  it("goes there and back for any time", () => {
    for (const t of [0, 0.37, 1, 2.9, 3.5, 5.99]) expect(traceTime(clock, videoTime(clock, t))).toBeCloseTo(t, 6);
    for (const s of [2, 2.37, 4.1, 7, 8.4]) expect(videoTime(clock, traceTime(clock, s))).toBeCloseTo(s, 6);
  });

  it("extends past the ends along the end segments, and keeps the video time inside the video", () => {
    expect(frameAt(clock, -1)).toBeCloseTo(10);
    expect(timeAtFrame(clock, 95)).toBeCloseTo(7);
    expect(videoTime(clock, -5)).toBe(0);
    expect(videoTime(clock, 100)).toBe(10);
  });

  it("seeks to the middle of the frame", () => {
    expect(seekTime(clock, 0)).toBeCloseTo(2.05);
    expect(seekTime(clock, 0.149)).toBeCloseTo(2.15);
    expect(seekTime(clock, 100)).toBeLessThan(10);
  });

  it("says why a clock cannot be used", () => {
    expect(clockProblem(clock)).toBeNull();
    expect(clockProblem(null)).toMatch(/no frame times/);
    expect(clockProblem({ ...clock, t: [0], frame: [0] })).toMatch(/too few/);
    expect(clockProblem({ ...clock, frames: 0 })).toMatch(/length/);
    expect(clockProblem({ ...clock, t: [0, 2, 1, 3, 4, 5] })).toMatch(/order/);
  });

  it("matches the mock video", () => {
    const c = clockOf("806527_span1");
    expect(c.t.length).toBeLessThanOrEqual(2000);
    expect(clockProblem(c)).toBeNull();
    expect(c).toMatchObject(MEDIA);
    expect(videoTime(c, 10)).toBeCloseTo(10 + LEAD, 1);
  });
});

import { describe, expect, it } from "vitest";
import { CropQueue, PLAYING_IN_FLIGHT } from "./crops";

describe("CropQueue", () => {
  it("asks for one frame at a time while the playhead jumps", () => {
    const q = new CropQueue(300);
    expect(q.next(10, 0)).toBe(10);
    expect(q.next(50, 10)).toBeNull(); // one in flight already
    expect(q.loaded(10, 50, 150)).toBe(true);
    expect(q.next(50, 150)).toBe(50);
  });

  it("while playing, keeps several in flight, each ahead by the latency", () => {
    const q = new CropQueue(300);
    q.latency = 0.2;
    const asked: number[] = [];
    let t = 5;
    for (let frame = 0; frame < 30; frame++) {
      t += 1 / 60;
      const next = q.next(t, frame * 16);
      if (next !== null) asked.push(next);
    }
    expect(asked.length).toBe(PLAYING_IN_FLIGHT);
    expect(asked[1]).toBeGreaterThan(5.2); // led by the latency once playing
  });

  it("shows only a frame nearer the playhead than the one shown, and learns the latency", () => {
    const q = new CropQueue(300);
    q.next(1, 0);
    expect(q.loaded(1, 1, 400)).toBe(true);
    expect(q.latency).toBeGreaterThan(0.15);
    q.next(2, 400);
    expect(q.loaded(2, 1.1, 500)).toBe(false); // 1 is nearer 1.1 than 2 is
  });

  it("stays inside the video", () => {
    const q = new CropQueue(3);
    q.latency = 1;
    q.next(2.99, 0);
    expect(q.next(2.995, 16)).toBeNull(); // in flight already, or the same frame
    const r = new CropQueue(3);
    r.latency = 1;
    r.next(2.9, 0);
    r.loaded(2.9, 2.9, 10);
    expect(r.next(2.95, 20)).toBe(3);
  });
});

// Trace time <-> the original video's time, through the server's `Clock` (the
// prediction's frame indices). The client never reads a frame rate from the stream: a
// trace time becomes a frame by interpolating the clock's points, and a frame becomes a
// video time as `frame / frames * duration` (app/PLAN.md, round 2).
import type { Clock } from "./types";
import { lowerBound } from "./trace";

/** Why a clock cannot place the video, or null when it can. */
export function clockProblem(clock: Clock | null): string | null {
  if (!clock) return "This video has no frame times yet";
  if (!(clock.frames > 0) || !(clock.duration > 0)) return "The video's length is unknown";
  if (clock.t.length < 2 || clock.t.length !== clock.frame.length) return "This video has too few frame times";
  for (let i = 1; i < clock.t.length; i++) {
    if (!(clock.t[i]! > clock.t[i - 1]!) || clock.frame[i]! < clock.frame[i - 1]!) return "The video's frame times are out of order";
  }
  return null;
}

/** Linear interpolation of sorted `xs` -> `ys` at `x`, extended past either end along the end segment. */
function interp(xs: readonly number[], ys: readonly number[], x: number): number {
  const n = xs.length;
  let i = lowerBound(xs, x); // first xs[i] >= x
  if (i <= 0) i = 1;
  else if (i >= n) i = n - 1;
  const x0 = xs[i - 1]!;
  const x1 = xs[i]!;
  const y0 = ys[i - 1]!;
  const y1 = ys[i]!;
  if (x1 === x0) return y0;
  return y0 + ((x - x0) / (x1 - x0)) * (y1 - y0);
}

/** The (fractional) frame index shown at trace time `t`. */
export function frameAt(clock: Clock, t: number): number {
  return interp(clock.t, clock.frame, t);
}

/** The trace time of (fractional) frame `f`: the inverse of `frameAt`. */
export function timeAtFrame(clock: Clock, f: number): number {
  return interp(clock.frame, clock.t, f);
}

/** Where the `<video>` element must be for trace time `t`: `frame / frames * duration`, inside the video. */
export function videoTime(clock: Clock, t: number): number {
  const s = (frameAt(clock, t) / clock.frames) * clock.duration;
  return Math.min(Math.max(s, 0), clock.duration);
}

/** The trace time the video shows at its `currentTime` (or a frame's media time) `seconds`. */
export function traceTime(clock: Clock, seconds: number): number {
  return timeAtFrame(clock, (seconds / clock.duration) * clock.frames);
}

/**
 * The time to seek to for trace time `t`: the middle of the frame `t` falls in, so a
 * decoder rounding the time either way still shows that frame.
 */
export function seekTime(clock: Clock, t: number): number {
  const f = Math.floor(frameAt(clock, t) + 1e-6);
  const s = ((f + 0.5) / clock.frames) * clock.duration;
  return Math.min(Math.max(s, 0), Math.max(0, clock.duration - 1e-3));
}

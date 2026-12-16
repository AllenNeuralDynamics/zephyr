// Plays a fragmented MP4 (the server's `Fragments`) through Media Source Extensions: the
// header and only the fragments around the playhead are fetched, by byte range, from
// `/media`. A `<video>` pointed at such a file reads every fragment before its first
// frame, one request each, which through an SSH tunnel takes minutes. The video's own
// timeline is kept (each fragment carries its decode time), so the clock maths of
// `clock.ts` hold as for a file read whole.
import type { Fragments } from "./types";

/** Fragments fetched at once. */
export const MAX_LOADS = 2;
/** Seconds of video kept buffered behind and ahead of the playhead; the rest is let go. */
export const KEEP_BEHIND = 15;
export const KEEP_AHEAD = 45;

type Ranges = { length: number; start(i: number): number; end(i: number): number };

/** The fragment holding video time `s` (the last starting at or before it; the first for earlier times). */
export function fragmentAt(index: Fragments, s: number): number {
  const f = index.fragments;
  let lo = 0;
  let hi = f.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (f[mid]![0] <= s) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

/** A time inside fragment `i` (its middle), to ask the buffer whether it holds it. */
export function insideOf(index: Fragments, i: number): number {
  const f = index.fragments;
  const start = f[i]![0];
  const next = i + 1 < f.length ? f[i + 1]![0] : start + 0.2;
  return (start + next) / 2;
}

export function buffered(ranges: Ranges, t: number): boolean {
  for (let i = 0; i < ranges.length; i++) if (ranges.start(i) <= t && t < ranges.end(i)) return true;
  return false;
}

/** The fragments to have for video time `s` and `ahead` seconds after it, in the order to fetch them, without those `have` says are there. */
export function plan(index: Fragments, s: number, ahead: number, have: (i: number) => boolean): number[] {
  const out: number[] = [];
  const f = index.fragments;
  for (let i = fragmentAt(index, s); i < f.length; i++) {
    if (i > fragmentAt(index, s) && f[i]![0] > s + ahead) break;
    if (!have(i)) out.push(i);
  }
  return out;
}

/** The spans of `ranges` outside `[s - behind, s + ahead]`, to remove from the buffer. */
export function spare(ranges: Ranges, s: number, behind = KEEP_BEHIND, ahead = KEEP_AHEAD): [number, number][] {
  const out: [number, number][] = [];
  const lo = s - behind;
  const hi = s + ahead;
  for (let i = 0; i < ranges.length; i++) {
    const a = ranges.start(i);
    const b = ranges.end(i);
    if (a < lo) out.push([a, Math.min(b, lo)]);
    if (b > hi) out.push([Math.max(a, hi), b]);
  }
  return out;
}

/** Whether this browser can play `index` through Media Source Extensions. */
export function canFeed(index: Fragments): boolean {
  return typeof MediaSource !== "undefined" && MediaSource.isTypeSupported(index.mime);
}

type Op = { run: (sb: SourceBuffer) => void; done?: () => void; retried?: boolean };

/** Feeds one `<video>` the fragments of one video around the time it is asked for. */
export class FragmentFeed {
  private readonly ms = new MediaSource();
  private readonly url: string;
  private sb: SourceBuffer | null = null;
  private ready = false;
  private closed = false;
  private readonly loading = new Map<number, AbortController>();
  private readonly queued = new Set<number>();
  private ops: Op[] = [];
  private current: Op | null = null;
  private target = 0;
  private ahead = 0;

  constructor(
    video: HTMLVideoElement,
    private readonly mediaUrl: string,
    private readonly index: Fragments,
    private readonly duration: number,
    private readonly onError: (why: string) => void,
  ) {
    this.url = URL.createObjectURL(this.ms);
    this.ms.addEventListener("sourceopen", () => void this.open(), { once: true });
    video.src = this.url;
  }

  /** Have the fragment at video time `s` and those starting within `ahead` seconds after it. */
  want(s: number, ahead = 0): void {
    this.target = s;
    this.ahead = ahead;
    this.pump();
  }

  close(): void {
    this.closed = true;
    for (const c of this.loading.values()) c.abort();
    this.loading.clear();
    this.ops = [];
    URL.revokeObjectURL(this.url);
  }

  private fail(why: string): void {
    if (this.closed) return;
    this.close();
    this.onError(why);
  }

  private async fetchRange([start, end]: [number, number], signal: AbortSignal): Promise<ArrayBuffer> {
    const res = await fetch(this.mediaUrl, { headers: { Range: `bytes=${start}-${end - 1}` }, signal });
    if (res.status !== 206) throw new Error(`the server answered ${res.status} to a range`);
    return res.arrayBuffer();
  }

  private async open(): Promise<void> {
    if (this.closed) return;
    let sb: SourceBuffer;
    try {
      sb = this.ms.addSourceBuffer(this.index.mime);
      if (Number.isFinite(this.duration) && this.duration > 0) this.ms.duration = this.duration;
    } catch {
      this.fail("The browser cannot play this video's fragments");
      return;
    }
    this.sb = sb;
    sb.addEventListener("updateend", () => {
      const op = this.current;
      this.current = null;
      op?.done?.();
      this.next();
    });
    const ctrl = new AbortController();
    this.loading.set(-1, ctrl);
    try {
      const init = await this.fetchRange(this.index.init, ctrl.signal);
      if (this.closed) return;
      this.loading.delete(-1);
      this.enqueue({
        run: (b) => b.appendBuffer(init),
        done: () => {
          this.ready = true;
          this.pump();
        },
      });
    } catch {
      if (!ctrl.signal.aborted) this.fail("Could not read the video's header");
    }
  }

  private has(i: number): boolean {
    return this.queued.has(i) || this.loading.has(i) || (!!this.sb && buffered(this.sb.buffered, insideOf(this.index, i)));
  }

  private pump(): void {
    if (this.closed || !this.ready || !this.sb) return;
    const wanted = plan(this.index, this.target, this.ahead, (i) => this.queued.has(i) || buffered(this.sb!.buffered, insideOf(this.index, i)));
    for (const [i, c] of this.loading) {
      if (!wanted.includes(i)) {
        c.abort();
        this.loading.delete(i);
      }
    }
    for (const i of wanted) {
      if (this.loading.size >= MAX_LOADS) break;
      if (!this.has(i)) void this.load(i);
    }
  }

  private async load(i: number): Promise<void> {
    const ctrl = new AbortController();
    this.loading.set(i, ctrl);
    const [, start, end] = this.index.fragments[i]!;
    try {
      const data = await this.fetchRange([start, end], ctrl.signal);
      if (this.closed || this.loading.get(i) !== ctrl) return;
      this.loading.delete(i);
      this.queued.add(i);
      this.enqueue({ run: (b) => b.appendBuffer(data), done: () => this.queued.delete(i) });
      this.trim();
    } catch {
      if (this.loading.get(i) === ctrl) this.loading.delete(i);
      if (!ctrl.signal.aborted && !this.closed) setTimeout(() => this.pump(), 1000); // the link hiccuped: ask again
      return;
    }
    this.pump();
  }

  /** Let go of what lies far from the playhead, so the buffer stays small. */
  private trim(): void {
    if (!this.sb) return;
    for (const [a, b] of spare(this.sb.buffered, this.target)) {
      if (b - a > 0.05) this.enqueue({ run: (sb) => sb.remove(a, b) });
    }
  }

  private enqueue(op: Op): void {
    this.ops.push(op);
    this.next();
  }

  private next(): void {
    const sb = this.sb;
    if (this.closed || !sb || sb.updating || this.current || this.ms.readyState !== "open") return;
    const op = this.ops.shift();
    if (!op) return;
    this.current = op;
    try {
      op.run(sb);
    } catch (e) {
      this.current = null;
      if (e instanceof DOMException && e.name === "QuotaExceededError" && !op.retried) {
        // Full: drop everything but the playhead's neighbourhood and try once more.
        for (const [a, b] of spare(sb.buffered, this.target, 2, 8)) this.ops.unshift({ run: (s) => s.remove(a, b) });
        this.ops.push({ ...op, retried: true });
        this.next();
        return;
      }
      this.fail("The browser could not take the video's fragments");
    }
  }
}

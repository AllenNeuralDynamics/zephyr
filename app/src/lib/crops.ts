// Which cropped frames to ask the server for as the playhead moves. Each frame costs a
// round trip, which through an SSH tunnel is most of its time: while playing, several
// are asked for at once, each ahead of the playhead by the time a frame takes to come.

/** Crop times are rounded to this (seconds); the server answers with the nearest cached frame. */
export const STEP = 1 / 30;
/** Frames asked for at once while playing; one at a time otherwise (only the latest matters). */
export const PLAYING_IN_FLIGHT = 3;
/** A playhead that moved forward by less than this since the last look is playing. */
const PLAY_JUMP = 0.5;

export class CropQueue {
  /** Seconds a frame takes to come (a running mean). */
  latency = 0.15;
  shown = Number.NaN;
  private inFlight = new Map<number, number>(); // time -> when asked (ms)
  private last = Number.NaN;
  private playing = false;

  constructor(private readonly duration: number) {}

  /** The time to ask for now (or null): call on each playhead move and after each load. */
  next(playhead: number, now: number): number | null {
    if (playhead !== this.last) this.playing = playhead > this.last && playhead - this.last < PLAY_JUMP;
    this.last = playhead;
    const playing = this.playing;
    const lead = playing ? this.latency : 0;
    const t = round(Math.min(Math.max(playhead + lead, 0), this.duration));
    if (t === this.shown || this.inFlight.has(t)) return null;
    if (this.inFlight.size >= (playing ? PLAYING_IN_FLIGHT : 1)) return null;
    this.inFlight.set(t, now);
    return t;
  }

  /** A frame came: whether to show it (it is nearer the playhead than the one shown). */
  loaded(t: number, playhead: number, now: number): boolean {
    const asked = this.inFlight.get(t);
    this.inFlight.delete(t);
    if (asked !== undefined) this.latency = 0.8 * this.latency + 0.2 * ((now - asked) / 1000);
    const better = Number.isNaN(this.shown) || Math.abs(t - playhead) <= Math.abs(this.shown - playhead);
    if (better) this.shown = t;
    return better;
  }

  failed(t: number) {
    this.inFlight.delete(t);
  }
}

function round(t: number): number {
  return +(Math.round(t / STEP) * STEP).toFixed(3);
}

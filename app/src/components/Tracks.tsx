import { ChevronDown } from "lucide-react";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";
import { getTrace } from "@/lib/api";
import { type Bin, binAt, binRects, binSpan, rateBins } from "@/lib/bins";
import { formatHz, formatTick, formatValue } from "@/lib/format";

export { PAD_X } from "./trackPointer";
import {
  covers,
  envelopePath,
  type Fetched,
  fetchSpan,
  lowerBound,
  nextRange,
  type TraceModel,
  valueRange,
  visibleRange,
} from "@/lib/trace";
import {
  breathRates,
  layoutTracks,
  type Marks,
  type Measure,
  rateRange,
  type Slot,
  type TrackId,
  windowLabel,
  windowsRange,
} from "@/lib/tracks";
import type { Trace, Windows } from "@/lib/types";
import { countTip, outsideCount } from "./QualityPanel";
import { bindTrackPointer, PAD_X } from "./trackPointer";
import { Button } from "./ui/button";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "./ui/dropdown-menu";
import { Tooltip } from "./ui/tooltip";

/** Bucket count of the whole-video trace the Breathing screen fetches first. */
export const OVERVIEW_PX = 1600;
/** Quiet time after the last view change before `/trace` is asked again (ms). */
const DEBOUNCE = 80;
/** How long the trace's vertical range takes to ease to a new one (ms). */
const EASE = 180;
/** The time axis under the tracks (CSS px). */
export const AXIS = 22;

const ACCENT = "#6CC4FF";
const GOOD = "#4CC98A";
const POOR = "#F0706A";
const TEXT = "#E9ECEF";
const DIM = "#8A9199";
const FAINT = "#5B626A";
const GRID = "#1D2024";
const MONO = "'IBM Plex Mono', ui-monospace, monospace";
const INCRS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200];
/** Height of the strips marking windows beyond the good range (CSS px). */
const STRIP = 4;
/** What a bar wide enough gives up so neighbouring bins read apart (CSS px). */
const BIN_GAP = 2;

/** What each track's plot is padded by at the top and bottom (CSS px). */
const PAD_Y: Record<TrackId, [number, number]> = {
  trace: [22, 8],
  onset: [8, 6],
  rate: [8, 6],
  quality: [10, 8],
};

const pr = () => uPlot.pxRatio || 1;

type Live = { marks: Marks; windows: Windows | null };

/**
 * The tracks' plots, driven imperatively: one uPlot per track, all on the model's view
 * (so their x scales move together), redrawn together once per animation frame. React
 * never renders while panning, zooming or playing.
 */
class TrackStack {
  private plots = new Map<TrackId, { u: uPlot; root: HTMLDivElement }>();
  private axis: uPlot;
  private slots: Slot[] = [];
  private width = 1;
  private data: Trace;
  private y: [number, number];
  private yFrom: [number, number];
  private yTo: [number, number];
  private yStart = 0;
  private raf = 0;
  private timer: ReturnType<typeof setTimeout> | undefined;
  private seq = 0;
  private ctrl: AbortController | null = null;
  private fetched: Fetched;
  private off: () => void;
  private readonly rateY: [number, number];
  private rate: Bin[];
  readonly live: Live;

  constructor(
    private readonly host: HTMLDivElement,
    axisHost: HTMLDivElement,
    private readonly head: HTMLDivElement,
    private readonly model: TraceModel,
    private readonly setName: string,
    private readonly stem: string,
    private readonly overview: Trace,
    live: Live,
  ) {
    this.live = live;
    this.data = overview;
    this.fetched = { t0: 0, t1: model.duration, px: OVERVIEW_PX };
    this.y = this.need();
    this.yFrom = this.y;
    this.yTo = this.y;
    this.rateY = rateRange(breathRates(overview.inhales));
    this.rate = rateBins(overview.rate);
    const xScale: uPlot.Scale = { time: false, auto: false, range: () => [model.view.t0, model.view.t1] };
    const yGrid: uPlot.Axis = {
      show: true,
      size: 0,
      gap: 0,
      ticks: { show: false },
      grid: { stroke: GRID, width: 1 },
      values: (_u, splits) => splits.map(() => ""),
    };
    const base = (id: TrackId, extra: Partial<uPlot.Options>): uPlot.Options => ({
      width: 1,
      height: 1,
      padding: [PAD_Y[id][0], PAD_X, PAD_Y[id][1], PAD_X],
      legend: { show: false },
      cursor: { show: false, drag: { x: false, y: false, setScale: false } },
      select: { show: false, left: 0, top: 0, width: 0, height: 0 },
      series: [{}],
      ...extra,
      scales: { x: xScale, ...extra.scales },
      axes: [{ show: false }, ...(extra.axes ?? [{ show: false }])],
    });

    // The trace: one line through each bucket's min and max (the samples when zoomed
    // in, a filled envelope when far out), its marks, the flagged windows.
    this.make(
      "trace",
      base("trace", {
        scales: { x: xScale, y: { auto: false, range: () => [this.y[0], this.y[1]] } },
        axes: [{ ...yGrid, splits: (_u, _i, min, max) => [0.25, 0.5, 0.75].map((k) => min + (max - min) * k) }],
        series: [{}, { stroke: ACCENT, width: 1.25, points: { size: 3.5, width: 0, fill: ACCENT, stroke: ACCENT } }],
        hooks: { draw: [(u) => this.strip(u), (u) => this.drawMarks(u)] },
      }),
      envelopePath(overview.t, overview.lo, overview.hi),
    );

    // The onset probability, 0 to 1, with the threshold dashed.
    if (overview.onset?.length) {
      this.make(
        "onset",
        base("onset", {
          scales: { x: xScale, y: { auto: false, range: () => [0, 1.04] } },
          axes: [{ ...yGrid, splits: () => [0.5] }],
          series: [{}, { stroke: GOOD, width: 1.2, fill: "rgba(76,201,138,0.15)", fillTo: 0, points: { show: false } }],
          hooks: { draw: [(u) => this.threshold(u)] },
        }),
        [overview.t, overview.onset],
      );
    }

    // The breathing rate (Hz) as bins drawn by hand (a bar per breath, or per bin of
    // breaths zoomed out), on a range fixed per video so its level reads across views.
    this.make(
      "rate",
      base("rate", {
        scales: { x: xScale, y: { auto: false, range: () => this.rateY } },
        axes: [{ ...yGrid, splits: () => rateTicks(this.rateY) }],
        series: [{}, { show: false }],
        hooks: {
          draw: [(u) => this.drawRate(u), (u) => this.yLabels(u, rateTicks(this.rateY), (v) => `${+v.toFixed(1)} Hz`)],
        },
      }),
      [[0, model.duration], [null, null]],
    );

    // One quality measure per window, drawn by hand (a bar per window, coloured by its flag).
    this.make(
      "quality",
      base("quality", {
        scales: { x: xScale, y: { auto: false, range: () => windowsRange(this.live.windows) } },
        series: [{}, { show: false }],
        hooks: { draw: [(u) => this.drawWindows(u)] },
      }),
      [[0, model.duration], [null, null]],
    );

    // The time axis, shared by all.
    this.axis = new uPlot(
      {
        width: 1,
        height: AXIS,
        padding: [0, PAD_X, 0, PAD_X],
        legend: { show: false },
        cursor: { show: false },
        select: { show: false, left: 0, top: 0, width: 0, height: 0 },
        scales: { x: xScale, y: { auto: false, range: () => [0, 1] } },
        axes: [
          {
            stroke: DIM,
            font: `10.5px ${MONO}`,
            size: AXIS,
            gap: 3,
            space: 80,
            incrs: INCRS,
            grid: { show: false },
            ticks: { stroke: "#272B30", width: 1, size: 3 },
            values: (_u, splits, _i, _space, incr) => splits.map((v) => formatTick(v, incr)),
          },
          { show: false },
        ],
        series: [{}, { show: false }],
      },
      [[0, model.duration], [null, null]],
      axisHost,
    );

    this.off = model.subscribe((change) => {
      if (change === "view") {
        this.frame();
        this.schedule();
      } else this.placeHead();
    });
  }

  private make(id: TrackId, opts: uPlot.Options, data: uPlot.AlignedData) {
    const root = document.createElement("div");
    root.style.cssText = "position:absolute;left:0;right:0;display:none";
    root.dataset.track = id;
    this.host.appendChild(root);
    this.plots.set(id, { u: new uPlot(opts, data, root), root });
  }

  has(id: TrackId): boolean {
    return this.plots.has(id);
  }

  private plotWidth(): number {
    return Math.max(1, this.width - 2 * PAD_X);
  }

  private need(): [number, number] {
    return visibleRange(this.data.t, this.data.lo, this.data.hi, this.model.view) ?? valueRange(this.overview.lo, this.overview.hi);
  }

  /** Place the shown tracks in their slots (and hide the rest). */
  layout(slots: Slot[], width: number) {
    this.slots = slots;
    this.width = Math.max(1, width);
    for (const [id, p] of this.plots) {
      const slot = slots.find((s) => s.id === id);
      p.root.style.display = slot ? "" : "none";
      if (!slot) continue;
      p.root.style.top = `${slot.top}px`;
      p.root.style.height = `${slot.height}px`;
      const h = Math.max(1, slot.height);
      if (p.u.width !== this.width || p.u.height !== h) p.u.setSize({ width: this.width, height: h });
    }
    if (this.axis.width !== this.width) this.axis.setSize({ width: this.width, height: AXIS });
    this.commit(performance.now());
    this.schedule();
  }

  /** Redraw without a view change (marks or windows changed). */
  redraw() {
    for (const s of this.slots) {
      const u = this.plots.get(s.id)?.u;
      if (!u) continue;
      // The quality track's range follows its windows: a new measure has other values.
      if (s.id === "quality") {
        const [min, max] = windowsRange(this.live.windows);
        u.setScale("y", { min, max });
      } else u.redraw(false, false);
    }
  }

  // Fetching: the visible span and one span's width each side, after the view has been
  // still for DEBOUNCE ms; the reply to anything but the latest request is dropped.
  private load = () => {
    this.timer = undefined;
    const width = this.plotWidth();
    const duration = this.model.duration;
    if (covers(this.fetched, this.model.view, width, duration)) return;
    const want = fetchSpan(this.model.view, width, duration);
    const n = ++this.seq;
    this.ctrl?.abort();
    this.ctrl = new AbortController();
    getTrace(this.setName, this.stem, want, this.ctrl.signal)
      .then((tr) => {
        if (n !== this.seq) return;
        this.fetched = want;
        this.data = tr;
        this.retarget(performance.now());
        // setData rescales too (both ranges come from the model and `y`), so uPlot
        // recomputes which points are visible; `false` would keep stale indices.
        this.plots.get("trace")?.u.setData(envelopePath(tr.t, tr.lo, tr.hi));
        if (tr.onset?.length) this.plots.get("onset")?.u.setData([tr.t, tr.onset]);
        if (tr.rate) {
          this.rate = rateBins(tr.rate);
          this.plots.get("rate")?.u.redraw(false, false);
        }
        if (this.yTo !== this.y) this.frame();
      })
      .catch(() => undefined); // aborted, or failed: the last data stay on screen
  };

  private schedule() {
    if (this.timer !== undefined) clearTimeout(this.timer);
    this.timer = setTimeout(this.load, DEBOUNCE);
  }

  private retarget(now: number) {
    const next = nextRange(this.yTo, this.need());
    if (next === this.yTo) return;
    this.yFrom = this.y;
    this.yTo = next;
    this.yStart = now;
  }

  // One redraw of every shown track per animation frame: the view's x and the trace's
  // eased y together, so panning while the range eases costs no extra draw.
  private commit = (now: number) => {
    this.raf = 0;
    this.retarget(now);
    const k = Math.min(1, (now - this.yStart) / EASE);
    const e = 1 - (1 - k) ** 3;
    this.y =
      k >= 1 ? this.yTo : [this.yFrom[0] + (this.yTo[0] - this.yFrom[0]) * e, this.yFrom[1] + (this.yTo[1] - this.yFrom[1]) * e];
    const { t0, t1 } = this.model.view;
    for (const s of this.slots) {
      const u = this.plots.get(s.id)?.u;
      if (!u) continue;
      u.batch(() => {
        u.setScale("x", { min: t0, max: t1 });
        if (s.id === "trace") u.setScale("y", { min: this.y[0], max: this.y[1] });
      });
    }
    this.axis.setScale("x", { min: t0, max: t1 });
    this.placeHead();
    if (this.y !== this.yTo) this.frame();
  };

  private frame() {
    if (!this.raf) this.raf = requestAnimationFrame(this.commit);
  }

  placeHead() {
    const { t0, t1 } = this.model.view;
    const x = PAD_X + ((this.model.playhead - t0) / (t1 - t0)) * this.plotWidth();
    const inside = x >= PAD_X - 1 && x <= this.width - PAD_X + 1;
    this.head.style.display = inside ? "" : "none";
    if (inside) this.head.style.transform = `translateX(${x - 0.75}px)`;
  }

  // Draw hooks

  /** Flagged windows: a thin `poor` strip along the trace's bottom edge. */
  private strip(u: uPlot) {
    const ws = this.live.windows?.windows;
    if (!ws?.length) return;
    const { left, top, width, height } = u.bbox;
    const h = STRIP * pr();
    const ctx = u.ctx;
    ctx.save();
    ctx.fillStyle = POOR;
    for (const w of ws) {
      if (!w.outside) continue;
      const a = Math.max(left, u.valToPos(w.start, "x", true));
      const b = Math.min(left + width, u.valToPos(w.end, "x", true));
      if (b > a) ctx.fillRect(a, top + height + 2 * pr(), b - a, h);
    }
    ctx.restore();
  }

  /** Ticks at `times` from `y0` to `y1` (device px); left out when they would merge into a bar. */
  private ticks(u: uPlot, times: readonly number[], y0: number, y1: number, color: string) {
    const { t0, t1 } = this.model.view;
    const i0 = lowerBound(times, t0);
    const i1 = lowerBound(times, t1);
    const r = pr();
    if (i1 <= i0 || u.bbox.width / (i1 - i0) < 3 * r) return;
    const ctx = u.ctx;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5 * r;
    ctx.beginPath();
    for (let i = i0; i < i1; i++) {
      const x = Math.round(u.valToPos(times[i]!, "x", true));
      ctx.moveTo(x, y0);
      ctx.lineTo(x, y1);
    }
    ctx.stroke();
    ctx.restore();
  }

  /** The network's inhales above the trace, or the trace's peaks above and troughs below. */
  private drawMarks(u: uPlot) {
    const r = pr();
    const top = u.bbox.top;
    if (this.live.marks === "peaks") {
      this.ticks(u, this.overview.peaks ?? [], top - 17 * r, top - 7 * r, TEXT);
      const bottom = u.bbox.top + u.bbox.height;
      this.ticks(u, this.overview.troughs ?? [], bottom - 7 * r, bottom + 1 * r, FAINT);
    } else this.ticks(u, this.model.inhales, top - 17 * r, top - 7 * r, TEXT);
  }

  private threshold(u: uPlot) {
    const th = this.overview.threshold;
    if (th === null || th === undefined) return;
    const y = Math.round(u.valToPos(th, "y", true));
    const ctx = u.ctx;
    ctx.save();
    ctx.strokeStyle = FAINT;
    ctx.lineWidth = pr();
    ctx.setLineDash([3 * pr(), 3 * pr()]);
    ctx.beginPath();
    ctx.moveTo(u.bbox.left, y);
    ctx.lineTo(u.bbox.left + u.bbox.width, y);
    ctx.stroke();
    ctx.restore();
  }

  /** Small value labels at the right edge for a track's horizontal grid lines. */
  private yLabels(u: uPlot, values: number[], text: (v: number) => string) {
    const ctx = u.ctx;
    const r = pr();
    ctx.save();
    ctx.font = `${10 * r}px ${MONO}`;
    ctx.fillStyle = FAINT;
    ctx.textAlign = "right";
    ctx.textBaseline = "bottom";
    for (const v of values) {
      const y = u.valToPos(v, "y", true);
      if (y - u.bbox.top < 14 * r) continue; // under the track's label row
      ctx.fillText(text(v), u.bbox.left + u.bbox.width - 2 * r, y - 2 * r);
    }
    ctx.restore();
  }

  /** Bars of `bins` from the plot's bottom up to each value, filled faintly and edged on top in `color(bin)`. */
  private drawBins<B extends Bin>(u: uPlot, bins: readonly B[], color: (b: B) => string, fill: (b: B) => string) {
    const r = pr();
    const { left, top, width, height } = u.bbox;
    const base = top + height;
    const rects = binRects(
      bins,
      (t) => u.valToPos(t, "x", true),
      (v) => u.valToPos(v, "y", true),
      base,
      left,
      left + width,
      BIN_GAP * r,
    );
    const ctx = u.ctx;
    ctx.save();
    ctx.beginPath();
    ctx.rect(left, top, width, height);
    ctx.clip();
    for (const q of rects) {
      const b = bins[q.i]!;
      ctx.fillStyle = fill(b);
      ctx.fillRect(q.x, q.y, q.w, q.h);
      ctx.fillStyle = color(b);
      ctx.fillRect(q.x, q.y - 0.75 * r, q.w, 1.5 * r);
    }
    ctx.restore();
  }

  /** The rate's bins. */
  private drawRate(u: uPlot) {
    this.drawBins(
      u,
      this.rate,
      () => TEXT,
      () => "rgba(233,236,239,0.16)",
    );
  }

  /** The measure per window: the good range as a faint band, a bar per window, flagged ones in `poor` with a strip under them. */
  private drawWindows(u: uPlot) {
    const w = this.live.windows;
    if (!w) return;
    const ctx = u.ctx;
    const r = pr();
    const { left, top, width, height } = u.bbox;
    if (w.good_range) {
      const a = u.valToPos(w.good_range[1], "y", true);
      const b = u.valToPos(w.good_range[0], "y", true);
      ctx.save();
      ctx.beginPath();
      ctx.rect(left, top, width, height);
      ctx.clip();
      ctx.fillStyle = "rgba(76,201,138,0.10)";
      ctx.fillRect(left, a, width, b - a);
      ctx.restore();
    }
    this.drawBins(
      u,
      w.windows,
      (b) => (b.outside ? POOR : ACCENT),
      (b) => (b.outside ? "rgba(240,112,106,0.26)" : "rgba(108,196,255,0.18)"),
    );
    ctx.save();
    ctx.fillStyle = POOR;
    for (const win of w.windows) {
      if (!win.outside) continue;
      const x0 = Math.max(left, u.valToPos(win.start, "x", true));
      const x1 = Math.min(left + width, u.valToPos(win.end, "x", true));
      if (x1 > x0) ctx.fillRect(x0, top + height + 2 * r, Math.max(r, x1 - x0), STRIP * r);
    }
    ctx.restore();
    if (w.good_range) this.yLabels(u, [w.good_range[0], w.good_range[1]], formatValue);
  }

  /** What the pointer is over on the rate or quality track: the bin's span and value; null elsewhere. */
  describe(t: number, y: number): { text: string; top: number } | null {
    const slot = this.slots.find((s) => y >= s.top && y < s.top + s.height);
    if (!slot) return null;
    const bins: readonly Bin[] = slot.id === "rate" ? this.rate : slot.id === "quality" ? (this.live.windows?.windows ?? []) : [];
    const i = binAt(bins, t);
    const b = bins[i];
    if (!b || b.value === null) return null;
    const value = slot.id === "rate" ? formatHz(b.value) : formatValue(b.value);
    return { text: `${binSpan(b)} · ${value}`, top: slot.top + slot.height - 20 };
  }

  destroy() {
    this.off();
    if (this.timer !== undefined) clearTimeout(this.timer);
    if (this.raf) cancelAnimationFrame(this.raf);
    this.seq++;
    this.ctrl?.abort();
    for (const p of this.plots.values()) {
      p.u.destroy();
      p.root.remove();
    }
    this.axis.destroy();
  }
}

/** Two round values inside the rate range, for its grid lines and labels. */
function rateTicks([lo, hi]: [number, number]): number[] {
  const span = hi - lo;
  const step = span > 8 ? 4 : span > 4 ? 2 : span > 2 ? 1 : 0.5;
  const a = Math.ceil((lo + span * 0.15) / step) * step;
  const out: number[] = [];
  for (let v = a; v <= hi - span * 0.12 && out.length < 3; v += step) out.push(+v.toFixed(2));
  return out;
}

export type TracksProps = {
  model: TraceModel;
  setName: string;
  stem: string;
  /** The whole-video trace: shown until the first span arrives, and the source of the marks. */
  overview: Trace;
  /** The tracks to show, top to bottom (`visibleTracks`). */
  shown: TrackId[];
  marks: Marks;
  /** The chosen measure's windows for this video. */
  windows: Windows | null;
  measures: Measure[];
  measure: Measure | undefined;
  onMeasure: (name: string) => void;
};

/**
 * The Breathing screen's stacked tracks on one time axis: the trace, the onset
 * probability, the rate and a quality measure per window. Wheel zooms about the cursor,
 * drag pans, Shift+drag selects a range to zoom to, a click moves the playhead, a
 * double-click shows the whole video; a cursor
 * line and the playhead cross every track.
 */
export function Tracks(props: TracksProps) {
  const { model, setName, stem, overview, shown, marks, windows } = props;
  const box = useRef<HTMLDivElement>(null);
  const host = useRef<HTMLDivElement>(null);
  const axisHost = useRef<HTMLDivElement>(null);
  const head = useRef<HTMLDivElement>(null);
  const hover = useRef<HTMLDivElement>(null);
  const hoverTime = useRef<HTMLSpanElement>(null);
  const hoverValue = useRef<HTMLSpanElement>(null);
  const band = useRef<HTMLDivElement>(null);
  const stack = useRef<TrackStack | null>(null);
  const live = useRef<Live>({ marks, windows });
  const [size, setSize] = useState({ w: 0, h: 0 });

  useLayoutEffect(() => {
    const el = box.current;
    if (!el) return;
    const measure = () => setSize((s) => (s.w === el.clientWidth && s.h === el.clientHeight ? s : { w: el.clientWidth, h: el.clientHeight }));
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const slots = layoutTracks(Math.max(0, size.h - AXIS), shown);

  // The plots, made once per video.
  useEffect(() => {
    if (!host.current || !axisHost.current || !head.current) return;
    const s = new TrackStack(host.current, axisHost.current, head.current, model, setName, stem, overview, live.current);
    stack.current = s;
    return () => {
      s.destroy();
      stack.current = null;
    };
  }, [model, setName, stem, overview]);

  const slotKey = slots.map((s) => `${s.id}:${s.top}:${s.height}`).join(",");
  useEffect(() => {
    stack.current?.layout(slots, size.w);
    // `slotKey` stands for `slots`, a new array each render.
  }, [slotKey, size.w, model, setName, stem, overview]);

  useEffect(() => {
    live.current.marks = marks;
    live.current.windows = windows;
    stack.current?.redraw();
  }, [marks, windows]);

  // Pointer: wheel zooms, drag pans, Shift+drag selects a range, a press without
  // movement moves the playhead (trackPointer.ts).
  useEffect(() => {
    const over = box.current?.querySelector<HTMLDivElement>("[data-over]");
    if (!over) return;
    return bindTrackPointer(over, model, () => ({
      hover: hover.current,
      hoverTime: hoverTime.current,
      hoverValue: hoverValue.current,
      describe: (t, y) => stack.current?.describe(t, y) ?? null,
      band: band.current,
    }));
  }, [model]);

  const plotsH = Math.max(0, size.h - AXIS);
  return (
    <div ref={box} className="chrome absolute inset-0 overflow-hidden" role="img" aria-label="Breathing tracks">
      <div ref={host} className="absolute inset-x-0 top-0" style={{ height: plotsH }} />
      {slots.slice(1).map((s) => (
        <div key={s.id} className="pointer-events-none absolute inset-x-0 border-t border-line" style={{ top: s.top }} />
      ))}
      <div ref={axisHost} className="absolute inset-x-0 border-t border-line" style={{ top: plotsH, height: AXIS }} />
      <div
        ref={band}
        data-band=""
        className="pointer-events-none absolute top-0 left-0 border-x border-accent bg-accent/15"
        style={{ height: plotsH, display: "none" }}
      />
      <div data-over="" className="absolute inset-x-0 top-0 cursor-grab touch-none" style={{ height: plotsH }} />
      <div
        ref={hover}
        className="pointer-events-none absolute top-0 left-0 w-px bg-faint/70"
        style={{ height: plotsH + 4, display: "none" }}
      >
        <span
          ref={hoverTime}
          className="mono absolute left-1 rounded-[3px] bg-raise px-1 text-[10.5px] whitespace-nowrap text-dim"
          style={{ top: plotsH + 3 }}
        />
        <span
          ref={hoverValue}
          data-hover-value=""
          className="mono absolute left-1 rounded-[3px] bg-raise px-1 text-[10.5px] whitespace-nowrap text-text"
          style={{ display: "none" }}
        />
      </div>
      <div
        ref={head}
        className="pointer-events-none absolute top-0 left-0 w-[1.5px] bg-warn will-change-transform"
        style={{ height: plotsH }}
      />
      {slots.map((s) => (
        <TrackLabel key={s.id} slot={s} {...props} />
      ))}
    </div>
  );
}

function TrackLabel({ slot, windows, measures, measure, onMeasure, overview }: TracksProps & { slot: Slot }) {
  const chip = "rounded-[3px] bg-bg/75 px-1 text-[11px] text-dim";
  const style = { top: slot.top + 5 };
  if (slot.id === "trace") return <span className={`pointer-events-none absolute left-2 ${chip}`} style={style}>breathing</span>;
  if (slot.id === "onset")
    return (
      <Tooltip content={overview.threshold !== null ? `Dashed: the threshold, ${formatValue(overview.threshold)}` : null} side="right">
        <span className={`absolute left-2 ${chip}`} style={style}>
          onset probability
        </span>
      </Tooltip>
    );
  if (slot.id === "rate") return <span className={`pointer-events-none absolute left-2 ${chip}`} style={style}>rate, Hz</span>;
  const count = outsideCount(windows);
  const tip = measure ? countTip(measure) : null;
  return (
    <>
      <DropdownMenu modal={false}>
        <DropdownMenuTrigger asChild>
          <Button
            variant="ghost"
            size="none"
            className={`absolute left-2 h-auto gap-1 border-0 ${chip} hover:text-text data-[state=open]:text-text`}
            style={style}
            aria-label="Quality measure"
            title="Choose the measure"
          >
            {measure ? `${measure.label}, ${windowLabel(windows)}` : "quality"}
            <ChevronDown size={12} />
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent className="max-h-[300px] overflow-y-auto">
          {measures.map((m) => (
            <DropdownMenuItem key={m.name} onSelect={() => onMeasure(m.name)}>
              <span className={m.name === measure?.name ? "text-accent" : undefined}>{m.label}</span>
            </DropdownMenuItem>
          ))}
        </DropdownMenuContent>
      </DropdownMenu>
      {count && tip && (
        <Tooltip content={tip} side="left">
          <span className={`absolute right-2 ${chip}`} style={style}>
            <span className={count.outside ? "mono text-poor" : "mono"}>{count.outside}</span> of{" "}
            <span className="mono">{count.total}</span> windows beyond the good range
          </span>
        </Tooltip>
      )}
      {!windows?.good_range && windows && (
        <span className={`pointer-events-none absolute right-2 ${chip}`} style={style}>
          no reference: no good range
        </span>
      )}
    </>
  );
}


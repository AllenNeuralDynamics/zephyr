// The Labels screen's traces on one time axis: the raw sensor with its inhale and exhale
// marks, the processed trace with the breaths out of band circled, and the rate (square
// bins) with the raw amplitude and the out-of-band breaths; the clip's spans shaded on
// all three and editable on the first two. Driven imperatively, as the Measure
// Breathing screen's tracks (Tracks.tsx): one uPlot per track on the shared TraceModel,
// redrawn together once per animation frame, the visible span fetched after the view has
// been still for a moment. React never renders while panning or zooming.
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";
import { getLabelTrace } from "@/lib/api/labels";
import { type Bin, binAt, binRects, binSpan } from "@/lib/bins";
import { formatHz, formatTick, formatValue } from "@/lib/format";
import { envelopePath, type Fetched, lowerBound, nextRange, type TraceModel, visibleRange } from "@/lib/trace";
import type { LabelTrace, Spans } from "@/lib/types";
import type { Limits, LimitName } from "@/stores/labels";
import { bindTrackPointer, PAD_X, timeAt } from "../trackPointer";
import { HIST_MAX_HZ, labelCovers, labelFetch, rateBinsOf, seenRange, typedRange } from "./logic";

type Track = "raw" | "proc" | "rate";
type Kind = "exclude" | "include";
const TRACKS: Track[] = ["raw", "proc", "rate"];
const STRETCH: Record<Track, number> = { raw: 3, proc: 3, rate: 2 };
/** The time axis under the tracks (CSS px). */
export const AXIS = 22;
const DEBOUNCE = 80;
const EASE = 160;

export const COLOURS = {
  raw: "#C9D1D9",
  proc: "#6CC4FF",
  inhale: "#4CC98A",
  exhale: "#F0706A",
  poor: "#F0706A",
  amp: "#B79CFF",
  exclude: "#F2B950",
  include: "#4CC98A",
  text: "#E9ECEF",
  faint: "#5B626A",
  dim: "#8A9199",
  grid: "#1D2024",
  accent: "#6CC4FF",
};
const SPAN_FILL: Record<Kind, string> = { exclude: "rgba(242,185,80,0.16)", include: "rgba(76,201,138,0.12)" };
const MONO = "'IBM Plex Mono', ui-monospace, monospace";
const INCRS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200];
const PAD_Y: Record<Track, [number, number]> = { raw: [20, 6], proc: [20, 6], rate: [20, 6] };
const pr = () => uPlot.pxRatio || 1;

/** What the stack reads from the props at each draw (kept in a ref: no re-make on change). */
export type Live = {
  band: [number, number];
  spans: Spans;
  limits: Limits;
  pending: { t: number; kind: Kind } | null;
};

type Slot = { id: Track; top: number; height: number };
type Ease = { cur: [number, number]; from: [number, number]; to: [number, number]; start: number };
type Drag = { kind: Kind; index: number; side: 0 | 1; span: [number, number]; id: number; moved: boolean };

/** Requests made and frames drawn, for measuring (read in the browser as `window.zephyrLabels`). */
export const trackStats = { fetches: 0, frames: 0 };
declare global {
  interface Window {
    zephyrLabels?: typeof trackStats;
  }
}
if (typeof window !== "undefined") window.zephyrLabels = trackStats;

export function layoutLabelTracks(height: number): Slot[] {
  const total = Math.max(0, Math.floor(height));
  const weight = TRACKS.reduce((a, t) => a + STRETCH[t], 0);
  let top = 0;
  return TRACKS.map((id, i) => {
    const h = i === TRACKS.length - 1 ? total - top : Math.floor((total * STRETCH[id]) / weight);
    const slot = { id, top, height: h };
    top += h;
    return slot;
  });
}

class LabelStack {
  private plots = new Map<Track, { u: uPlot; root: HTMLDivElement }>();
  private axis: uPlot;
  private slots: Slot[] = [];
  private width = 1;
  private data: LabelTrace;
  private rate: Bin[];
  private fetched: Fetched;
  private ease: Record<Track | "amp", Ease>;
  private raf = 0;
  private timer: ReturnType<typeof setTimeout> | undefined;
  private seq = 0;
  private ctrl: AbortController | null = null;
  private off: () => void;
  private drag: Drag | null = null;
  private handles: { el: HTMLDivElement; kind: Kind; index: number; side: 0 | 1 }[] = [];

  constructor(
    private readonly host: HTMLDivElement,
    axisHost: HTMLDivElement,
    private readonly head: HTMLDivElement,
    private readonly edges: HTMLDivElement,
    private readonly model: TraceModel,
    private readonly list: string,
    private readonly key: string,
    overview: LabelTrace,
    private readonly live: Live,
    private readonly onMove: (kind: Kind, index: number, start: number, end: number) => void,
    private readonly onDelete: (t: number) => void,
  ) {
    this.data = overview;
    this.rate = rateBinsOf(overview.rate);
    this.fetched = { t0: 0, t1: model.duration, px: overview.raw.t.length || 1 };
    const now = performance.now();
    const still = (r: [number, number]): Ease => ({ cur: r, from: r, to: r, start: now });
    this.ease = { raw: still(this.need("raw")), proc: still(this.need("proc")), rate: still(this.need("rate")), amp: still(this.need("amp")) };
    const xScale: uPlot.Scale = { time: false, auto: false, range: () => [model.view.t0, model.view.t1] };
    const grid = (splits: number[]): uPlot.Axis => ({
      show: true,
      size: 0,
      gap: 0,
      ticks: { show: false },
      grid: { stroke: COLOURS.grid, width: 1 },
      splits: (_u, _i, min, max) => splits.map((k) => min + (max - min) * k),
      values: (_u, s) => s.map(() => ""),
    });
    const base = (id: Track, extra: Partial<uPlot.Options>): uPlot.Options => ({
      width: 1,
      height: 1,
      padding: [PAD_Y[id][0], PAD_X, PAD_Y[id][1], PAD_X],
      legend: { show: false },
      cursor: { show: false, drag: { x: false, y: false, setScale: false } },
      select: { show: false, left: 0, top: 0, width: 0, height: 0 },
      series: [{}],
      ...extra,
      scales: { x: xScale, y: { auto: false, range: () => this.ease[id].cur } },
      axes: [{ show: false }, grid([0.25, 0.5, 0.75])],
    });
    const trace = (id: "raw" | "proc") =>
      this.make(
        id,
        base(id, {
          series: [{}, { stroke: COLOURS[id], width: 1.25, points: { size: 3.5, width: 0, fill: COLOURS[id], stroke: COLOURS[id] } }],
          hooks: {
            drawClear: [(u) => this.drawSpans(u)],
            draw: [(u) => this.drawMarks(u, id), (u) => this.drawEdges(u), (u) => this.yLabels(u, id)],
          },
        }),
        envelopePath(this.data[id].t, this.data[id].lo, this.data[id].hi),
      );
    trace("raw");
    trace("proc");
    this.make(
      "rate",
      base("rate", {
        series: [{}, { show: false }],
        hooks: {
          drawClear: [(u) => this.drawBand(u), (u) => this.drawSpans(u)],
          draw: [(u) => this.drawRate(u), (u) => this.yLabels(u, "rate")],
        },
      }),
      [[0, model.duration], [null, null]],
    );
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
            stroke: COLOURS.dim,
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
    this.makeHandles();
  }

  private make(id: Track, opts: uPlot.Options, data: uPlot.AlignedData) {
    const root = document.createElement("div");
    root.style.cssText = "position:absolute;left:0;right:0";
    root.dataset.track = id;
    this.host.appendChild(root);
    this.plots.set(id, { u: new uPlot(opts, data, root), root });
  }

  private plotWidth() {
    return Math.max(1, this.width - 2 * PAD_X);
  }

  // ---- y ranges ----

  /** The range a track needs now: the limits typed, else the data in view (eased to). */
  private need(id: Track | "amp"): [number, number] {
    const { t0, t1 } = this.model.view;
    const d = this.data;
    if (id === "raw" || id === "proc") {
      const env = d[id];
      const seen = seenRange(env.t, env.lo, t0, t1);
      const top = seenRange(env.t, env.hi, t0, t1);
      const raw: [number, number] | null = seen && top ? [seen[0], top[1]] : null;
      const typed = typedRange(this.live.limits[id], raw);
      if (typed) return typed;
      const fit = visibleRange(env.t, env.lo, env.hi, this.model.view);
      if (!fit) return this.ease?.[id]?.to ?? [-1, 1];
      const pad = (fit[1] - fit[0]) * 0.08; // room for the marks
      return [fit[0] - pad, fit[1] + pad];
    }
    if (id === "rate") {
      let lo = Infinity;
      let hi = -Infinity;
      for (const b of this.rate) {
        if (b.end < t0 || b.start > t1 || b.value === null) continue;
        lo = Math.min(lo, b.value);
        hi = Math.max(hi, b.value);
      }
      const seen: [number, number] | null = lo <= hi ? [lo, hi] : null;
      const typed = typedRange(this.live.limits.rate, seen);
      if (typed) return typed;
      if (!seen) return [0, 15];
      // At least half a hertz each side: a steady rate would otherwise fill the track with one value.
      const pad = Math.max(0.15 * (hi - lo), 0.5);
      return [Math.max(0, lo - pad), Math.min(HIST_MAX_HZ, hi + pad)];
    }
    const seen = seenRange(d.amplitude.t, d.amplitude.v, t0, t1);
    const typed = typedRange(this.live.limits.amp, seen);
    if (typed) return typed;
    if (!seen) return [0, 1];
    const pad = Math.max(0.15 * (seen[1] - seen[0]), 0.05 * Math.max(Math.abs(seen[0]), Math.abs(seen[1])), 1e-6);
    return [seen[0] - pad, seen[1] + pad];
  }

  private typed(id: LimitName) {
    const l = this.live.limits[id];
    return l[0].trim() !== "" || l[1].trim() !== "";
  }

  private retarget(now: number) {
    for (const id of ["raw", "proc", "rate", "amp"] as const) {
      const e = this.ease[id];
      const want = this.need(id);
      if (this.typed(id)) {
        e.cur = e.from = e.to = want;
        continue;
      }
      const next = nextRange(e.to, want);
      if (next === e.to) continue;
      e.from = e.cur;
      e.to = next;
      e.start = now;
    }
  }

  // ---- layout, drawing ----

  layout(slots: Slot[], width: number) {
    this.slots = slots;
    this.width = Math.max(1, width);
    for (const s of slots) {
      const p = this.plots.get(s.id);
      if (!p) continue;
      p.root.style.top = `${s.top}px`;
      p.root.style.height = `${s.height}px`;
      const h = Math.max(1, s.height);
      if (p.u.width !== this.width || p.u.height !== h) p.u.setSize({ width: this.width, height: h });
    }
    const raw = slots.find((s) => s.id === "raw");
    const proc = slots.find((s) => s.id === "proc");
    if (raw && proc) this.edges.style.height = `${proc.top + proc.height}px`;
    if (this.axis.width !== this.width) this.axis.setSize({ width: this.width, height: AXIS });
    this.commit(performance.now());
    this.schedule();
  }

  /** Redraw without a view change (spans, band, limits, the pending span changed). */
  redraw(remakeHandles = false) {
    if (remakeHandles) this.makeHandles();
    this.retarget(performance.now());
    this.frame();
  }

  private commit = (now: number) => {
    this.raf = 0;
    trackStats.frames += 1;
    this.retarget(now);
    let moving = false;
    for (const id of ["raw", "proc", "rate", "amp"] as const) {
      const e = this.ease[id];
      const k = Math.min(1, (now - e.start) / EASE);
      const f = 1 - (1 - k) ** 3;
      e.cur = k >= 1 ? e.to : [e.from[0] + (e.to[0] - e.from[0]) * f, e.from[1] + (e.to[1] - e.from[1]) * f];
      if (k < 1) moving = true;
    }
    const { t0, t1 } = this.model.view;
    for (const s of this.slots) {
      const u = this.plots.get(s.id)?.u;
      if (!u) continue;
      u.batch(() => {
        u.setScale("x", { min: t0, max: t1 });
        u.setScale("y", { min: this.ease[s.id].cur[0], max: this.ease[s.id].cur[1] });
      });
    }
    this.axis.setScale("x", { min: t0, max: t1 });
    this.placeHead();
    this.placeHandles();
    if (moving) this.frame();
  };

  private frame() {
    if (!this.raf) this.raf = requestAnimationFrame(this.commit);
  }

  placeHead() {
    const { t0, t1 } = this.model.view;
    const x = PAD_X + ((this.model.playhead - t0) / (t1 - t0)) * this.plotWidth();
    const inside = this.model.playhead > 0 && x >= PAD_X - 1 && x <= this.width - PAD_X + 1;
    this.head.style.display = inside ? "" : "none";
    if (inside) this.head.style.transform = `translateX(${x - 0.75}px)`;
  }

  private xOf(t: number) {
    const { t0, t1 } = this.model.view;
    return PAD_X + ((t - t0) / (t1 - t0)) * this.plotWidth();
  }

  /** The spans as drawn now: a span being dragged where it is. */
  private spans(): [Kind, number, [number, number]][] {
    const out: [Kind, number, [number, number]][] = [];
    for (const kind of ["exclude", "include"] as const)
      this.live.spans[kind].forEach((s, i) => {
        const d = this.drag;
        out.push([kind, i, d && d.kind === kind && d.index === i ? d.span : s]);
      });
    return out;
  }

  private drawSpans(u: uPlot) {
    const { left, top, width, height } = u.bbox;
    const ctx = u.ctx;
    ctx.save();
    for (const [kind, , [a, b]] of this.spans()) {
      const x0 = Math.max(left, u.valToPos(a, "x", true));
      const x1 = Math.min(left + width, u.valToPos(b, "x", true));
      if (x1 <= x0) continue;
      ctx.fillStyle = SPAN_FILL[kind];
      ctx.fillRect(x0, top, x1 - x0, height);
    }
    ctx.restore();
  }

  /** The spans' edges (raw and processed: where they are dragged) and the span being started. */
  private drawEdges(u: uPlot) {
    const { left, top, width, height } = u.bbox;
    const r = pr();
    const ctx = u.ctx;
    ctx.save();
    ctx.beginPath();
    ctx.rect(left, top, width, height);
    ctx.clip();
    for (const [kind, , [a, b]] of this.spans()) {
      ctx.fillStyle = COLOURS[kind];
      for (const t of [a, b]) {
        const x = u.valToPos(t, "x", true);
        if (x >= left - 2 * r && x <= left + width + 2 * r) ctx.fillRect(Math.round(x - 1.5 * r), top, 3 * r, height);
      }
    }
    const p = this.live.pending;
    if (p) {
      const x = Math.round(u.valToPos(p.t, "x", true));
      ctx.strokeStyle = COLOURS[p.kind];
      ctx.lineWidth = 2 * r;
      ctx.setLineDash([5 * r, 4 * r]);
      ctx.beginPath();
      ctx.moveTo(x, top);
      ctx.lineTo(x, top + height);
      ctx.stroke();
    }
    ctx.restore();
  }

  /** Inhales (up triangles) and exhales (down) on the trace; on the processed trace the out-of-band inhales circled. */
  private drawMarks(u: uPlot, id: "raw" | "proc") {
    const d = this.data;
    const r = pr();
    const ctx = u.ctx;
    const { left, top, width, height } = u.bbox;
    ctx.save();
    ctx.beginPath();
    ctx.rect(left - 6 * r, top - 6 * r, width + 12 * r, height + 12 * r);
    ctx.clip();
    const size = (id === "raw" ? 4 : 5) * r;
    const tri = (marks: LabelTrace["inhale"], up: boolean, colour: string) => {
      if (!marks) return;
      const ys = marks[id];
      const { t0, t1 } = this.model.view;
      const i0 = lowerBound(marks.t, t0);
      const i1 = lowerBound(marks.t, t1 + 1e-9);
      ctx.fillStyle = colour;
      ctx.beginPath();
      for (let i = i0; i < i1; i++) {
        const x = u.valToPos(marks.t[i]!, "x", true);
        const y = u.valToPos(ys[i]!, "y", true);
        if (up) {
          ctx.moveTo(x, y - size);
          ctx.lineTo(x + size, y + size * 0.8);
          ctx.lineTo(x - size, y + size * 0.8);
        } else {
          ctx.moveTo(x, y + size);
          ctx.lineTo(x + size, y - size * 0.8);
          ctx.lineTo(x - size, y - size * 0.8);
        }
        ctx.closePath();
      }
      ctx.fill();
    };
    tri(d.inhale, true, COLOURS.inhale);
    tri(d.exhale, false, COLOURS.exhale);
    if (id === "proc" && d.flagged.t.length) {
      ctx.strokeStyle = COLOURS.poor;
      ctx.lineWidth = 1.6 * r;
      ctx.beginPath();
      for (let i = 0; i < d.flagged.t.length; i++) {
        const x = u.valToPos(d.flagged.t[i]!, "x", true);
        if (x < left - 10 * r || x > left + width + 10 * r) continue;
        const y = u.valToPos(d.flagged.proc[i]!, "y", true);
        ctx.moveTo(x + 8 * r, y);
        ctx.arc(x, y, 8 * r, 0, 2 * Math.PI);
      }
      ctx.stroke();
    }
    ctx.restore();
  }

  /** The rate band, shaded, its edges dashed. */
  private drawBand(u: uPlot) {
    const { left, top, width, height } = u.bbox;
    const r = pr();
    const [lo, hi] = this.live.band;
    const a = Math.max(top, u.valToPos(hi, "y", true));
    const b = Math.min(top + height, u.valToPos(lo, "y", true));
    const ctx = u.ctx;
    ctx.save();
    if (b > a) {
      ctx.fillStyle = "rgba(108,196,255,0.07)";
      ctx.fillRect(left, a, width, b - a);
    }
    ctx.strokeStyle = COLOURS.faint;
    ctx.lineWidth = r;
    ctx.setLineDash([4 * r, 4 * r]);
    ctx.beginPath();
    for (const v of [lo, hi]) {
      const y = Math.round(u.valToPos(v, "y", true));
      if (y < top || y > top + height) continue;
      ctx.moveTo(left, y);
      ctx.lineTo(left + width, y);
    }
    ctx.stroke();
    ctx.restore();
  }

  /** Rate bars, the amplitude line on its own scale, the out-of-band breaths. */
  private drawRate(u: uPlot) {
    const r = pr();
    const { left, top, width, height } = u.bbox;
    const ctx = u.ctx;
    ctx.save();
    ctx.beginPath();
    ctx.rect(left, top, width, height);
    ctx.clip();
    const rects = binRects(
      this.rate,
      (t) => u.valToPos(t, "x", true),
      (v) => u.valToPos(v, "y", true),
      top + height,
      left,
      left + width,
      2 * r,
    );
    for (const q of rects) {
      ctx.fillStyle = "rgba(108,196,255,0.18)";
      ctx.fillRect(q.x, q.y, q.w, q.h);
      ctx.fillStyle = COLOURS.accent;
      ctx.fillRect(q.x, q.y - 0.75 * r, q.w, 1.5 * r);
    }
    const amp = this.data.amplitude;
    const [alo, ahi] = this.ease.amp.cur;
    const ay = (v: number) => top + (1 - (v - alo) / (ahi - alo || 1)) * height;
    const { t0, t1 } = this.model.view;
    const i0 = Math.max(0, lowerBound(amp.t, t0) - 1);
    const i1 = Math.min(amp.t.length, lowerBound(amp.t, t1) + 1);
    ctx.strokeStyle = COLOURS.amp;
    ctx.lineWidth = 1.5 * r;
    ctx.beginPath();
    let pen = false;
    for (let i = i0; i < i1; i++) {
      const v = amp.v[i];
      if (v === null || v === undefined || !Number.isFinite(v)) {
        pen = false;
        continue;
      }
      const x = u.valToPos(amp.t[i]!, "x", true);
      if (pen) ctx.lineTo(x, ay(v));
      else ctx.moveTo(x, ay(v));
      pen = true;
    }
    ctx.stroke();
    const f = this.data.rate_flags;
    ctx.fillStyle = COLOURS.poor;
    ctx.beginPath();
    for (let i = 0; i < f.t.length; i++) {
      const x = u.valToPos(f.t[i]!, "x", true);
      const y = u.valToPos(Math.min(f.hz[i]!, this.ease.rate.cur[1]), "y", true);
      ctx.moveTo(x + 3.5 * r, y);
      ctx.arc(x, y, 3.5 * r, 0, 2 * Math.PI);
    }
    ctx.fill();
    ctx.restore();
    // The amplitude's values at the left edge, in its colour.
    ctx.save();
    ctx.font = `${10 * r}px ${MONO}`;
    ctx.fillStyle = COLOURS.amp;
    ctx.textAlign = "left";
    ctx.textBaseline = "bottom";
    for (const k of [0.25, 0.75]) {
      const v = alo + (ahi - alo) * k;
      const y = ay(v);
      if (y - top < 14 * r) continue;
      ctx.fillText(formatValue(v), left + 2 * r, y - 2 * r);
    }
    ctx.restore();
  }

  /** The track's values at its grid lines, at the right edge. */
  private yLabels(u: uPlot, id: Track) {
    const [lo, hi] = this.ease[id].cur;
    const ctx = u.ctx;
    const r = pr();
    ctx.save();
    ctx.font = `${10 * r}px ${MONO}`;
    ctx.fillStyle = COLOURS.faint;
    ctx.textAlign = "right";
    ctx.textBaseline = "bottom";
    for (const k of [0.25, 0.5, 0.75]) {
      const v = lo + (hi - lo) * k;
      const y = u.valToPos(v, "y", true);
      if (y - u.bbox.top < 14 * r) continue;
      ctx.fillText(formatValue(v), u.bbox.left + u.bbox.width - 2 * r, y - 2 * r);
    }
    ctx.restore();
  }

  /** What the pointer is over on the rate track: the bin's span and rate. */
  describe(t: number, y: number): { text: string; top: number } | null {
    const slot = this.slots.find((s) => y >= s.top && y < s.top + s.height);
    if (slot?.id !== "rate") return null;
    const b = this.rate[binAt(this.rate, t)];
    if (!b || b.value === null) return null;
    return { text: `${binSpan(b)} · ${formatHz(b.value)}`, top: slot.top + slot.height - 20 };
  }

  // ---- span edges: dragged on the raw and processed tracks ----

  private makeHandles() {
    for (const h of this.handles) h.el.remove();
    this.handles = [];
    for (const kind of ["exclude", "include"] as const)
      this.live.spans[kind].forEach((_, index) => {
        for (const side of [0, 1] as const) {
          const el = document.createElement("div");
          el.dataset.edge = `${kind}:${index}:${side}`;
          el.title = `Drag to move this ${kind} span's ${side ? "end" : "start"}; right-click to delete the span`;
          el.style.cssText = "position:absolute;top:0;bottom:0;width:9px;margin-left:-4.5px;cursor:ew-resize;pointer-events:auto;touch-action:none";
          el.addEventListener("pointerdown", (e) => this.grab(e, kind, index, side));
          el.addEventListener("pointermove", (e) => this.dragTo(e));
          el.addEventListener("pointerup", (e) => this.drop(e, false));
          el.addEventListener("pointercancel", (e) => this.drop(e, true));
          el.addEventListener("contextmenu", (e) => {
            e.preventDefault();
            const s = this.live.spans[kind][index];
            if (s) this.onDelete((s[0] + s[1]) / 2);
          });
          this.edges.appendChild(el);
          this.handles.push({ el, kind, index, side });
        }
      });
    this.placeHandles();
  }

  private placeHandles() {
    for (const h of this.handles) {
      const d = this.drag;
      const s = d && d.kind === h.kind && d.index === h.index ? d.span : this.live.spans[h.kind][h.index];
      if (!s) continue;
      const x = this.xOf(s[h.side]);
      const inside = x >= PAD_X - 4 && x <= this.width - PAD_X + 4;
      h.el.style.display = inside ? "" : "none";
      if (inside) h.el.style.left = `${x}px`;
    }
  }

  private grab(e: PointerEvent, kind: Kind, index: number, side: 0 | 1) {
    if (e.button !== 0) return;
    const s = this.live.spans[kind][index];
    if (!s) return;
    e.stopPropagation();
    (e.currentTarget as HTMLElement).setPointerCapture?.(e.pointerId);
    this.drag = { kind, index, side, span: [s[0], s[1]], id: e.pointerId, moved: false };
  }

  private dragTo(e: PointerEvent) {
    const d = this.drag;
    if (!d || d.id !== e.pointerId) return;
    const { t0, t1 } = this.model.view;
    const t = Math.min(Math.max(0, timeAt(this.edges, e.clientX, t0, t1)), this.model.duration);
    d.span = d.side === 0 ? [t, d.span[1]] : [d.span[0], t];
    d.moved = true;
    for (const p of this.plots.values()) p.u.redraw(false, false);
    this.placeHandles();
  }

  private drop(e: PointerEvent, cancelled: boolean) {
    const d = this.drag;
    if (!d || d.id !== e.pointerId) return;
    this.drag = null;
    if (!cancelled && d.moved && Math.abs(d.span[1] - d.span[0]) > 1e-3) this.onMove(d.kind, d.index, d.span[0], d.span[1]);
    else this.redraw();
  }

  // ---- fetching ----

  /** The visible span (and a margin) after the view has been still; with `force`, now, whatever is held. */
  load = (force = false) => {
    this.timer = undefined;
    const width = this.plotWidth();
    const duration = this.model.duration;
    if (!force && labelCovers(this.fetched, this.model.view, width, duration)) return;
    const want = labelFetch(this.model.view, width, duration);
    const n = ++this.seq;
    this.ctrl?.abort();
    this.ctrl = new AbortController();
    trackStats.fetches += 1;
    const [band_lo, band_hi] = this.live.band;
    getLabelTrace(this.list, this.key, { t0: want.t0, t1: want.t1, px: want.px, band_lo, band_hi }, this.ctrl.signal)
      .then((tr) => {
        if (n !== this.seq) return;
        this.fetched = want;
        this.data = tr;
        this.rate = rateBinsOf(tr.rate);
        this.plots.get("raw")?.u.setData(envelopePath(tr.raw.t, tr.raw.lo, tr.raw.hi));
        this.plots.get("proc")?.u.setData(envelopePath(tr.proc.t, tr.proc.lo, tr.proc.hi));
        this.plots.get("rate")?.u.redraw(false, false);
        this.redraw();
      })
      .catch(() => undefined); // aborted, or failed: the last data stay on screen
  };

  private schedule() {
    if (this.timer !== undefined) clearTimeout(this.timer);
    this.timer = setTimeout(this.load, DEBOUNCE);
  }

  /** The events or spans changed on the server: the span shown is read again now. */
  refresh() {
    if (this.timer !== undefined) clearTimeout(this.timer);
    this.load(true);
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
    for (const h of this.handles) h.el.remove();
    this.axis.destroy();
  }
}

export type LabelTracksProps = Live & {
  model: TraceModel;
  list: string;
  videoKey: string;
  /** The whole video's trace: shown until the first span arrives. */
  overview: LabelTrace;
  /** Bumped when the video's events or spans changed on the server. */
  rev: number;
  onMoveSpan: (kind: Kind, index: number, start: number, end: number) => void;
  onDeleteAt: (t: number) => void;
  /** Where the pointer is over the tracks (s), or null off them. */
  onPointer: (t: number | null) => void;
};

/**
 * The traces and the rate. Wheel zooms about the cursor (Shift: pans), drag pans,
 * Shift+drag zooms to a range, a double-click shows the whole video; a span's edge is
 * dragged to move it, a right-click deletes the span under it.
 */
export function LabelTracks(props: LabelTracksProps) {
  const { model, list, videoKey, overview, rev, band, spans, limits, pending } = props;
  const box = useRef<HTMLDivElement>(null);
  const host = useRef<HTMLDivElement>(null);
  const axisHost = useRef<HTMLDivElement>(null);
  const head = useRef<HTMLDivElement>(null);
  const edges = useRef<HTMLDivElement>(null);
  const hover = useRef<HTMLDivElement>(null);
  const hoverTime = useRef<HTMLSpanElement>(null);
  const hoverValue = useRef<HTMLSpanElement>(null);
  const selBand = useRef<HTMLDivElement>(null);
  const stack = useRef<LabelStack | null>(null);
  const live = useRef<Live>({ band, spans, limits, pending });
  const handlers = useRef(props);
  handlers.current = props;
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

  const plotsH = Math.max(0, size.h - AXIS);
  const slots = layoutLabelTracks(plotsH);

  useEffect(() => {
    if (!host.current || !axisHost.current || !head.current || !edges.current) return;
    const s = new LabelStack(
      host.current,
      axisHost.current,
      head.current,
      edges.current,
      model,
      list,
      videoKey,
      overview,
      live.current,
      (kind, index, start, end) => handlers.current.onMoveSpan(kind, index, start, end),
      (t) => handlers.current.onDeleteAt(t),
    );
    stack.current = s;
    return () => {
      s.destroy();
      stack.current = null;
    };
    // The overview only seeds a new stack; a newer one does not remake it.
  }, [model, list, videoKey]);

  const slotKey = slots.map((s) => `${s.top}:${s.height}`).join(",");
  useEffect(() => {
    stack.current?.layout(slots, size.w);
    // `slotKey` stands for `slots`, a new array each render.
  }, [slotKey, size.w, model, list, videoKey]);

  const spansKey = JSON.stringify(spans);
  useEffect(() => {
    const remake = JSON.stringify(live.current.spans) !== spansKey;
    live.current.band = band;
    live.current.spans = spans;
    live.current.limits = limits;
    live.current.pending = pending;
    stack.current?.redraw(remake);
    // `spansKey` stands for `spans`.
  }, [band, spansKey, limits, pending]);

  const first = useRef(true);
  useEffect(() => {
    if (first.current) {
      first.current = false;
      return;
    }
    stack.current?.refresh();
  }, [rev]);

  useEffect(() => {
    const over = box.current?.querySelector<HTMLDivElement>("[data-over]");
    if (!over) return;
    const off = bindTrackPointer(over, model, () => ({
      hover: hover.current,
      hoverTime: hoverTime.current,
      hoverValue: hoverValue.current,
      describe: (t, y) => stack.current?.describe(t, y) ?? null,
      band: selBand.current,
    }));
    const move = (e: PointerEvent) => handlers.current.onPointer(timeAt(over, e.clientX, model.view.t0, model.view.t1));
    const leave = () => handlers.current.onPointer(null);
    const menu = (e: MouseEvent) => {
      e.preventDefault();
      handlers.current.onDeleteAt(timeAt(over, e.clientX, model.view.t0, model.view.t1));
    };
    over.addEventListener("pointermove", move);
    over.addEventListener("pointerleave", leave);
    over.addEventListener("contextmenu", menu);
    return () => {
      off();
      over.removeEventListener("pointermove", move);
      over.removeEventListener("pointerleave", leave);
      over.removeEventListener("contextmenu", menu);
      handlers.current.onPointer(null);
    };
  }, [model]);

  const chip = "pointer-events-none absolute left-2 flex items-center gap-2 rounded-[3px] bg-bg/75 px-1 text-[11px] text-dim";
  const dot = (c: string, round = true) => <i className={`inline-block h-[7px] w-[7px] ${round ? "rounded-full" : ""}`} style={{ background: c }} />;
  return (
    <div ref={box} className="chrome absolute inset-0 overflow-hidden" role="img" aria-label="Sensor traces">
      <div ref={host} className="absolute inset-x-0 top-0" style={{ height: plotsH }} />
      {slots.slice(1).map((s) => (
        <div key={s.id} className="pointer-events-none absolute inset-x-0 border-t border-line" style={{ top: s.top }} />
      ))}
      <div ref={axisHost} className="absolute inset-x-0 border-t border-line" style={{ top: plotsH, height: AXIS }} />
      <div ref={selBand} className="pointer-events-none absolute top-0 left-0 border-x border-accent bg-accent/15" style={{ height: plotsH, display: "none" }} />
      <div data-over="" className="absolute inset-x-0 top-0 cursor-grab touch-none" style={{ height: plotsH }} />
      <div ref={edges} data-edges="" className="pointer-events-none absolute inset-x-0 top-0" />
      <div ref={hover} className="pointer-events-none absolute top-0 left-0 w-px bg-faint/70" style={{ height: plotsH + 4, display: "none" }}>
        <span ref={hoverTime} className="mono absolute left-1 rounded-[3px] bg-raise px-1 text-[10.5px] whitespace-nowrap text-dim" style={{ top: plotsH + 3 }} />
        <span ref={hoverValue} className="mono absolute left-1 rounded-[3px] bg-raise px-1 text-[10.5px] whitespace-nowrap text-text" style={{ display: "none" }} />
      </div>
      <div ref={head} className="pointer-events-none absolute top-0 left-0 w-[1.5px] bg-warn will-change-transform" style={{ height: plotsH, display: "none" }} />
      {slots.map((s) => (
        <span key={s.id} className={chip} style={{ top: s.top + 4 }}>
          {s.id === "raw" && (
            <>
              <span className="text-text">raw</span>
              <span className="flex items-center gap-1">{dot(COLOURS.inhale)}inhale</span>
              <span className="flex items-center gap-1">{dot(COLOURS.exhale)}exhale</span>
            </>
          )}
          {s.id === "proc" && (
            <>
              <span className="text-text">processed (z)</span>
              <span className="flex items-center gap-1">
                <i className="inline-block h-[8px] w-[8px] rounded-full border-[1.5px] border-poor" />
                out of band
              </span>
            </>
          )}
          {s.id === "rate" && (
            <>
              <span className="text-text">rate (Hz)</span>
              <span className="flex items-center gap-1">{dot(COLOURS.amp, false)}raw amplitude</span>
              <span className="flex items-center gap-1">{dot(COLOURS.poor)}out of band</span>
            </>
          )}
        </span>
      ))}
    </div>
  );
}

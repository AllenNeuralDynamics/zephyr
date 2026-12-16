import { useEffect, useRef } from "react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";
import { getTrace } from "@/lib/api";
import { formatTick } from "@/lib/format";
import {
  covers,
  type Fetched,
  fetchSpan,
  lowerBound,
  nextRange,
  type TraceModel,
  valueRange,
  visibleRange,
} from "@/lib/trace";
import type { Trace, Windows } from "@/lib/types";

/** Bucket count of the whole-video trace the Review screen fetches first. */
export const OVERVIEW_PX = 1600;
/** Quiet time after the last view change before `/trace` is asked again (ms). */
const DEBOUNCE = 80;
/** How long the vertical range takes to ease to a new one (ms). */
const EASE = 180;

const ACCENT = "#6CC4FF";
const POOR = "#F0706A";
/** Height of the strip marking flagged windows (CSS px). */
const STRIP = 4;
const INCRS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200];

export type TraceViewProps = {
  model: TraceModel;
  setName: string;
  stem: string;
  /** The whole-video trace: shown until the first span arrives. */
  overview: Trace;
  windows: Windows | null;
};

/**
 * The trace on uPlot, driven imperatively: React renders the container once; the view,
 * playhead and data are pushed to uPlot as the model changes. A band (min/max per
 * bucket) while a bucket holds several samples, which narrows to a line as the
 * buckets reach single samples. Wheel zooms about the cursor, drag pans, a click moves
 * the playhead, a double-click shows the whole video.
 */
export function TraceView({ model, setName, stem, overview, windows }: TraceViewProps) {
  const box = useRef<HTMLDivElement>(null);
  const plot = useRef<uPlot | null>(null);
  const windowsRef = useRef(windows);

  useEffect(() => {
    windowsRef.current = windows;
    plot.current?.redraw(false, false);
  }, [windows]);

  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const duration = model.duration;

    // The vertical range follows the stretch on screen (`visibleRange`), changing only
    // when it is well off (`nextRange`) and then easing there over EASE ms. `y` is what
    // the plot shows now; `yFrom` → `yTo` the move in progress, started at `yStart`.
    let data: Trace = overview;
    const need = () => visibleRange(data.t, data.lo, data.hi, model.view) ?? valueRange(overview.lo, overview.hi);
    let y = need();
    let yFrom = y;
    let yTo = y;
    let yStart = 0;

    const pr = () => uPlot.pxRatio || 1;

    // Flagged windows: a thin `poor` strip along the plot's bottom edge.
    const shade = (u: uPlot) => {
      const ws = windowsRef.current?.windows;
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
        if (b > a) ctx.fillRect(a, top + height - h, b - a, h);
      }
      ctx.restore();
    };

    // Inhales as ticks above the plot; left out when they would merge into a bar.
    const ticks = (u: uPlot) => {
      const inh = model.inhales;
      const { t0, t1 } = model.view;
      const i0 = lowerBound(inh, t0);
      const i1 = lowerBound(inh, t1);
      const n = i1 - i0;
      const r = pr();
      if (n <= 0 || u.bbox.width / n < 3 * r) return;
      const ctx = u.ctx;
      const y0 = u.bbox.top - 15 * r;
      const y1 = u.bbox.top - 5 * r;
      ctx.save();
      ctx.strokeStyle = "#E9ECEF";
      ctx.lineWidth = 1.5 * r;
      ctx.beginPath();
      for (let i = i0; i < i1; i++) {
        const x = Math.round(u.valToPos(inh[i]!, "x", true));
        ctx.moveTo(x, y0);
        ctx.lineTo(x, y1);
      }
      ctx.stroke();
      ctx.restore();
    };

    const series: uPlot.Series = {
      stroke: ACCENT,
      width: 1.25,
      points: { size: 3.5, width: 0, fill: ACCENT, stroke: ACCENT },
    };
    const opts: uPlot.Options = {
      width: Math.max(1, el.clientWidth),
      height: Math.max(1, el.clientHeight),
      padding: [20, 18, 0, 18], // room for the inhale ticks above, and the edge time labels
      legend: { show: false },
      cursor: { show: false, drag: { x: false, y: false, setScale: false } },
      select: { show: false, left: 0, top: 0, width: 0, height: 0 },
      scales: {
        x: { time: false, auto: false, range: () => [model.view.t0, model.view.t1] },
        y: { auto: false, range: () => [y[0], y[1]] },
      },
      axes: [
        {
          stroke: "#8A9199",
          font: "10.5px 'IBM Plex Mono', ui-monospace, monospace",
          size: 24,
          gap: 4,
          space: 80,
          incrs: INCRS,
          grid: { stroke: "#1D2024", width: 1 },
          ticks: { stroke: "#272B30", width: 1, size: 4 },
          values: (_u, splits, _i, _space, incr) => splits.map((v) => formatTick(v, incr)),
        },
        {
          show: true,
          size: 0,
          gap: 0,
          ticks: { show: false },
          grid: { stroke: "#1D2024", width: 1 },
          splits: (_u, _i, min, max) => [0.25, 0.5, 0.75].map((k) => min + (max - min) * k),
          values: (_u, splits) => splits.map(() => ""),
        },
      ],
      series: [{}, { ...series }, { ...series }],
      bands: [{ series: [2, 1], fill: "rgba(108,196,255,0.32)" }],
      hooks: { draw: [shade, ticks] },
    };

    const u = new uPlot(opts, [overview.t, overview.lo, overview.hi], el);
    plot.current = u;
    const over = u.over;
    over.style.cursor = "grab";

    // The playhead: a DOM line moved with a transform, so playing does not redraw the plot.
    const head = document.createElement("div");
    head.style.cssText =
      "position:absolute;top:-20px;bottom:0;left:0;width:1.5px;background:#F2B950;pointer-events:none;will-change:transform";
    over.appendChild(head);
    const plotWidth = () => u.bbox.width / pr();
    const placeHead = () => {
      const { t0, t1 } = model.view;
      const x = ((model.playhead - t0) / (t1 - t0)) * plotWidth();
      const inside = x >= -1 && x <= plotWidth() + 1;
      head.style.display = inside ? "" : "none";
      if (inside) head.style.transform = `translateX(${x - 0.75}px)`;
    };

    // Fetching: the visible span and one span's width each side, after the view has
    // been still for DEBOUNCE ms; the reply to anything but the latest request is dropped.
    let fetched: Fetched = { t0: 0, t1: duration, px: OVERVIEW_PX };
    let timer: ReturnType<typeof setTimeout> | undefined;
    let seq = 0;
    let ctrl: AbortController | null = null;
    const load = () => {
      timer = undefined;
      const width = plotWidth();
      if (covers(fetched, model.view, width, duration)) return;
      const want = fetchSpan(model.view, width, duration);
      const n = ++seq;
      ctrl?.abort();
      ctrl = new AbortController();
      getTrace(setName, stem, want, ctrl.signal)
        .then((tr) => {
          if (n !== seq) return;
          fetched = want;
          data = tr;
          retarget(performance.now());
          // Rescaling is safe (both ranges come from the model and `y`) and makes uPlot
          // recompute which points are visible; `false` would keep stale indices.
          u.setData([tr.t, tr.lo, tr.hi]);
          if (yTo !== y) frame();
        })
        .catch(() => undefined); // aborted, or failed: the last data stay on screen
    };
    const schedule = () => {
      if (timer !== undefined) clearTimeout(timer);
      timer = setTimeout(load, DEBOUNCE);
    };

    // Start easing towards the range the view needs, when it is well off the current one.
    const retarget = (now: number) => {
      const next = nextRange(yTo, need());
      if (next === yTo) return;
      yFrom = y;
      yTo = next;
      yStart = now;
    };
    // One redraw per animation frame: the view's x and the eased y together, so panning
    // while the range eases costs no extra draw.
    let raf = 0;
    const commit = (now: number) => {
      raf = 0;
      retarget(now);
      const k = Math.min(1, (now - yStart) / EASE);
      const e = 1 - (1 - k) ** 3;
      y = k >= 1 ? yTo : [yFrom[0] + (yTo[0] - yFrom[0]) * e, yFrom[1] + (yTo[1] - yFrom[1]) * e];
      u.batch(() => {
        u.setScale("x", { min: model.view.t0, max: model.view.t1 });
        u.setScale("y", { min: y[0], max: y[1] });
      });
      placeHead();
      if (y !== yTo) frame();
    };
    const frame = () => {
      if (!raf) raf = requestAnimationFrame(commit);
    };

    const off = model.subscribe((change) => {
      if (change === "view") {
        frame();
        schedule();
      } else placeHead();
    });
    placeHead();
    schedule();

    // Wheel: zoom about the cursor; a sideways wheel (or Shift) pans.
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const r = over.getBoundingClientRect();
      const { t0, t1 } = model.view;
      const span = t1 - t0;
      const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? r.width : 1;
      const dx = (e.shiftKey ? e.deltaY : e.deltaX) * unit;
      const dy = e.shiftKey ? 0 : e.deltaY * unit;
      if (Math.abs(dx) > Math.abs(dy)) {
        model.pan((dx / Math.max(1, r.width)) * span);
      } else if (dy !== 0) {
        const at = t0 + ((e.clientX - r.left) / Math.max(1, r.width)) * span;
        model.zoom(at, Math.exp(dy * 0.0015));
      }
    };

    // Drag pans; a press without movement moves the playhead.
    let drag: { x: number; t0: number; t1: number; moved: boolean; id: number } | null = null;
    const onDown = (e: PointerEvent) => {
      if (e.button !== 0) return;
      drag = { x: e.clientX, t0: model.view.t0, t1: model.view.t1, moved: false, id: e.pointerId };
      over.setPointerCapture(e.pointerId);
    };
    const onMove = (e: PointerEvent) => {
      if (!drag || drag.id !== e.pointerId) return;
      const dx = e.clientX - drag.x;
      if (!drag.moved && Math.abs(dx) < 3) return;
      if (!drag.moved) over.style.cursor = "grabbing";
      drag.moved = true;
      const dt = (-dx / Math.max(1, plotWidth())) * (drag.t1 - drag.t0);
      model.setView({ t0: drag.t0 + dt, t1: drag.t1 + dt });
    };
    const onUp = (e: PointerEvent) => {
      if (!drag || drag.id !== e.pointerId) return;
      if (!drag.moved) {
        const r = over.getBoundingClientRect();
        const { t0, t1 } = model.view;
        model.setPlayhead(t0 + ((e.clientX - r.left) / Math.max(1, r.width)) * (t1 - t0));
      }
      drag = null;
      over.style.cursor = "grab";
    };
    const onDouble = () => model.reset();
    over.addEventListener("wheel", onWheel, { passive: false });
    over.addEventListener("pointerdown", onDown);
    over.addEventListener("pointermove", onMove);
    over.addEventListener("pointerup", onUp);
    over.addEventListener("pointercancel", onUp);
    over.addEventListener("dblclick", onDouble);

    const ro = new ResizeObserver(() => {
      const w = Math.max(1, el.clientWidth);
      const h = Math.max(1, el.clientHeight);
      if (w === u.width && h === u.height) return;
      u.setSize({ width: w, height: h });
      placeHead();
      schedule();
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      off();
      if (timer !== undefined) clearTimeout(timer);
      if (raf) cancelAnimationFrame(raf);
      seq++;
      ctrl?.abort();
      over.removeEventListener("wheel", onWheel);
      u.destroy();
      plot.current = null;
    };
  }, [model, setName, stem, overview]);

  return <div ref={box} className="absolute inset-0 overflow-hidden" aria-label="Breathing trace" role="img" />;
}

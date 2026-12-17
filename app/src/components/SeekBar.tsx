import type React from "react";
import { useEffect, useRef } from "react";
import { centreOn, resizeView, selectView, spanView, type TraceModel } from "@/lib/trace";
import { formatTime } from "@/lib/format";
import type { Trace, Windows } from "@/lib/types";
import { THEME } from "@/lib/theme";

/**
 * The overview: the whole video's envelope, a thin `poor` strip under it for the flagged
 * windows, the visible window as a box, and the playhead. Drag across the bar to choose
 * a window (it applies on release), drag the box to move it and its edges to resize it;
 * a click outside the box centres the window (and the playhead) there. Keyboard: arrows
 * move the window, Home and End go to either end, + and − halve and double it.
 */
export function SeekBar({
  model,
  overview,
  windows,
  paint,
  tour,
}: {
  model: TraceModel;
  overview: Pick<Trace, "t" | "lo" | "hi">;
  windows: Windows | null;
  /** Draws more on the static layer (the bar is `w` by `h` CSS px, the video `duration` s long). */
  paint?: (g: CanvasRenderingContext2D, w: number, h: number, duration: number) => void;
  /** Its guided-tour anchor (`data-tour`). */
  tour?: string;
}) {
  const box = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const handle = useRef<HTMLDivElement>(null);
  const head = useRef<HTMLDivElement>(null);

  // The static layer: drawn on resize and when the data change, never while dragging.
  useEffect(() => {
    const el = box.current;
    const cv = canvas.current;
    if (!el || !cv) return;
    const draw = () => {
      const w = el.clientWidth;
      const h = el.clientHeight;
      const dpr = window.devicePixelRatio || 1;
      cv.width = Math.max(1, Math.round(w * dpr));
      cv.height = Math.max(1, Math.round(h * dpr));
      const g = cv.getContext("2d");
      if (!g || w <= 0) return;
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      g.clearRect(0, 0, w, h);
      g.fillStyle = THEME.panel;
      g.beginPath();
      g.roundRect(0, 3, w, h - 6, 3);
      g.fill();
      const d = model.duration || 1;
      // Envelope: min and max per pixel column.
      let lo = Infinity;
      let hi = -Infinity;
      for (let i = 0; i < overview.lo.length; i++) {
        if (overview.lo[i]! < lo) lo = overview.lo[i]!;
        if (overview.hi[i]! > hi) hi = overview.hi[i]!;
      }
      if (Number.isFinite(lo) && hi > lo) {
        const cols = Math.max(1, Math.round(w));
        const cmin = new Float64Array(cols).fill(Infinity);
        const cmax = new Float64Array(cols).fill(-Infinity);
        for (let i = 0; i < overview.t.length; i++) {
          const c = Math.min(cols - 1, Math.max(0, Math.floor((overview.t[i]! / d) * cols)));
          if (overview.lo[i]! < cmin[c]!) cmin[c] = overview.lo[i]!;
          if (overview.hi[i]! > cmax[c]!) cmax[c] = overview.hi[i]!;
        }
        const top = 6;
        const span = h - 16; // leaves room for the strip below
        const y = (v: number) => top + span - ((v - lo) / (hi - lo)) * span;
        g.strokeStyle = "#3A4048";
        g.lineWidth = 1;
        g.beginPath();
        for (let c = 0; c < cols; c++) {
          if (cmax[c]! < cmin[c]!) continue;
          g.moveTo(c + 0.5, y(cmax[c]!));
          g.lineTo(c + 0.5, Math.max(y(cmin[c]!), y(cmax[c]!) + 1));
        }
        g.stroke();
      }
      g.fillStyle = THEME.poor;
      for (const win of windows?.windows ?? []) {
        if (!win.outside) continue;
        const x0 = (win.start / d) * w;
        const x1 = (win.end / d) * w;
        g.fillRect(x0, h - 7, Math.max(1.5, x1 - x0), 2.5);
      }
      paint?.(g, w, h, d);
    };
    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(el);
    return () => ro.disconnect();
  }, [model, overview, windows, paint]);

  // The handle and the playhead follow the model without React.
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const place = () => {
      const w = el.clientWidth;
      const d = model.duration || 1;
      const { t0, t1 } = model.view;
      if (handle.current) {
        handle.current.style.left = `${(t0 / d) * w}px`;
        handle.current.style.width = `${Math.max(4, ((t1 - t0) / d) * w)}px`;
      }
      if (head.current) head.current.style.transform = `translateX(${(model.playhead / d) * w}px)`;
      el.setAttribute("aria-valuenow", String(Math.round(t0)));
      el.setAttribute("aria-valuetext", `${formatTime(t0)} to ${formatTime(t1)}`);
    };
    place();
    const ro = new ResizeObserver(place);
    ro.observe(el);
    const off = model.subscribe(place);
    return () => {
      ro.disconnect();
      off();
    };
  }, [model]);

  const drag = useRef<Gesture | null>(null);
  const band = useRef<HTMLDivElement>(null);
  const timeAt = (clientX: number) => {
    const r = box.current!.getBoundingClientRect();
    return ((clientX - r.left) / Math.max(1, r.width)) * model.duration;
  };
  /** What a press at client x grabs: an edge of the window, the window, or the bar. */
  const partAt = (clientX: number): Gesture["kind"] => {
    const r = box.current!.getBoundingClientRect();
    const d = model.duration || 1;
    const x = clientX - r.left;
    const a = (model.view.t0 / d) * r.width;
    const b = (model.view.t1 / d) * r.width;
    const third = (b - a) / 3;
    if (Math.abs(x - a) <= EDGE && x < a + third) return "start";
    if (Math.abs(x - b) <= EDGE && x > b - third) return "end";
    return x >= a && x <= b ? "move" : "select";
  };
  const showBand = (a: number | null, b = 0) => {
    const el = band.current;
    if (!el) return;
    if (a === null) {
      el.style.display = "none";
      return;
    }
    const w = box.current!.clientWidth;
    const d = model.duration || 1;
    el.style.display = "";
    el.style.left = `${(Math.min(a, b) / d) * w}px`;
    el.style.width = `${(Math.abs(b - a) / d) * w}px`;
  };
  const end = (e: React.PointerEvent<HTMLDivElement>, cancelled: boolean) => {
    const g = drag.current;
    if (!g || g.id !== e.pointerId) return;
    drag.current = null;
    showBand(null);
    if (cancelled || g.kind !== "select") return;
    const t = timeAt(e.clientX);
    if (g.moved) model.setView(selectView(g.anchor, t, model.duration));
    else {
      // A click on the bar: the window centred there, and the playhead with it.
      model.setView(centreOn(t, model.view.t1 - model.view.t0, model.duration));
      model.setPlayhead(t);
    }
  };
  const onKey = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const { t0, t1 } = model.view;
    const span = t1 - t0;
    const d = model.duration;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") model.pan((e.key === "ArrowLeft" ? -1 : 1) * span * (e.shiftKey ? 1 : 0.1));
    else if (e.key === "Home") model.setView({ t0: 0, t1: span });
    else if (e.key === "End") model.setView({ t0: d - span, t1: d });
    else if (e.key === "+" || e.key === "=") model.setView(spanView(model.view, span / 2, d));
    else if (e.key === "-" || e.key === "_") model.setView(spanView(model.view, span * 2, d));
    else return;
    e.preventDefault();
  };

  return (
    <div
      ref={box}
      role="slider"
      tabIndex={0}
      aria-label="Visible window"
      data-tour={tour}
      aria-valuemin={0}
      aria-valuemax={Math.round(model.duration)}
      aria-valuenow={0}
      aria-valuetext=""
      title="Drag across the bar to choose the window; drag the box to move it, its edges to resize it. Arrows move it, + and − resize it"
      className="relative h-[30px] min-w-0 cursor-crosshair touch-none rounded-[3px] outline-none focus-visible:ring-1 focus-visible:ring-accent"
      onKeyDown={onKey}
      onPointerDown={(e) => {
        if (e.button !== 0) return;
        const kind = partAt(e.clientX);
        const t = timeAt(e.clientX);
        drag.current = { kind, id: e.pointerId, x: e.clientX, anchor: t, offset: t - model.view.t0, moved: false };
        e.currentTarget.setPointerCapture(e.pointerId);
      }}
      onPointerMove={(e) => {
        const g = drag.current;
        if (!g || g.id !== e.pointerId) {
          if (!g && box.current) box.current.style.cursor = CURSORS[partAt(e.clientX)];
          return;
        }
        if (!g.moved && Math.abs(e.clientX - g.x) < 3) return;
        g.moved = true;
        const t = timeAt(e.clientX);
        const { t0, t1 } = model.view;
        if (g.kind === "move") model.setView({ t0: t - g.offset, t1: t - g.offset + (t1 - t0) });
        else if (g.kind === "start" || g.kind === "end") model.setView(resizeView(model.view, g.kind, t, model.duration));
        else showBand(g.anchor, t); // the window changes once, on release
      }}
      onPointerUp={(e) => end(e, false)}
      onPointerCancel={(e) => end(e, true)}
      onLostPointerCapture={(e) => end(e, true)}
    >
      <canvas ref={canvas} className="pointer-events-none absolute inset-0 h-full w-full" />
      <div
        ref={handle}
        data-window=""
        className="pointer-events-none absolute top-[3px] bottom-[3px] rounded-[2px] border-x-[3px] border-y-[1.5px] border-accent bg-accent/20"
      />
      <div ref={band} data-band="" className="pointer-events-none absolute top-[3px] bottom-[3px] rounded-[2px] border border-dashed border-accent bg-accent/15" style={{ display: "none" }} />
      <div ref={head} className="pointer-events-none absolute top-0 bottom-0 left-0 w-[1.5px] bg-warn will-change-transform" />
    </div>
  );
}

/** How near an edge of the window a press resizes it (CSS px). */
const EDGE = 6;
const CURSORS = { start: "ew-resize", end: "ew-resize", move: "grab", select: "crosshair" } as const;

/** A press on the bar: what it grabbed, where, and whether it has moved yet. */
type Gesture = { kind: "move" | "start" | "end" | "select"; id: number; x: number; anchor: number; offset: number; moved: boolean };

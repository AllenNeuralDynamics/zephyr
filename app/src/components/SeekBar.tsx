import { useEffect, useRef } from "react";
import { centreOn, type TraceModel } from "@/lib/trace";
import type { Trace, Windows } from "@/lib/types";

/**
 * The whole video at a glance: its envelope, a thin `poor` strip under it for the
 * flagged windows, the visible span as a handle to drag, and the playhead. Clicking outside
 * the handle moves the view (and the playhead) there.
 */
export function SeekBar({ model, overview, windows }: { model: TraceModel; overview: Trace; windows: Windows | null }) {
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
      g.fillStyle = "#15171A";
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
      g.fillStyle = "#F0706A";
      for (const win of windows?.windows ?? []) {
        if (!win.outside) continue;
        const x0 = (win.start / d) * w;
        const x1 = (win.end / d) * w;
        g.fillRect(x0, h - 7, Math.max(1.5, x1 - x0), 2.5);
      }
    };
    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(el);
    return () => ro.disconnect();
  }, [model, overview, windows]);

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

  const drag = useRef<{ offset: number; id: number } | null>(null);
  const timeAt = (clientX: number) => {
    const r = box.current!.getBoundingClientRect();
    return ((clientX - r.left) / Math.max(1, r.width)) * model.duration;
  };

  return (
    <div
      ref={box}
      role="group"
      aria-label="Whole video"
      title="Drag the box to move along the video"
      className="relative h-[30px] min-w-0 cursor-pointer touch-none"
      onPointerDown={(e) => {
        if (e.button !== 0) return;
        const t = timeAt(e.clientX);
        const { t0, t1 } = model.view;
        const span = t1 - t0;
        if (t < t0 || t > t1) {
          model.setView(centreOn(t, span, model.duration));
          model.setPlayhead(t);
        }
        drag.current = { offset: t - model.view.t0, id: e.pointerId };
        e.currentTarget.setPointerCapture(e.pointerId);
      }}
      onPointerMove={(e) => {
        const d = drag.current;
        if (!d || d.id !== e.pointerId) return;
        const span = model.view.t1 - model.view.t0;
        const t0 = timeAt(e.clientX) - d.offset;
        model.setView({ t0, t1: t0 + span });
      }}
      onPointerUp={() => {
        drag.current = null;
      }}
      onPointerCancel={() => {
        drag.current = null;
      }}
    >
      <canvas ref={canvas} className="pointer-events-none absolute inset-0 h-full w-full" />
      <div
        ref={handle}
        className="pointer-events-none absolute top-[3px] bottom-[3px] rounded-[2px] border-[1.5px] border-accent bg-accent/20"
      />
      <div ref={head} className="pointer-events-none absolute top-0 bottom-0 left-0 w-[1.5px] bg-warn will-change-transform" />
    </div>
  );
}

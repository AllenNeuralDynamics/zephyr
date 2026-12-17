// A guided tour (app/README.md, "Tours"): the page dims but for a cut-out around the
// stop's element (`data-tour`), with a popover beside it. Next / Back / Skip tour, the
// arrow keys, Escape to skip. A stop whose element is not on screen is skipped; the
// cut-out follows its element as the window resizes or a panel scrolls.
import { useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { cn } from "@/lib/utils";
import type { TourStop } from "@/tours";
import { Button } from "../ui/button";

type Box = { left: number; top: number; width: number; height: number };
type Size = { w: number; h: number };
export type Side = "below" | "above" | "right" | "left" | "over";

/** Space around the element inside the cut-out, between the cut-out and the popover, and kept from the window's edge. */
const PAD = 4;
const GAP = 12;
const EDGE = 8;
const WIDTH = 300;

/** How a tour ended: the last stop's Done, Skip tour or Escape, or nothing of it on screen. */
export type TourEnd = "done" | "skipped" | "empty";

/** The element a stop points at, when it is on screen (laid out with a size). */
export function anchorOf(name: string): HTMLElement | null {
  const el = document.querySelector<HTMLElement>(`[data-tour="${name}"]`);
  if (!el) return null;
  const r = el.getBoundingClientRect();
  return r.width > 0 || r.height > 0 ? el : null;
}

/** Indices of the stops whose element is on screen. */
export function shownStops(stops: TourStop[]): number[] {
  return stops.flatMap((s, i) => (anchorOf(s.anchor) ? [i] : []));
}

const reducedMotion = () => !!window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

/**
 * Where the popover goes for a cut-out *hole*: below it if it fits, else above, else to
 * its right or left, else over its lower part; kept inside the window. `arrow` is the
 * pointer's offset along the popover's edge facing the hole.
 */
export function placePopover(hole: Box, size: Size, view: Size): { left: number; top: number; side: Side; arrow: number } {
  const x = (v: number) => Math.max(EDGE, Math.min(view.w - size.w - EDGE, v));
  const y = (v: number) => Math.max(EDGE, Math.min(view.h - size.h - EDGE, v));
  const cx = hole.left + hole.width / 2;
  const cy = hole.top + hole.height / 2;
  const bottom = hole.top + hole.height;
  const right = hole.left + hole.width;
  const along = (centre: number, start: number, length: number) => Math.max(16, Math.min(length - 16, centre - start));
  if (bottom + GAP + size.h <= view.h - EDGE) {
    const left = x(cx - size.w / 2);
    return { left, top: bottom + GAP, side: "below", arrow: along(cx, left, size.w) };
  }
  if (hole.top - GAP - size.h >= EDGE) {
    const left = x(cx - size.w / 2);
    return { left, top: hole.top - GAP - size.h, side: "above", arrow: along(cx, left, size.w) };
  }
  if (right + GAP + size.w <= view.w - EDGE) {
    const top = y(cy - size.h / 2);
    return { left: right + GAP, top, side: "right", arrow: along(cy, top, size.h) };
  }
  if (hole.left - GAP - size.w >= EDGE) {
    const top = y(cy - size.h / 2);
    return { left: hole.left - GAP - size.w, top, side: "left", arrow: along(cy, top, size.h) };
  }
  return { left: x(cx - size.w / 2), top: y(bottom - size.h - 2 * GAP), side: "over", arrow: 0 };
}

const ARROW: Record<Exclude<Side, "over">, (at: number) => React.CSSProperties> = {
  below: (at) => ({ top: -6, left: at - 5, transform: "rotate(45deg)" }),
  above: (at) => ({ bottom: -6, left: at - 5, transform: "rotate(225deg)" }),
  right: (at) => ({ left: -6, top: at - 5, transform: "rotate(-45deg)" }),
  left: (at) => ({ right: -6, top: at - 5, transform: "rotate(135deg)" }),
};

export function Tour({ stops, onClose }: { stops: TourStop[]; onClose: (end: TourEnd) => void }) {
  const [index, setIndex] = useState<number | null>(null);
  const [hole, setHole] = useState<Box | null>(null);
  const [view, setView] = useState<Size>({ w: window.innerWidth, h: window.innerHeight });
  const [size, setSize] = useState<Size>({ w: WIDTH, h: 140 });
  const pop = useRef<HTMLDivElement>(null);
  const next = useRef<HTMLButtonElement>(null);
  const close = useRef(onClose);
  close.current = onClose;
  const id = useId();

  // The first stop on screen; none: the tour closes.
  useLayoutEffect(() => {
    const first = shownStops(stops)[0];
    if (first === undefined) close.current("empty");
    else setIndex(first);
  }, [stops]);

  const move = (by: 1 | -1) => {
    if (index === null) return;
    const shown = shownStops(stops);
    const to = by > 0 ? shown.find((i) => i > index) : shown.findLast((i) => i < index);
    if (to !== undefined) setIndex(to);
    else if (by > 0) close.current("done");
  };
  const moveRef = useRef(move);
  moveRef.current = move;

  // Follow the element (resize, scroll, a panel opening); one gone moves to the next stop on screen.
  useEffect(() => {
    if (index === null) return;
    const frame = window.requestAnimationFrame ?? ((f: FrameRequestCallback) => window.setTimeout(() => f(0), 16));
    const cancel = window.cancelAnimationFrame ?? window.clearTimeout;
    let last = "";
    let handle = 0;
    const tick = () => {
      const el = anchorOf(stops[index]!.anchor);
      if (!el) {
        const shown = shownStops(stops);
        const to = shown.find((i) => i > index) ?? shown.findLast((i) => i < index);
        if (to === undefined) close.current("empty");
        else setIndex(to);
        return;
      }
      const r = el.getBoundingClientRect();
      const key = [r.left, r.top, r.width, r.height, window.innerWidth, window.innerHeight].map(Math.round).join(",");
      if (key !== last) {
        last = key;
        // Inside the window by 2 px, so the ring shows round an element at its edge.
        const left = Math.max(2, r.left - PAD);
        const top = Math.max(2, r.top - PAD);
        const right = Math.min(window.innerWidth - 2, r.right + PAD);
        const bottom = Math.min(window.innerHeight - 2, r.bottom + PAD);
        setHole({ left, top, width: Math.max(0, right - left), height: Math.max(0, bottom - top) });
        setView({ w: window.innerWidth, h: window.innerHeight });
      }
      handle = frame(tick);
    };
    tick();
    return () => cancel(handle);
  }, [index, stops]);

  // A new stop: brought into view (in a panel that scrolls), and Next focused.
  useEffect(() => {
    if (index === null) return;
    const el = anchorOf(stops[index]!.anchor);
    if (el) {
      const r = el.getBoundingClientRect();
      if (r.top < 0 || r.left < 0 || r.bottom > window.innerHeight || r.right > window.innerWidth)
        el.scrollIntoView({ block: "nearest", inline: "nearest", behavior: reducedMotion() ? "auto" : "smooth" });
    }
    next.current?.focus({ preventScroll: true });
  }, [index, stops]);

  // The popover's own size, for placing it.
  useLayoutEffect(() => {
    const el = pop.current;
    if (!el || !el.offsetWidth) return;
    setSize((s) => (s.w === el.offsetWidth && s.h === el.offsetHeight ? s : { w: el.offsetWidth, h: el.offsetHeight }));
  });

  // Focus back where it was when the tour ends.
  useEffect(() => {
    const before = document.activeElement;
    return () => {
      if (before instanceof HTMLElement && before.isConnected) before.focus({ preventScroll: true });
    };
  }, []);

  // The tour's keys come first; the screen's own wait until it ends.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      e.stopPropagation();
      if (e.key === "Escape") close.current("skipped");
      else if (e.key === "ArrowRight" || e.key === "ArrowDown") moveRef.current(1);
      else if (e.key === "ArrowLeft" || e.key === "ArrowUp") moveRef.current(-1);
      else if (e.key === "Enter" || e.key === " ") {
        const t = e.target;
        if (t instanceof HTMLButtonElement && pop.current?.contains(t)) t.click();
        else moveRef.current(1);
      } else if (e.key === "Tab") {
        const buttons = [...(pop.current?.querySelectorAll<HTMLButtonElement>("button:not(:disabled)") ?? [])];
        if (!buttons.length) return;
        const at = buttons.indexOf(document.activeElement as HTMLButtonElement);
        buttons[(at + (e.shiftKey ? -1 : 1) + buttons.length) % buttons.length]!.focus();
      } else return;
      e.preventDefault();
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, []);

  if (index === null) return null;
  const stop = stops[index]!;
  const shown = shownStops(stops);
  const at = shown.indexOf(index);
  const first = !shown.some((i) => i < index);
  const last = !shown.some((i) => i > index);
  const place = hole ? placePopover(hole, size, view) : null;
  const glide = "motion-safe:transition-[left,top,width,height] motion-safe:duration-200 motion-safe:ease-out";

  return createPortal(
    <div className="fixed inset-0 z-[70]" data-tour-overlay="">
      {/* Holds the page still: a click outside the popover does nothing. */}
      <div className="absolute inset-0" onPointerDown={(e) => e.preventDefault()} onClick={(e) => e.stopPropagation()} />
      {hole && (
        <div
          aria-hidden
          className={cn("pointer-events-none fixed rounded-[6px]", glide)}
          style={{ ...hole, boxShadow: "0 0 0 9999px rgba(5,6,7,0.58), 0 0 0 2px var(--accent)" }}
        />
      )}
      <div
        ref={pop}
        role="dialog"
        aria-modal="true"
        aria-labelledby={`${id}-title`}
        aria-describedby={`${id}-body`}
        className={cn(
          "chrome fixed w-[300px] rounded-lg border border-[#343a41] bg-raise px-3.5 pt-3 pb-2.5 text-text shadow-[0_12px_32px_rgba(0,0,0,0.5)]",
          glide,
        )}
        style={place ? { left: place.left, top: place.top } : { left: 0, top: 0, visibility: "hidden" }}
      >
        {place && place.side !== "over" && (
          <i
            aria-hidden
            className="absolute h-[10px] w-[10px] border-t border-l border-[#343a41] bg-raise"
            style={ARROW[place.side](place.arrow)}
          />
        )}
        <h4 id={`${id}-title`} className="m-0 mb-1 text-[13px] font-semibold">
          {stop.title}
        </h4>
        <p id={`${id}-body`} className="m-0 mb-2.5 text-[12.5px] leading-[1.45] text-[#C3C9CF]">
          {stop.body}
        </p>
        <div className="flex items-center gap-1.5">
          <span className="mr-auto flex items-center gap-2">
            <span aria-hidden className="flex gap-1">
              {shown.map((i) => (
                <i key={i} className={cn("h-[6px] w-[6px] rounded-full", i === index ? "bg-accent" : "bg-[#3a4048]")} />
              ))}
            </span>
            <span className="mono text-[11px] text-faint">
              {at + 1} of {shown.length}
            </span>
          </span>
          <Button size="sm" variant="ghost" onClick={() => close.current("skipped")}>
            Skip tour
          </Button>
          <Button size="sm" disabled={first} onClick={() => move(-1)}>
            Back
          </Button>
          <Button ref={next} size="sm" variant="primary" onClick={() => move(1)}>
            {last ? "Done" : "Next"}
          </Button>
        </div>
      </div>
    </div>,
    document.body,
  );
}

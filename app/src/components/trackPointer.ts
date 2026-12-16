// The tracks' pointer: wheel zooms about the cursor (Shift: pans), drag pans, Shift+drag
// selects a range to zoom to, a press without movement moves the playhead, a
// double-click shows the whole video. Kept apart from the plots (uPlot) so it can be
// tested on a plain element.
import { formatTick } from "@/lib/format";
import { selectView, type TraceModel } from "@/lib/trace";

/** Every plot's left and right padding (CSS px): the same, so one x maps to one time on all. */
export const PAD_X = 14;

/** The trace time under a client x, for an element spanning the tracks' width. */
export function timeAt(el: HTMLElement, clientX: number, t0: number, t1: number): number {
  const r = el.getBoundingClientRect();
  const w = Math.max(1, r.width - 2 * PAD_X);
  return t0 + ((clientX - r.left - PAD_X) / w) * (t1 - t0);
}

export type TrackPointerParts = {
  /** The cursor line, and its time label. */
  hover: HTMLElement | null;
  hoverTime: HTMLElement | null;
  /** A label on the cursor line for what it is over, placed at `describe`'s `top` (px from the element's top). */
  hoverValue?: HTMLElement | null;
  describe?: (t: number, y: number) => { text: string; top: number } | null;
  /** The band a Shift+drag shows over the tracks. */
  band: HTMLElement | null;
};

type Drag = { x: number; t0: number; t1: number; moved: boolean; id: number; select: boolean; anchor: number };

/** Listen on `over`; returns the function that stops listening. */
export function bindTrackPointer(over: HTMLElement, model: TraceModel, parts: () => TrackPointerParts): () => void {
  let lastX: number | null = null;
  let lastY: number | null = null;
  let drag: Drag | null = null;

  const showHover = (clientX: number | null, clientY: number | null = lastY) => {
    lastX = clientX;
    lastY = clientY;
    const { hover: h, hoverTime, hoverValue, describe } = parts();
    if (!h) return;
    if (clientX === null) {
      h.style.display = "none";
      return;
    }
    const r = over.getBoundingClientRect();
    const x = clientX - r.left;
    if (x < PAD_X || x > r.width - PAD_X) {
      h.style.display = "none";
      return;
    }
    h.style.display = "";
    h.style.transform = `translateX(${x - 0.5}px)`;
    const { t0, t1 } = model.view;
    const t = timeAt(over, clientX, t0, t1);
    if (hoverTime) hoverTime.textContent = formatTick(t, (t1 - t0) / 10 < 1 ? 0.01 : 1);
    if (hoverValue) {
      const said = clientY !== null && describe ? describe(t, clientY - r.top) : null;
      hoverValue.style.display = said ? "" : "none";
      if (said) {
        hoverValue.textContent = said.text;
        hoverValue.style.top = `${said.top}px`;
        // Kept inside the tracks: to the cursor's left near the right edge.
        hoverValue.style.transform = x > r.width / 2 ? "translateX(calc(-100% - 8px))" : "";
      }
    }
  };

  /** The selection band between two client xs (kept inside the plots), or none. */
  const showBand = (a: number | null, b = 0) => {
    const band = parts().band;
    if (!band) return;
    if (a === null) {
      band.style.display = "none";
      return;
    }
    const r = over.getBoundingClientRect();
    const clip = (x: number) => Math.min(Math.max(x - r.left, PAD_X), r.width - PAD_X);
    const x0 = clip(Math.min(a, b));
    const x1 = clip(Math.max(a, b));
    band.style.display = "";
    band.style.left = `${x0}px`;
    band.style.width = `${Math.max(1, x1 - x0)}px`;
  };

  const onWheel = (e: WheelEvent) => {
    e.preventDefault();
    const r = over.getBoundingClientRect();
    const { t0, t1 } = model.view;
    const span = t1 - t0;
    const w = Math.max(1, r.width - 2 * PAD_X);
    const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? w : 1;
    const dx = (e.shiftKey ? e.deltaY : e.deltaX) * unit;
    const dy = e.shiftKey ? 0 : e.deltaY * unit;
    if (Math.abs(dx) > Math.abs(dy)) model.pan((dx / w) * span);
    else if (dy !== 0) model.zoom(timeAt(over, e.clientX, t0, t1), Math.exp(dy * 0.0015));
    showHover(e.clientX, e.clientY);
  };
  const onDown = (e: PointerEvent) => {
    if (e.button !== 0) return;
    const { t0, t1 } = model.view;
    drag = { x: e.clientX, t0, t1, moved: false, id: e.pointerId, select: e.shiftKey, anchor: timeAt(over, e.clientX, t0, t1) };
    over.setPointerCapture?.(e.pointerId);
  };
  const onMove = (e: PointerEvent) => {
    if (!drag || drag.id !== e.pointerId) {
      showHover(e.clientX, e.clientY);
      return;
    }
    const dx = e.clientX - drag.x;
    if (!drag.moved && Math.abs(dx) < 3) return;
    if (!drag.moved) {
      over.style.cursor = drag.select ? "col-resize" : "grabbing";
      if (!drag.select) showHover(null);
    }
    drag.moved = true;
    if (drag.select) {
      // Only the band follows the pointer; the view changes once, on release.
      showBand(drag.x, e.clientX);
      showHover(e.clientX);
      return;
    }
    const w = Math.max(1, over.clientWidth - 2 * PAD_X);
    const dt = (-dx / w) * (drag.t1 - drag.t0);
    model.setView({ t0: drag.t0 + dt, t1: drag.t1 + dt });
  };
  const finish = (e: PointerEvent, cancelled: boolean) => {
    if (!drag || drag.id !== e.pointerId) return;
    const d = drag;
    drag = null;
    showBand(null);
    over.style.cursor = "grab";
    if (!cancelled) {
      if (!d.moved) model.setPlayhead(timeAt(over, e.clientX, model.view.t0, model.view.t1));
      else if (d.select) model.setView(selectView(d.anchor, timeAt(over, e.clientX, d.t0, d.t1), model.duration));
    }
    showHover(e.clientX);
  };
  const onUp = (e: PointerEvent) => finish(e, false);
  const onCancel = (e: PointerEvent) => finish(e, true);
  const onKey = (e: KeyboardEvent) => {
    if (e.key !== "Escape" || !drag?.select) return;
    drag = null; // a selection let go of: nothing changes
    showBand(null);
    over.style.cursor = "grab";
  };
  const onLeave = () => {
    if (!drag) showHover(null);
  };
  const onDouble = () => model.reset();
  // The cursor's time label follows the view under a still pointer (wheel, reset).
  const offView = model.subscribe((c) => c === "view" && !drag && lastX !== null && showHover(lastX));
  over.addEventListener("wheel", onWheel, { passive: false });
  over.addEventListener("pointerdown", onDown);
  over.addEventListener("pointermove", onMove);
  over.addEventListener("pointerup", onUp);
  over.addEventListener("pointercancel", onCancel);
  over.addEventListener("pointerleave", onLeave);
  over.addEventListener("dblclick", onDouble);
  window.addEventListener("keydown", onKey);
  return () => {
    offView();
    over.removeEventListener("wheel", onWheel);
    over.removeEventListener("pointerdown", onDown);
    over.removeEventListener("pointermove", onMove);
    over.removeEventListener("pointerup", onUp);
    over.removeEventListener("pointercancel", onCancel);
    over.removeEventListener("pointerleave", onLeave);
    over.removeEventListener("dblclick", onDouble);
    window.removeEventListener("keydown", onKey);
  };
}

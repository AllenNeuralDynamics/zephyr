// Choosing the visible window on the Breathing step: the overview (select, move, resize,
// keys), Shift+drag on the tracks, and the window-length field with its presets.
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { formatSpan, parseSpan, resizeView, selectView, spanView, TraceModel } from "@/lib/trace";
import type { Trace } from "@/lib/types";
import { SeekBar } from "./SeekBar";
import { bindTrackPointer, PAD_X } from "./trackPointer";
import { WindowSize } from "./WindowSize";

const D = 300;
const overview: Trace = {
  origin: 0,
  duration: D,
  t: [0, 100, 200, 300],
  lo: [-1, -1, -1, -1],
  hi: [1, 1, 1, 1],
  onset: [],
  inhales: [],
  threshold: null,
  peaks: [],
  troughs: [],
  rate: { start: [], end: [], hz: [] },
};

/** Lay `el` out `width` px wide from x = 0 (jsdom lays nothing out). */
function layOut(el: HTMLElement, width: number) {
  el.getBoundingClientRect = () => ({ left: 0, top: 0, right: width, bottom: 30, width, height: 30, x: 0, y: 0, toJSON: () => ({}) });
  Object.defineProperty(el, "clientWidth", { configurable: true, value: width });
}

/** A model of a 300 s video showing 100..130 s, and a count of its view changes. */
function modelAt(t0 = 100, t1 = 130) {
  const model = new TraceModel(D, [], 10);
  model.setView({ t0, t1 });
  const changes = { view: 0 };
  model.subscribe((c) => c === "view" && changes.view++);
  return { model, changes };
}

/** The view, to the microsecond (pixel maths leaves float dust). */
const viewOf = (m: TraceModel) => ({ t0: +m.view.t0.toFixed(6), t1: +m.view.t1.toFixed(6) });

const press = (el: HTMLElement, x: number, extra: Record<string, unknown> = {}) =>
  fireEvent.pointerDown(el, { clientX: x, button: 0, pointerId: 1, ...extra });
const move = (el: HTMLElement, x: number) => fireEvent.pointerMove(el, { clientX: x, pointerId: 1 });
const release = (el: HTMLElement, x: number) => fireEvent.pointerUp(el, { clientX: x, pointerId: 1 });

describe("window maths", () => {
  it("selects a range dragged either way, kept inside the video and above the shortest", () => {
    expect(selectView(40, 10, D)).toEqual({ t0: 10, t1: 40 });
    expect(selectView(290, 320, D)).toEqual({ t0: 290, t1: 300 });
    const tiny = selectView(50, 50.1, D);
    expect(tiny.t1 - tiny.t0).toBeCloseTo(0.5);
  });
  it("moves one edge and keeps the other", () => {
    expect(resizeView({ t0: 100, t1: 130 }, "end", 160, D)).toEqual({ t0: 100, t1: 160 });
    expect(resizeView({ t0: 100, t1: 130 }, "start", -5, D)).toEqual({ t0: 0, t1: 130 });
    expect(resizeView({ t0: 100, t1: 130 }, "start", 200, D)).toEqual({ t0: 129.5, t1: 130 });
  });
  it("sets a length about the centre, clamped to the video", () => {
    expect(spanView({ t0: 100, t1: 130 }, 10, D)).toEqual({ t0: 110, t1: 120 });
    expect(spanView({ t0: 280, t1: 300 }, 60, D)).toEqual({ t0: 240, t1: 300 });
    expect(spanView({ t0: 0, t1: 10 }, 1000, D)).toEqual({ t0: 0, t1: 300 });
  });
  it("reads and words a length", () => {
    expect(["20", "2.5 s", "90s", "2 min", "1:30", " 5m "].map(parseSpan)).toEqual([20, 2.5, 90, 120, 90, 300]);
    for (const bad of ["", "0", "-3", "abc", "1:75", "5 h"]) expect(parseSpan(bad)).toBeNull();
    expect([0.75, 2.5, 20, 12.25, 300.4].map(formatSpan)).toEqual(["0.75", "2.5", "20", "12.3", "300"]);
  });
});

describe("overview", () => {
  function overviewOf(model: TraceModel) {
    render(<SeekBar model={model} overview={overview} windows={null} />);
    const bar = screen.getByRole("slider", { name: "Visible window" });
    layOut(bar, 600); // 2 px per second
    return bar;
  }

  it("selects a new window by dragging across empty overview, in one view change", () => {
    const { model, changes } = modelAt();
    const bar = overviewOf(model);
    press(bar, 400); // 200 s, outside the window
    for (let x = 400; x <= 480; x += 4) move(bar, x);
    const band = bar.querySelector<HTMLElement>("[data-band]")!;
    expect(band.style.display).toBe("");
    expect(changes.view).toBe(0); // only the band follows the pointer
    release(bar, 480);
    expect(viewOf(model)).toEqual({ t0: 200, t1: 240 });
    expect(changes.view).toBe(1);
    expect(band.style.display).toBe("none");
  });

  it("moves the window by its body and resizes it by its edges", () => {
    const { model } = modelAt(); // the box spans x 200..260
    const bar = overviewOf(model);
    press(bar, 230);
    move(bar, 250);
    release(bar, 250);
    expect(viewOf(model)).toEqual({ t0: 110, t1: 140 });
    press(bar, 280); // its right edge
    move(bar, 320);
    release(bar, 320);
    expect(viewOf(model)).toEqual({ t0: 110, t1: 160 });
    press(bar, 221); // its left edge
    move(bar, 180);
    release(bar, 180);
    expect(viewOf(model)).toEqual({ t0: 90, t1: 160 });
  });

  it("keeps a click outside the window: centred there, with the playhead", () => {
    const { model } = modelAt();
    const bar = overviewOf(model);
    press(bar, 500);
    release(bar, 500);
    expect(viewOf(model)).toEqual({ t0: 235, t1: 265 });
    expect(model.playhead).toBe(250);
  });

  it("is moved and resized from the keyboard", () => {
    const { model } = modelAt();
    const bar = overviewOf(model);
    fireEvent.keyDown(bar, { key: "ArrowRight" });
    expect(viewOf(model)).toEqual({ t0: 103, t1: 133 });
    fireEvent.keyDown(bar, { key: "ArrowLeft", shiftKey: true });
    expect(viewOf(model)).toEqual({ t0: 73, t1: 103 });
    fireEvent.keyDown(bar, { key: "-" });
    expect(viewOf(model)).toEqual({ t0: 58, t1: 118 });
    fireEvent.keyDown(bar, { key: "+" });
    expect(viewOf(model)).toEqual({ t0: 73, t1: 103 });
    fireEvent.keyDown(bar, { key: "End" });
    expect(viewOf(model)).toEqual({ t0: 270, t1: 300 });
    fireEvent.keyDown(bar, { key: "Home" });
    expect(viewOf(model)).toEqual({ t0: 0, t1: 30 });
    expect(bar.getAttribute("aria-valuetext")).toBe("0:00 to 0:30");
    expect(bar.tabIndex).toBe(0);
  });
});

describe("tracks' pointer", () => {
  function tracks(model: TraceModel) {
    const over = document.createElement("div");
    const band = document.createElement("div");
    band.style.display = "none";
    document.body.append(over, band);
    layOut(over, 600 + 2 * PAD_X); // 600 px of plot: 20 px per second of a 30 s view
    const off = bindTrackPointer(over, model, () => ({ hover: null, hoverTime: null, band }));
    return { over, band, off };
  }

  it("zooms to a range dragged with Shift, in one view change, showing a band meanwhile", () => {
    const { model, changes } = modelAt();
    const { over, band, off } = tracks(model);
    press(over, PAD_X + 100, { shiftKey: true }); // 105 s
    for (let x = 100; x <= 300; x += 10) move(over, PAD_X + x);
    expect(band.style.display).toBe("");
    expect(band.style.width).toBe("200px");
    expect(changes.view).toBe(0);
    release(over, PAD_X + 300); // 115 s
    expect(model.view.t0).toBeCloseTo(105);
    expect(model.view.t1).toBeCloseTo(115);
    expect(changes.view).toBe(1);
    expect(band.style.display).toBe("none");
    off();
  });

  it("still pans on a plain drag, and Escape lets a selection go", () => {
    const { model } = modelAt();
    const { over, band, off } = tracks(model);
    press(over, PAD_X + 300);
    move(over, PAD_X + 200);
    release(over, PAD_X + 200);
    expect(model.view.t0).toBeCloseTo(105);
    expect(model.view.t1).toBeCloseTo(135);
    press(over, PAD_X + 100, { shiftKey: true });
    move(over, PAD_X + 400);
    fireEvent.keyDown(window, { key: "Escape" });
    expect(band.style.display).toBe("none");
    release(over, PAD_X + 400);
    expect(model.view.t0).toBeCloseTo(105); // unchanged
    off();
  });

  it("moves the playhead on a click, Shift or not", () => {
    const { model } = modelAt();
    const { over, off } = tracks(model);
    press(over, PAD_X + 200, { shiftKey: true });
    release(over, PAD_X + 200);
    expect(model.playhead).toBeCloseTo(110);
    expect(model.view).toEqual({ t0: 100, t1: 130 });
    off();
  });

  it("names the bin under the cursor, and nothing where there is none", () => {
    const { model } = modelAt();
    const over = document.createElement("div");
    const hover = document.createElement("div");
    const label = document.createElement("span");
    document.body.append(over, hover);
    layOut(over, 600 + 2 * PAD_X);
    const asked: [number, number][] = [];
    const off = bindTrackPointer(over, model, () => ({
      hover,
      hoverTime: null,
      hoverValue: label,
      band: null,
      describe: (t, y) => {
        asked.push([t, y]);
        return y > 20 ? { text: "1:50.0–1:52.0 · 5.0 Hz", top: 40 } : null;
      },
    }));
    fireEvent.pointerMove(over, { clientX: PAD_X + 200, clientY: 25, pointerId: 2 });
    expect(asked.at(-1)![0]).toBeCloseTo(110);
    expect(label.textContent).toBe("1:50.0–1:52.0 · 5.0 Hz");
    expect(label.style.top).toBe("40px");
    expect(label.style.display).toBe("");
    fireEvent.pointerMove(over, { clientX: PAD_X + 200, clientY: 5, pointerId: 2 });
    expect(label.style.display).toBe("none");
    off();
  });
});

describe("window length", () => {
  it("always shows the current length, and applies a typed one about the centre", () => {
    const { model } = modelAt();
    render(<WindowSize model={model} />);
    const field = screen.getByLabelText("Window length in seconds") as HTMLInputElement;
    expect(field.value).toBe("30");
    model.setView({ t0: 0, t1: 12.5 }); // changed elsewhere (wheel, overview)
    expect(field.value).toBe("12.5");
    model.setView({ t0: 100, t1: 130 });
    fireEvent.focus(field);
    fireEvent.change(field, { target: { value: "10" } });
    fireEvent.keyDown(field, { key: "Enter" });
    expect(model.view).toEqual({ t0: 110, t1: 120 });
    fireEvent.change(field, { target: { value: "1000" } });
    fireEvent.keyDown(field, { key: "Enter" });
    expect(model.view).toEqual({ t0: 0, t1: 300 });
    expect(field.value).toBe("300"); // as clamped
    fireEvent.change(field, { target: { value: "soon" } });
    fireEvent.keyDown(field, { key: "Enter" });
    expect(model.view).toEqual({ t0: 0, t1: 300 });
    expect(field.className).toContain("border-poor");
    fireEvent.keyDown(field, { key: "Escape" });
    expect(field.value).toBe("300");
  });

  it("offers a few lengths, and All", () => {
    const { model } = modelAt();
    render(<WindowSize model={model} />);
    const open = () => fireEvent.pointerDown(screen.getByRole("button", { name: "Window length presets" }), { button: 0, ctrlKey: false });
    open();
    expect(screen.getAllByRole("menuitem").map((m) => m.textContent)).toEqual(["1 s", "5 s", "10 s", "30 s", "1 min", "All"]);
    fireEvent.click(screen.getByRole("menuitem", { name: "5 s" }));
    expect(model.view).toEqual({ t0: 112.5, t1: 117.5 });
    open();
    fireEvent.click(screen.getByRole("menuitem", { name: "All" }));
    expect(model.view).toEqual({ t0: 0, t1: 300 });
    expect((screen.getByLabelText("Window length in seconds") as HTMLInputElement).value).toBe("300");
  });
});

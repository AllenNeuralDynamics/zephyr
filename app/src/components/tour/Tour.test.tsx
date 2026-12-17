import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppShell } from "@/components/shell/AppShell";
import { mockState } from "@/test/setup";
import type { TourStop } from "@/tours";
import { placePopover, Tour, type TourEnd } from "./Tour";

/** Anchors laid out on screen; any other element has no size (jsdom lays nothing out). */
let laidOut: (name: string) => boolean = () => true;

beforeEach(() => {
  laidOut = () => true;
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
    const name = this.getAttribute("data-tour");
    return name && laidOut(name) ? new DOMRect(100, 100, 120, 30) : new DOMRect(0, 0, 0, 0);
  });
});
afterEach(() => vi.restoreAllMocks());

const STOPS: TourStop[] = [
  { anchor: "a", title: "First stop", body: "About a." },
  { anchor: "b", title: "Second stop", body: "About b." },
  { anchor: "c", title: "Third stop", body: "About c." },
];

function Page({ stops = STOPS, onClose }: { stops?: TourStop[]; onClose: (end: TourEnd) => void }) {
  return (
    <>
      <button data-tour="a">a</button>
      <button data-tour="b">b</button>
      <button data-tour="c">c</button>
      <Tour stops={stops} onClose={onClose} />
    </>
  );
}

describe("Tour", () => {
  it("moves with Next and Back, counts the stops and ends with Done", () => {
    const onClose = vi.fn();
    render(<Page onClose={onClose} />);
    expect(screen.getByRole("dialog", { name: "First stop" })).toBeTruthy();
    expect(screen.getByText("1 of 3")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Back" }).hasAttribute("disabled")).toBe(true);

    fireEvent.click(screen.getByRole("button", { name: "Next" }));
    expect(screen.getByRole("dialog", { name: "Second stop" })).toBeTruthy();
    expect(screen.getByText("2 of 3")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Back" }));
    expect(screen.getByRole("dialog", { name: "First stop" })).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Next" }));
    fireEvent.click(screen.getByRole("button", { name: "Next" }));
    expect(screen.getByText("3 of 3")).toBeTruthy();
    expect(onClose).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Done" }));
    expect(onClose).toHaveBeenCalledWith("done");
  });

  it("Skip tour and Escape skip it", () => {
    const onClose = vi.fn();
    const { unmount } = render(<Page onClose={onClose} />);
    fireEvent.click(screen.getByRole("button", { name: "Skip tour" }));
    expect(onClose).toHaveBeenLastCalledWith("skipped");
    unmount();

    render(<Page onClose={onClose} />);
    fireEvent.keyDown(window, { key: "Escape" });
    expect(onClose).toHaveBeenCalledTimes(2);
    expect(onClose).toHaveBeenLastCalledWith("skipped");
  });

  it("the arrow keys move, and the screen's own keys wait", () => {
    const screenKeys = vi.fn();
    window.addEventListener("keydown", screenKeys);
    try {
      render(<Page onClose={() => undefined} />);
      fireEvent.keyDown(document.activeElement ?? document.body, { key: "ArrowRight" });
      expect(screen.getByRole("dialog", { name: "Second stop" })).toBeTruthy();
      fireEvent.keyDown(document.activeElement ?? document.body, { key: "ArrowLeft" });
      expect(screen.getByRole("dialog", { name: "First stop" })).toBeTruthy();
      fireEvent.keyDown(document.activeElement ?? document.body, { key: "n" });
      expect(screenKeys).not.toHaveBeenCalled();
    } finally {
      window.removeEventListener("keydown", screenKeys);
    }
  });

  it("skips a stop whose element is not on screen", () => {
    laidOut = (name) => name !== "b";
    const onClose = vi.fn();
    render(<Page onClose={onClose} stops={[...STOPS, { anchor: "nowhere", title: "Gone", body: "Never shown." }]} />);
    expect(screen.getByText("1 of 2")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Next" }));
    expect(screen.getByRole("dialog", { name: "Third stop" })).toBeTruthy();
    expect(screen.getByText("2 of 2")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Done" }));
    expect(onClose).toHaveBeenCalledWith("done");
  });

  it("with nothing of it on screen, it closes as empty", () => {
    laidOut = () => false;
    const onClose = vi.fn();
    render(<Page onClose={onClose} />);
    expect(onClose).toHaveBeenCalledWith("empty");
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("places the popover below, above, beside or over its element", () => {
    const size = { w: 300, h: 140 };
    const view = { w: 1200, h: 800 };
    expect(placePopover({ left: 100, top: 100, width: 100, height: 30 }, size, view).side).toBe("below");
    expect(placePopover({ left: 100, top: 700, width: 100, height: 30 }, size, view).side).toBe("above");
    expect(placePopover({ left: 100, top: 100, width: 300, height: 650 }, size, view).side).toBe("right");
    const over = placePopover({ left: 0, top: 0, width: 1200, height: 800 }, size, view);
    expect(over.side).toBe("over");
    expect(over.left).toBeGreaterThanOrEqual(8);
    expect(over.top + size.h).toBeLessThanOrEqual(view.h - 8);
  });
});

describe("Tours in the app", () => {
  it("offers a tour on the first launch; Skip turns starting by themselves off", async () => {
    mockState.tours = { offered: false, auto: true, seen: [] };
    render(<AppShell />);
    expect(await screen.findByRole("region", { name: "Take a quick tour?" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Skip" }));
    await waitFor(() => expect(mockState.tours).toEqual({ offered: true, auto: false, seen: [] }));
    expect(screen.queryByRole("region", { name: "Take a quick tour?" })).toBeNull();
  });

  it("Take the tour starts the screen's tour, which is kept as seen once skipped", async () => {
    mockState.tours = { offered: false, auto: true, seen: [] };
    render(<AppShell />);
    await screen.findByText("Measure breathing in my videos");
    fireEvent.click(await screen.findByRole("button", { name: "Take the tour" }));
    expect(await screen.findByRole("dialog", { name: "Measure breathing" })).toBeTruthy();
    act(() => void fireEvent.keyDown(window, { key: "Escape" }));
    await waitFor(() => expect(mockState.tours).toEqual({ offered: true, auto: true, seen: ["welcome"] }));
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("a screen not seen yet starts its tour by itself", async () => {
    mockState.tours = { offered: true, auto: true, seen: [] };
    render(<AppShell />);
    expect(await screen.findByRole("dialog", { name: "Measure breathing" }, { timeout: 3000 })).toBeTruthy();
  });

  it("? opens the keyboard shortcuts of the screen", async () => {
    render(<AppShell />);
    await screen.findByText("Measure breathing in my videos");
    fireEvent.keyDown(document.body, { key: "?" });
    expect(await screen.findByRole("dialog", { name: "Start: keys" })).toBeTruthy();
    expect(screen.getByText("Show or hide the log")).toBeTruthy();
  });
});

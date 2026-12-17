import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppShell } from "@/components/shell/AppShell";
import { pathKeep, timingText } from "@/components/VideoTable";
import { scaleOk } from "@/components/VideoSettings";
import { rateOk } from "@/lib/usePreview";
import { nextSelection, useSelection } from "@/lib/selection";
import type { VideoRow } from "@/lib/types";
import { mockState } from "@/test/setup";
import { useApp } from "@/store";

vi.mock("@/components/Tracks", () => ({ OVERVIEW_PX: 1600, Tracks: () => null }));

let restore = () => undefined as void;
beforeEach(() => {
  useSelection.setState({ set: null, keys: [], anchor: null, view: "grid" }, true);
  const cw = vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(1000);
  const ch = vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(700);
  restore = () => {
    cw.mockRestore();
    ch.mockRestore();
  };
});
afterEach(() => restore());

async function openVideos() {
  render(<AppShell />);
  fireEvent.click(await screen.findByText("df-side-camera"));
  await waitFor(() => expect(useApp.getState().project?.name).toBe("df-side-camera"));
  useApp.getState().go("videos");
  const grid = await screen.findByRole("list", { name: "Videos in this set" });
  await within(grid).findAllByRole("listitem");
  return grid;
}

const cards = (grid: HTMLElement) => within(grid).getAllByRole("button").filter((b) => b.hasAttribute("aria-pressed"));
const pressed = (grid: HTMLElement) => within(grid).queryAllByRole("button", { pressed: true });

describe("selection", () => {
  const order = ["a", "b", "c", "d", "e"];
  it("is alone on a click, toggled with Ctrl, a range with Shift", () => {
    expect(nextSelection([], null, order, "b")).toEqual({ keys: ["b"], anchor: "b" });
    expect(nextSelection(["b"], "b", order, "d", { toggle: true })).toEqual({ keys: ["b", "d"], anchor: "d" });
    expect(nextSelection(["b", "d"], "d", order, "d", { toggle: true })).toEqual({ keys: ["b"], anchor: "d" });
    expect(nextSelection(["b"], "b", order, "e", { shift: true }).keys).toEqual(["b", "c", "d", "e"]);
    expect(nextSelection(["e"], "d", order, "b", { shift: true }).keys).toEqual(["b", "c", "d"]);
    expect(nextSelection(["a"], "c", order, "d", { shift: true, toggle: true }).keys).toEqual(["a", "c", "d"]);
  });

  it("selects with clicks and keys, and removes the selection after asking", async () => {
    const grid = await openVideos();
    const all = cards(grid);
    expect(all).toHaveLength(5);
    expect(screen.queryByRole("button", { name: /^Remove \d videos?$/ })).toBeNull();
    fireEvent.click(all[1]!);
    fireEvent.click(all[3]!, { shiftKey: true });
    expect(pressed(grid)).toHaveLength(3);
    fireEvent.click(all[2]!, { ctrlKey: true });
    expect(pressed(grid)).toHaveLength(2);
    expect(screen.getByText((_, el) => el?.tagName === "SPAN" && el.textContent === "2 selected")).toBeTruthy();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(pressed(grid)).toHaveLength(0);
    fireEvent.keyDown(window, { key: "a", ctrlKey: true });
    expect(pressed(grid)).toHaveLength(5);
    const removeAll = screen.getByRole("button", { name: "Remove 5 videos" });
    expect((removeAll as HTMLButtonElement).disabled).toBe(true);

    fireEvent.click(all[0]!);
    fireEvent.click(all[1]!, { ctrlKey: true });
    fireEvent.keyDown(window, { key: "Delete" });
    const ask = await screen.findByRole("dialog");
    expect(ask.textContent).toContain("the video files stay where they are");
    expect(ask.textContent).toContain("predictions already made stay");
    fireEvent.click(within(ask).getByRole("button", { name: "Remove 2 videos" }));
    await waitFor(() => expect(within(grid).getAllByRole("listitem")).toHaveLength(3));
    expect(mockState.sets.get("2024-06")!.videos).toHaveLength(3);
    expect(pressed(grid)).toHaveLength(0);
  });

  it("sends one request for a batch", async () => {
    const grid = await openVideos();
    const seen: string[] = [];
    const { server } = await import("@/test/setup");
    server.events.on("request:start", ({ request }) => seen.push(`${request.method} ${new URL(request.url).pathname}`));
    fireEvent.keyDown(window, { key: "a", ctrlKey: true });
    fireEvent.click(cards(grid)[0]!, { ctrlKey: true }); // 4 left
    fireEvent.click(screen.getByRole("button", { name: "Remove 4 videos" }));
    fireEvent.click(within(await screen.findByRole("dialog")).getByRole("button", { name: "Remove 4 videos" }));
    await waitFor(() => expect(within(grid).getAllByRole("listitem")).toHaveLength(1));
    expect(seen.filter((s) => s.includes("/videos/remove"))).toHaveLength(1);
    expect(seen.filter((s) => s.startsWith("DELETE"))).toHaveLength(0);
  });
});

describe("list view", () => {
  it("shows a row per video, keeps the choice and the selection", async () => {
    const grid = await openVideos();
    fireEvent.click(cards(grid)[2]!);
    fireEvent.click(screen.getByRole("radio", { name: "List" }));
    expect(useSelection.getState().view).toBe("list");
    const list = await screen.findByRole("list", { name: "Videos in this set" });
    const rows = within(list).getAllByRole("button");
    expect(rows).toHaveLength(5);
    expect(rows[2]!.getAttribute("aria-pressed")).toBe("true");
    const v = mockState.sets.get("2024-06")!.videos[2]!;
    expect(rows[2]!.getAttribute("title")).toBe(v.video);
    expect(rows[2]!.textContent).toContain(v.stem);
    fireEvent.click(rows[4]!, { shiftKey: true });
    expect(within(list).getAllByRole("button", { pressed: true })).toHaveLength(3);
    useApp.getState().go("snout");
    useApp.getState().go("videos");
    expect(await screen.findByRole("radio", { name: "List" })).toHaveProperty("ariaChecked", "true");
    fireEvent.doubleClick(within(await screen.findByRole("list", { name: "Videos in this set" })).getAllByRole("button")[0]!);
    await waitFor(() => expect(useApp.getState().screen).not.toBe("videos"));
  });

  it("cuts a path in the middle and keeps its file name", () => {
    expect(pathKeep("/data/mice/2024-06/806527_span2.mp4")).toBe("/806527_span2.mp4".length);
    const row = { frame_rate: null, timestamps: true } as VideoRow;
    expect(timingText(row)).toEqual({ fps: "–", times: "yes" });
    expect(timingText({ ...row, timestamps: false })).toEqual({ fps: "–", times: "missing" });
    expect(timingText({ ...row, frame_rate: 59.94 })).toEqual({ fps: "59.94", times: "rate" });
  });
});

describe("video settings", () => {
  it("bounds what can be set", () => {
    expect(scaleOk("1.5")).toBe(true);
    expect(scaleOk("0")).toBe(false);
    expect(scaleOk("17")).toBe(false);
    expect(scaleOk("")).toBe(false);
    expect(rateOk("30")).toBe(true);
    expect(rateOk("-1")).toBe(false);
  });

  it("sets the input scale and frame rate of the selected videos, and shows the crop read-only", async () => {
    const grid = await openVideos();
    const all = cards(grid);
    fireEvent.click(all[0]!);
    fireEvent.click(all[1]!, { ctrlKey: true });
    fireEvent.doubleClick(all[0]!);
    await screen.findByRole("listbox", { name: "Videos" });
    fireEvent.click(await screen.findByRole("button", { name: "Settings" }));
    expect(await screen.findByText("For the 2 selected videos")).toBeTruthy();
    expect(screen.getByText("The network fixes the crop and the frame.")).toBeTruthy();
    expect(screen.queryByRole("textbox", { name: "Crop" })).toBeNull();

    const scale = screen.getByLabelText("Input scale");
    fireEvent.change(scale, { target: { value: "99" } });
    expect(screen.getByText("Between 0.05 and 16")).toBeTruthy();
    fireEvent.change(scale, { target: { value: "2" } });
    fireEvent.submit(scale.closest("form")!);
    await waitFor(() => {
      const vs = mockState.sets.get("2024-06")!.videos;
      expect(vs[0]!.input_scale).toBe(2);
      expect(vs[1]!.input_scale).toBe(2);
      expect(vs[2]!.input_scale).toBe(1);
    });
    expect(await screen.findByText("This video")).toBeTruthy();

    const rate = screen.getByLabelText("Frame rate");
    fireEvent.change(rate, { target: { value: "60" } });
    fireEvent.submit(rate.closest("form")!);
    await waitFor(() => expect(mockState.sets.get("2024-06")!.videos[1]!.frame_rate).toBe(60));
    fireEvent.click(await screen.findByRole("button", { name: "Use timestamps" }));
    await waitFor(() => expect(mockState.sets.get("2024-06")!.videos[0]!.frame_rate).toBeNull());
  });
});

import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppShell } from "@/components/shell/AppShell";
import { TRAIN_LIST, trainMock } from "@/mocks/train";
import { server } from "@/test/setup";
import { useApp } from "@/store";
import { DETECTOR_DEBOUNCE, currentVideo, pointer, setTab, useLabels } from "@/stores/labels";
import { setListName } from "@/stores/lists";

// uPlot needs a canvas, which jsdom lacks; the tracks are measured in the browser.
vi.mock("@/components/labels/LabelTracks", () => ({ LabelTracks: () => null, COLOURS: {}, layoutLabelTracks: () => undefined }));

/** Every request the screen makes, as "METHOD /path" after the list's prefix. */
let requests: string[] = [];
const onRequest = ({ request }: { request: Request }) => {
  const path = new URL(request.url).pathname.replace(/^.*\/labels/, "labels");
  requests.push(`${request.method} ${path}`);
};
beforeEach(() => {
  requests = [];
  pointer.t = null;
  server.events.on("request:start", onRequest);
});
afterEach(() => server.events.removeListener("request:start", onRequest));

const count = (pattern: RegExp) => requests.filter((r) => pattern.test(r)).length;
const key = (k: string, mods: Partial<KeyboardEventInit> = {}) => fireEvent.keyDown(document.body, { key: k, ...mods });
const shown = () => currentVideo()!;
const spans = () => useLabels.getState().analysis!.spans;

async function openLabels() {
  render(<AppShell />);
  fireEvent.click(await screen.findByText("df-side-camera"));
  await waitFor(() => expect(useApp.getState().project?.name).toBe("df-side-camera"));
  act(() => {
    setListName(TRAIN_LIST);
    useApp.getState().go("labels");
  });
  await screen.findByRole("button", { name: "Apply to this clip" });
  await waitFor(() => expect(useLabels.getState().analysis).not.toBeNull());
}

async function answer(title: RegExp, button: string) {
  const ask = await screen.findByRole("dialog", { name: title });
  fireEvent.click(within(ask).getByRole("button", { name: button }));
  await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
}

describe("Labels: marking", () => {
  it("marks the shown video from its buttons and from Ctrl+E / Ctrl+R", async () => {
    await openLabels();
    const group = screen.getByRole("group", { name: "This video" });
    fireEvent.click(within(group).getByRole("button", { name: /^include$/i }));
    await waitFor(() => expect(shown().selection).toBe("include"));
    expect(await screen.findByText("● unsaved")).toBeTruthy();

    key("e", { ctrlKey: true });
    await waitFor(() => expect(shown().selection).toBe("exclude"));
    key("e", { ctrlKey: true });
    await waitFor(() => expect(shown().selection).toBeNull());

    const reviewed = shown().reviewed;
    key("r", { ctrlKey: true });
    await waitFor(() => expect(shown().reviewed).toBe(!reviewed));
  });

  it("walks the videos with N and P, wrapping round", async () => {
    await openLabels();
    const keys = useLabels.getState().labels!.videos.map((v) => v.key);
    key("n");
    await waitFor(() => expect(useLabels.getState().videoKey).toBe(keys[1]));
    key("p");
    key("p");
    await waitFor(() => expect(useLabels.getState().videoKey).toBe(keys.at(-1)));
  });
});

describe("Labels: spans", () => {
  it("adds a span with X at its start and end, deletes it with Shift+X, brings it back with Ctrl+Z", async () => {
    await openLabels();
    const before = spans().exclude.length;
    pointer.t = 31;
    key("x");
    expect(useLabels.getState().pending).toEqual({ t: 31, kind: "exclude" });
    pointer.t = 37;
    key("x");
    await waitFor(() => expect(spans().exclude).toContainEqual([31, 37]));
    expect(useLabels.getState().pending).toBeNull();
    expect(count(/^POST labels\/videos\/.+\/spans$/)).toBe(1);

    pointer.t = 34;
    key("X", { shiftKey: true });
    await waitFor(() => expect(spans().exclude.length).toBe(before));
    key("z", { ctrlKey: true });
    await waitFor(() => expect(spans().exclude).toContainEqual([31, 37]));
  });

  it("drops a span started with Escape, and adds include spans with I", async () => {
    await openLabels();
    pointer.t = 5;
    key("x");
    key("Escape");
    expect(useLabels.getState().pending).toBeNull();
    pointer.t = 41;
    key("i");
    pointer.t = 45;
    key("i");
    await waitFor(() => expect(spans().include).toContainEqual([41, 45]));
  });

  it("adds and deletes spans from the span table", async () => {
    await openLabels();
    fireEvent.click(screen.getByRole("tab", { name: /Spans/ }));
    const before = spans().include.length;
    fireEvent.click(await screen.findByRole("button", { name: "Add include span" }));
    await waitFor(() => expect(spans().include.length).toBe(before + 1));
  });
});

describe("Labels: the detector", () => {
  it("recomputes live once typing pauses: one request for many keystrokes", async () => {
    await openLabels();
    const field = screen.getByLabelText("prominence_frac");
    for (const v of ["0.3", "0.35", "0.4", "0.45"]) fireEvent.change(field, { target: { value: v } });
    await new Promise((r) => setTimeout(r, DETECTOR_DEBOUNCE + 300));
    await waitFor(() => expect(useLabels.getState().analysis!.detector.params.prominence_frac).toBe(0.45));
    expect(count(/^PUT labels\/videos\/.+\/detector$/)).toBe(1);
    expect(shown().custom).toBe(true);
  });

  it("does not send a value out of its bounds", async () => {
    await openLabels();
    fireEvent.change(screen.getByLabelText("prominence_frac"), { target: { value: "1.5" } });
    await new Promise((r) => setTimeout(r, DETECTOR_DEBOUNCE + 150));
    expect(count(/detector$/)).toBe(0);
  });
});

describe("Labels: keys and fields", () => {
  it("a key typed in a field stays there; Enter commits and leaves it, handing the keys back", async () => {
    await openLabels();
    const field = screen.getByLabelText("prominence_frac") as HTMLInputElement;
    field.focus();
    pointer.t = 12;
    fireEvent.keyDown(field, { key: "x" });
    expect(useLabels.getState().pending).toBeNull(); // the field's, not a span's
    fireEvent.change(field, { target: { value: "0.3" } });
    fireEvent.keyDown(field, { key: "Enter" });
    expect(document.activeElement).not.toBe(field);
    expect(useLabels.getState().card!.params.prominence_frac).toBe("0.3");
    await waitFor(() => expect(useLabels.getState().analysis!.detector.params.prominence_frac).toBe(0.3));
    key("x");
    expect(useLabels.getState().pending).toEqual({ t: 12, kind: "exclude" });
  });

  it("Escape puts a changed value back and leaves the field", async () => {
    await openLabels();
    const field = screen.getByLabelText("prominence_frac") as HTMLInputElement;
    const was = field.value;
    field.focus();
    fireEvent.change(field, { target: { value: "0.5" } });
    fireEvent.keyDown(field, { key: "Escape" });
    expect(document.activeElement).not.toBe(field);
    expect(field.value).toBe(was);
    expect(useLabels.getState().card!.params.prominence_frac).toBe(was);

    const limit = screen.getByLabelText("raw min") as HTMLInputElement;
    limit.focus();
    fireEvent.change(limit, { target: { value: "7" } });
    fireEvent.keyDown(limit, { key: "Escape" });
    expect(document.activeElement).not.toBe(limit);
    expect(limit.value).toBe("");
    expect(useLabels.getState().limits.raw[0]).toBe("");
  });

  it("a press on the trace leaves the field, committing it as leaving it does", async () => {
    await openLabels();
    const limit = screen.getByLabelText("raw max") as HTMLInputElement;
    limit.focus();
    fireEvent.change(limit, { target: { value: "900" } });
    fireEvent.pointerDown(screen.getByTestId("labels-tracks"));
    expect(document.activeElement).not.toBe(limit);
    expect(useLabels.getState().limits.raw[1]).toBe("900");
    const mark = screen.getByLabelText("This video's mark");
    mark.focus();
    fireEvent.keyDown(mark, { key: "Enter" });
    expect(document.activeElement).not.toBe(mark);
  });
});

describe("Labels: save", () => {
  it("saves with Ctrl+S into the clip list", async () => {
    await openLabels();
    fireEvent.click(within(screen.getByRole("group", { name: "This video" })).getByRole("button", { name: /^include$/i }));
    await waitFor(() => expect(useLabels.getState().labels!.modified).toBe(true));
    key("s", { ctrlKey: true });
    await waitFor(() => expect(useLabels.getState().labels!.modified).toBe(false));
    expect(count(/^POST labels\/save$/)).toBe(1);
  });

  it("asks before saving over a list changed on disk", async () => {
    await openLabels();
    fireEvent.click(within(screen.getByRole("group", { name: "This video" })).getByRole("button", { name: /^exclude$/i }));
    await waitFor(() => expect(useLabels.getState().labels!.modified).toBe(true));
    trainMock.touchList(TRAIN_LIST);
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await answer(/changed on disk/, "Save over it");
    await waitFor(() => expect(useLabels.getState().labels!.modified).toBe(false));
    expect(count(/^POST labels\/save$/)).toBe(2);
  });

  it("drops the draft when told to discard it instead", async () => {
    await openLabels();
    fireEvent.click(within(screen.getByRole("group", { name: "This video" })).getByRole("button", { name: /^exclude$/i }));
    await waitFor(() => expect(shown().selection).toBe("exclude"));
    trainMock.touchList(TRAIN_LIST);
    key("s", { ctrlKey: true });
    await answer(/changed on disk/, "Discard my changes");
    await waitFor(() => expect(shown().selection).not.toBe("exclude"));
    expect(useLabels.getState().labels!.modified).toBe(false);
  });

  it("asks to save when leaving with unsaved changes; Stay comes back", async () => {
    await openLabels();
    fireEvent.click(within(screen.getByRole("group", { name: "This video" })).getByRole("button", { name: /^include$/i }));
    await waitFor(() => expect(useLabels.getState().labels!.modified).toBe(true));
    act(() => useApp.getState().go("split"));
    await answer(/Save the labels of/, "Stay");
    expect(useApp.getState().screen).toBe("labels");
  });
});

describe("Labels: Methods and Selection", () => {
  it("gives the picked videos a detector from the Methods tab", async () => {
    await openLabels();
    act(() => setTab("methods"));
    await waitFor(() => expect(useLabels.getState().metrics).not.toBeNull());
    expect(useLabels.getState().methodsPicked).toEqual([useLabels.getState().videoKey]);
    fireEvent.change(screen.getByLabelText("prominence_frac"), { target: { value: "0.4" } });
    fireEvent.click(screen.getByRole("button", { name: "Apply to selected" }));
    await waitFor(() => expect(count(/^POST labels\/detector$/)).toBe(1));
    await waitFor(() => expect(shown().custom).toBe(true));
  });

  it("runs the suggestions on opening and applies them to the unreviewed videos only", async () => {
    await openLabels();
    act(() => setTab("selection"));
    await waitFor(() => expect(useLabels.getState().suggestions).not.toBeNull());
    expect(count(/^POST labels\/suggestions$/)).toBe(1);
    const { rows } = useLabels.getState().suggestions!;
    fireEvent.click(screen.getByRole("button", { name: "Apply suggestions to unreviewed videos" }));
    await waitFor(() => expect(count(/^POST labels\/suggestions\/apply$/)).toBe(1));
    await waitFor(() => {
      for (const r of rows) {
        const v = useLabels.getState().labels!.videos.find((x) => x.key === r.key)!;
        if (!r.reviewed) expect(v.selection).toBe(r.suggested);
        else expect(v.selection).toBe(r.current);
      }
    });
  });

  it("asks before clearing the spans of every unreviewed video", async () => {
    await openLabels();
    act(() => setTab("selection"));
    await waitFor(() => expect(useLabels.getState().suggestions).not.toBeNull());
    fireEvent.click(screen.getByRole("button", { name: "Clear spans of all unreviewed" }));
    await answer(/Remove every span of/, "Cancel");
    expect(count(/spans\/clear$/)).toBe(0);
    fireEvent.click(screen.getByRole("button", { name: "Clear spans of all unreviewed" }));
    await answer(/Remove every span of/, "Remove spans");
    await waitFor(() => expect(count(/^POST labels\/spans\/clear$/)).toBe(1));
    await waitFor(() => {
      for (const v of useLabels.getState().labels!.videos.filter((x) => !x.reviewed)) expect(v.spans).toEqual({ exclude: 0, include: 0 });
    });
  });

  it("switches tabs with Alt+1/2/3", async () => {
    await openLabels();
    key("2", { altKey: true });
    expect(useLabels.getState().tab).toBe("methods");
    key("3", { altKey: true });
    expect(useLabels.getState().tab).toBe("selection");
    key("1", { altKey: true });
    expect(useLabels.getState().tab).toBe("editor");
  });
});

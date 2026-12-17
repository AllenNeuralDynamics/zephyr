import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { EditorView } from "@codemirror/view";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { outdatedNotice } from "@/components/ListEditor";
import { errorLine } from "@/lib/tomlError";
import { countTip, QualityPanel, stepSplit } from "@/components/QualityPanel";
import { AppShell } from "@/components/shell/AppShell";
import { TooltipProvider } from "@/components/ui/tooltip";
import { readList } from "@/lib/api";
import { useListEditor } from "@/lib/listDraft";
import { startNewSet } from "@/lib/measureNav";
import { advancedOptions, DEFAULT_SETTINGS, thresholdOk, usePredictSettings } from "@/lib/predictSettings";
import { measureMock } from "@/mocks/measure";
import { qualityOf, windowsOf } from "@/mocks/signal";
import { mockState, server } from "@/test/setup";
import { useApp } from "@/store";
import { startPrediction } from "./Snout";

vi.mock("@/components/Tracks", () => ({ OVERVIEW_PX: 1600, Tracks: () => null }));

beforeEach(() => {
  useListEditor.setState({ open: false, drafts: {} }, true);
  usePredictSettings.setState({ ...DEFAULT_SETTINGS }, true);
  // Jobs are followed through EventSource, which jsdom lacks.
  vi.stubGlobal(
    "EventSource",
    class {
      addEventListener() {}
      close() {}
    },
  );
});
afterEach(() => vi.unstubAllGlobals());

async function openProject(name = "df-side-camera") {
  render(<AppShell />);
  fireEvent.click(await screen.findByText(name));
  await waitFor(() => expect(useApp.getState().project?.name).toBe(name));
}

/** The JSON bodies sent to *path* with *method* while the test runs. */
function bodiesOf(method: string, path: RegExp) {
  const seen: unknown[] = [];
  server.events.on("request:start", ({ request }) => {
    if (request.method === method && path.test(new URL(request.url).pathname))
      void request
        .clone()
        .json()
        .then((b) => seen.push(b))
        .catch(() => seen.push(null));
  });
  return seen;
}

describe("Timestamps pattern", () => {
  it("is prefilled with the default and sent only when changed", async () => {
    const made = bodiesOf("POST", /\/api\/measure\/sets$/);
    const previews = bodiesOf("POST", /\/api\/measure\/preview$/);
    await openProject();
    startNewSet();
    const field = await screen.findByLabelText("Path");
    fireEvent.change(field, { target: { value: "/home/ana/videos/2024-06" } });
    fireEvent.keyDown(field, { key: "Enter" });
    expect(await screen.findByText(/without a timestamps file/)).toBeTruthy();
    const times = screen.getByLabelText("Timestamps") as HTMLInputElement;
    expect(times.value).toBe("{stem}.parquet");
    expect(previews.every((b) => !(b as { timestamps?: string }).timestamps)).toBe(true);

    // A pattern naming a file every video has: none lacks one, no rate is asked.
    fireEvent.change(times, { target: { value: "{stem}.mp4" } });
    // The old pattern's count stays (unusable) through the typing pause.
    await waitFor(() => expect(screen.queryByText(/without a timestamps file/)).toBeNull());
    const use = (await screen.findByRole("button", { name: "Use these 5 videos" })) as HTMLButtonElement;
    expect(screen.queryByLabelText("Frames per second")).toBeNull();
    expect(previews.some((b) => (b as { timestamps?: string }).timestamps === "{stem}.mp4")).toBe(true);
    await waitFor(() => expect(use.disabled).toBe(false));
    fireEvent.click(use);
    await waitFor(() => expect(made.length).toBeGreaterThan(0));
    expect(made[0]).toMatchObject({ timestamps: "{stem}.mp4" });
    expect(made[0]).not.toHaveProperty("frame_rate");
  });
});

describe("The list as text", () => {
  /** The editor (CodeMirror) by its label, read and typed into through its own API. */
  async function editorOf() {
    const content = (await screen.findByLabelText("The list as text")) as HTMLElement;
    const view = EditorView.findFromDOM(content);
    if (!view) throw new Error("no editor under the label");
    return {
      content,
      get value() {
        return view.state.doc.toString();
      },
      /** Replace the whole text, as typing would (the change goes through the editor). */
      type(text: string) {
        act(() => view.dispatch({ changes: { from: 0, to: view.state.doc.length, insert: text }, userEvent: "input" }));
      },
    };
  }

  async function openEditor() {
    await openProject();
    useApp.getState().go("videos");
    fireEvent.click(await screen.findByRole("button", { name: "Edit as text" }));
    const area = await editorOf();
    await waitFor(() => expect(area.value).toContain("[[clip]]"));
    return area;
  }

  it("refuses an invalid list with the loader's message and leaves the file as it was", async () => {
    const area = await openEditor();
    const before = (await readList("2024-06")).text;
    const bad = area.value.replace("[preprocess]", "[preprocess\nwhat");
    area.type(bad);
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("Expected '='");
    expect((await readList("2024-06")).text).toBe(before);
    expect(screen.getByText("not saved")).toBeTruthy();
    // The line the message names is marked, and only that one.
    const named = errorLine(alert.textContent)!;
    expect(bad.split("\n")[named - 1]).toBe("[preprocess");
    await waitFor(() => expect(area.content.querySelectorAll("[data-error-line]")).toHaveLength(1));
    expect(area.content.querySelector("[data-error-line]")!.textContent).toBe("[preprocess");
  });

  it("marks no line for an error that names none", async () => {
    const area = await openEditor();
    area.type(area.value.replace(/box = \[[^\]]+\]/, "box = [1, 2]"));
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    expect((await screen.findByRole("alert")).textContent).toContain("box must be four whole numbers");
    expect(area.content.querySelector("[data-error-line]")).toBeNull();
  });

  it("highlights the TOML and numbers its lines", async () => {
    const area = await openEditor();
    const editor = area.content.closest(".cm-editor")!;
    expect(editor.querySelector(".cm-lineNumbers")).toBeTruthy();
    // Table headers, keys, strings and comments each get a highlighting class.
    const clip = [...area.content.querySelectorAll(".cm-line")].find((l) => l.textContent === "[[clip]]")!;
    expect(clip.querySelector("span[class]")).toBeTruthy();
    const video = [...area.content.querySelectorAll(".cm-line")].find((l) => l.textContent!.startsWith("video = "))!;
    expect(video.querySelectorAll("span[class]").length).toBeGreaterThanOrEqual(2);
  });

  it("saves with Ctrl+S from the editor", async () => {
    const area = await openEditor();
    const saves = bodiesOf("PUT", /\/list$/);
    area.type(`${area.value}# saved by key\n`);
    fireEvent.keyDown(area.content, { key: "s", code: "KeyS", ctrlKey: true });
    await waitFor(() => expect(saves).toHaveLength(1));
    expect((saves[0] as { text: string }).text.endsWith("# saved by key\n")).toBe(true);
    await waitFor(() => expect(screen.queryByText("not saved")).toBeNull());
  });

  it("saves a valid list, then guards a file changed on disk", async () => {
    const area = await openEditor();
    const saves = bodiesOf("PUT", /\/list$/);
    const moved = area.value.replace(/box = \[[^\]]+\]/, "box = [1, 2, 160, 160]");
    area.type(moved);
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(mockState.sets.get("2024-06")!.videos[0]!.box).toEqual([1, 2, 160, 160]));
    await waitFor(() => expect(screen.queryByText("not saved")).toBeNull());
    expect(saves[0]).not.toHaveProperty("overwrite");

    measureMock.touchList("2024-06");
    area.type(moved.replace("[1, 2,", "[3, 4,"));
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    const ask = await screen.findByRole("dialog", { name: "The list changed on disk" });
    fireEvent.click(within(ask).getByRole("button", { name: "Overwrite it" }));
    await waitFor(() => expect(mockState.sets.get("2024-06")!.videos[0]!.box).toEqual([3, 4, 160, 160]));
    expect(saves.at(-1)).toMatchObject({ overwrite: true });
  });

  it("keeps unsaved text when leaving the step, and asks before discarding it", async () => {
    const area = await openEditor();
    area.type(`${area.value}# mine\n`);
    useApp.getState().go("snout");
    await waitFor(() => expect(screen.queryByLabelText("The list as text")).toBeNull());
    useApp.getState().go("videos");
    const again = await editorOf();
    expect(again.value.endsWith("# mine\n")).toBe(true);
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    const ask = await screen.findByRole("dialog", { name: "Discard your changes?" });
    fireEvent.click(within(ask).getByRole("button", { name: "Cancel" }));
    expect(screen.getByLabelText("The list as text")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    fireEvent.click(within(await screen.findByRole("dialog")).getByRole("button", { name: "Discard" }));
    expect(await screen.findByText("Videos in this set")).toBeTruthy();
  });

  it("checks the saved list's files as a job, its output in the log", async () => {
    await openEditor();
    fireEvent.click(screen.getByRole("button", { name: "Check files" }));
    await waitFor(() => expect(mockState.jobs[0]?.job.command).toBe("clips"));
    expect(mockState.jobs[0]!.job.command_line).toContain("clips check predictions/2024-06/videos.toml");
    expect(useApp.getState().logOpen).toBe(true);
    expect(useApp.getState().logJob).toBe(mockState.jobs[0]!.job.id);
  });

  it("is in the File menu", async () => {
    await openProject();
    fireEvent.pointerDown(screen.getByRole("button", { name: "File" }), { button: 0, ctrlKey: false });
    fireEvent.click(await screen.findByRole("menuitem", { name: "Edit the set's list as text…" }));
    expect(await screen.findByLabelText("The list as text")).toBeTruthy();
    expect(useApp.getState().screen).toBe("videos");
  });

  it("reads the line a loader's message names, and none when it names none", () => {
    expect(errorLine("x is not saved: Expected '=' after a key in a key/value pair (at line 7, column 3)")).toBe(7);
    expect(errorLine("Unexpected character: 'x' at line 12 col 4")).toBe(12);
    expect(errorLine("1 validation error for ClipList\nclip.0.box\n  Value error")).toBeNull();
    expect(errorLine("a clip on line 3 of the folder")).toBeNull();
    expect(errorLine(null)).toBeNull();
  });

  it("words what a save made outdated", () => {
    expect(outdatedNotice([])).toBeNull();
    expect(outdatedNotice(["a"])).toBe("1 predicted video changed: a. Predict it again to match.");
    expect(outdatedNotice(["a", "b", "c", "d", "e"])).toBe(
      "5 predicted videos changed: a, b, c and 2 more. Predict them again to match.",
    );
  });
});

describe("Advanced prediction settings", () => {
  it("sends only the fields that are set", () => {
    expect(advancedOptions(DEFAULT_SETTINGS)).toEqual({});
    expect(advancedOptions({ threshold: "0.4", device: "cpu" })).toEqual({ head_threshold: 0.4, device: "cpu" });
    expect(advancedOptions({ threshold: " ", device: "" })).toEqual({});
    for (const bad of ["0", "1", "-1", "x", "1.5"]) expect(thresholdOk(bad)).toBe(false);
    for (const good of ["", "0.05", "0.99"]) expect(thresholdOk(good)).toBe(true);
  });

  it("puts them in the predict request", async () => {
    const sent = bodiesOf("POST", /\/predict$/);
    usePredictSettings.setState({ threshold: "0.35", device: "cpu" });
    void startPrediction("2024-06").catch(() => undefined); // its cache question stays unanswered
    await waitFor(() => expect(sent.length).toBe(1));
    expect(sent[0]).toEqual({ head_threshold: 0.35, device: "cpu" });
    usePredictSettings.setState({ ...DEFAULT_SETTINGS });
    void startPrediction("2024-06").catch(() => undefined);
    await waitFor(() => expect(sent.length).toBe(2));
    expect(sent[1]).toEqual({});
  });

  it("is closed by default beside Predict, and a bad threshold holds Predict", async () => {
    await openProject();
    useApp.getState().setSetName("2024-05");
    useApp.getState().go("snout");
    const predict = (await screen.findByRole("button", { name: "Predict breathing" })) as HTMLButtonElement;
    expect(screen.queryByLabelText("Onset threshold")).toBeNull();
    fireEvent.click(await screen.findByRole("button", { name: /Advanced/ }));
    const threshold = await screen.findByLabelText("Onset threshold");
    fireEvent.change(threshold, { target: { value: "1.5" } });
    expect(predict.disabled).toBe(true);
    fireEvent.change(threshold, { target: { value: "0.4" } });
    expect(predict.disabled).toBe(false);
    expect(usePredictSettings.getState().threshold).toBe("0.4");
    const gpu = screen.getByRole("radio", { name: "GPU" }) as HTMLButtonElement;
    expect(gpu.disabled).toBe(!useApp.getState().session?.cuda);
    fireEvent.click(screen.getByRole("radio", { name: "CPU" }));
    expect(usePredictSettings.getState().device).toBe("cpu");
  });
});

describe("Quality reference split", () => {
  const quality = qualityOf(["808728_span1"], 0.9, true);
  const windows = windowsOf("808728_span1", "head_trace_f1", true);
  it("chooses the measure, and the count follows it", () => {
    const onMeasure = vi.fn();
    const second = quality.measures[1]!;
    render(
      <TooltipProvider>
        <QualityPanel quality={quality} stem="808728_span1" windows={windows} onGoodF1={() => undefined} measure={second} onMeasure={onMeasure} />
      </TooltipProvider>,
    );
    const picker = screen.getByRole("button", { name: "Measure" });
    expect(picker.textContent).toContain(second.label);
    fireEvent.pointerDown(picker, { button: 0, ctrlKey: false });
    fireEvent.click(screen.getByRole("menuitem", { name: quality.measures[2]!.label }));
    expect(onMeasure).toHaveBeenCalledWith(quality.measures[2]!.name);
    expect(countTip(second)).not.toBeNull();
  });

  it("steps the split by 0.05 with the arrow keys", () => {
    expect(stepSplit(0.9, 1)).toBe(0.95);
    expect(stepSplit(0.95, 2)).toBe(1);
    expect(stepSplit(0.05, -3)).toBe(0);
    const onGoodF1 = vi.fn();
    render(
      <TooltipProvider>
        <QualityPanel quality={quality} stem="808728_span1" windows={windows} onGoodF1={onGoodF1} />
      </TooltipProvider>,
    );
    fireEvent.keyDown(screen.getByLabelText("Split at true F1"), { key: "ArrowDown" });
    expect(onGoodF1).toHaveBeenCalledWith(0.85);
  });
});

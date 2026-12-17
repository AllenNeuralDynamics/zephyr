// The Train path's Videos and Snout steps against the mocks: a new list, its videos with
// their sensor files, Check files per video, add and remove, the crop size and frame
// (asked first when crops exist), exclude and the Boxes keys.
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { AppShell } from "@/components/shell/AppShell";
import { clipName, parseCheck, rowCheck } from "@/components/train-lists/checks";
import { deriveOf, listNameFor } from "@/components/train-lists/naming";
import { useSelection } from "@/lib/selection";
import { startNewList } from "@/lib/trainNav";
import type { Job, TrainVideoRow } from "@/lib/types";
import { TRAIN_LIST } from "@/mocks/train";
import { useApp } from "@/store";
import { useLists } from "@/stores/lists";

vi.mock("@/components/Tracks", () => ({ OVERVIEW_PX: 1600, Tracks: () => null }));
// jsdom has no EventSource: a job is followed by asking the server until it ends.
vi.mock("@/lib/jobs", async (actual) => {
  const real = await actual<typeof import("@/lib/jobs")>();
  const { listJobs } = await import("@/lib/api");
  const { isFinished, useApp } = await import("@/store");
  const runJob = async (job: Job) => {
    for (;;) {
      const now = (await listJobs()).find((j) => j.id === job.id) ?? job;
      useApp.getState().upsertJob(now);
      if (isFinished(now)) return now;
      await new Promise((r) => setTimeout(r, 50));
    }
  };
  return { ...real, runJob };
});

function withSize(w = 1000, h = 700) {
  vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(w);
  vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(h);
}

async function openTrain(step: "train-videos" | "train-snout" = "train-videos") {
  withSize();
  useSelection.setState({ set: null, keys: [], anchor: null, view: "grid" });
  render(<AppShell />);
  fireEvent.click(await screen.findByText("df-side-camera"));
  await waitFor(() => expect(useApp.getState().project?.lists.length).toBe(1));
  useLists.setState({ listName: TRAIN_LIST });
  useApp.getState().go(step);
}

describe("Train Videos", () => {
  it("shows which videos have a sensor, and Check files' result per video", async () => {
    await openTrain();
    await screen.findAllByText(/5 videos, 4 with a sensor, 5 sessions/);
    expect(screen.getAllByRole("img", { name: "sensor" })).toHaveLength(4);
    expect(screen.getAllByRole("img", { name: "no sensor" })).toHaveLength(1);
    expect(screen.getByText("no sensor")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Check files" }));
    const refused = await screen.findByRole("button", { name: "1 refused" }, { timeout: 10_000 });
    const panel = await screen.findByRole("list", { name: "Refused" });
    expect(within(panel).getByText(/3601 frames but its timestamps 3600 rows/)).toBeTruthy();
    expect(screen.getAllByText("files ok")).toHaveLength(4);
    fireEvent.click(refused);
    expect(screen.queryByRole("list", { name: "Refused" })).toBeNull();

    fireEvent.click(screen.getByRole("radio", { name: "List" }));
    expect(screen.getAllByText("files ok")).toHaveLength(4);
  });

  it("removes the selected videos after asking, and adds videos from a folder", async () => {
    await openTrain();
    const card = await screen.findByRole("button", { name: /811302_2024-05-15_FaceCamera: no sensor/ });
    fireEvent.click(card);
    fireEvent.keyDown(window, { key: "Delete" });
    const ask = await screen.findByRole("dialog", { name: /Take 811302_2024-05-15_FaceCamera out of this list/ });
    fireEvent.click(within(ask).getByRole("button", { name: "Remove 1 video" }));
    await screen.findAllByText(/4 videos, 4 with a sensor, 4 sessions/);

    fireEvent.click(screen.getByRole("button", { name: "Add videos" }));
    const dialog = await screen.findByRole("dialog", { name: /Add videos to/ });
    const path = await within(dialog).findByLabelText("Path");
    fireEvent.change(path, { target: { value: "/home/ana/videos/2024-05-sessions" } });
    fireEvent.keyDown(path, { key: "Enter" });
    const add = await within(dialog).findByRole("button", { name: "Add this video" }, { timeout: 3000 });
    expect(within(dialog).getByText(/already in the list/).textContent).toBe("4 already in the list");
    await waitFor(() => expect((add as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(add);
    await screen.findAllByText(/5 videos, 4 with a sensor, 5 sessions/, undefined, { timeout: 4000 });
  }, 15000);

  it("makes a new list from a folder, its naming on demand, and opens it on Snout", async () => {
    await openTrain();
    startNewList();
    const path = await screen.findByLabelText("Path");
    fireEvent.change(path, { target: { value: "/home/ana/videos/2024-05-sessions" } });
    fireEvent.keyDown(path, { key: "Enter" });
    expect((await screen.findByText(/without a sensor file/)).textContent).toBe("1 without a sensor file");
    expect((screen.getByLabelText("List name") as HTMLInputElement).value).toBe("2024-05-sessions");
    expect(screen.queryByLabelText("Name pattern")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Other file names" }));
    expect(screen.getByLabelText("Breathing file")).toBeTruthy();

    fireEvent.change(screen.getByLabelText("List name"), { target: { value: TRAIN_LIST } });
    const make = screen.getByRole("button", { name: "Make the list" }) as HTMLButtonElement;
    await waitFor(() => expect(make.disabled).toBe(true)); // that name is taken
    fireEvent.change(screen.getByLabelText("List name"), { target: { value: "pilot" } });
    fireEvent.click(screen.getByRole("radio", { name: "1/2" }));
    // ``clips scan`` takes no video without its sensor file: narrow the files first.
    await new Promise((r) => setTimeout(r, 400));
    expect(make.disabled).toBe(true);
    fireEvent.change(screen.getByLabelText("Files"), { target: { value: "80*_FaceCamera.mp4" } });
    await screen.findByText("every video has a sensor file");
    await waitFor(() => expect(make.disabled).toBe(false));
    fireEvent.click(make);
    await waitFor(() => expect(useApp.getState().screen).toBe("train-snout"), { timeout: 5000 });
    expect(useLists.getState().listName).toBe("pilot");
    await screen.findByRole("img", { name: /Frame of .*: click the snout/ });
    expect(screen.getByRole("button", { name: "Downsample to" }).textContent).toContain("320 × 240");
  }, 15000);

  it("counts names the pattern misses as not matching only, and opens their naming", async () => {
    await openTrain();
    startNewList();
    const path = await screen.findByLabelText("Path");
    fireEvent.change(path, { target: { value: "/home/ana/videos/2024-05-sessions" } });
    fireEvent.keyDown(path, { key: "Enter" });
    await screen.findByText(/without a sensor file/);
    fireEvent.click(screen.getByRole("button", { name: "Other file names" }));
    fireEvent.change(screen.getByLabelText("Name pattern"), { target: { value: "(?P<group>nothing-is-named-so)" } });
    const found = screen.getByRole("complementary", { name: "Found" });
    await waitFor(() => expect(found.textContent).toMatch(/\d+ names do not match the pattern/), { timeout: 3000 });
    // No file is looked for without a match: no "without" counts, no frame rate asked.
    expect(screen.queryByText(/without a timestamps file/)).toBeNull();
    expect(screen.queryByText(/without a sensor file/)).toBeNull();
    expect(screen.queryByText("Frames per second")).toBeNull();
    expect(screen.getByRole("button", { name: "Other file names" }).getAttribute("aria-expanded")).toBe("true");
  }, 15000);

  it("edits the list as text with Check files and Close", async () => {
    await openTrain();
    fireEvent.click(await screen.findByRole("button", { name: "Edit as text" }));
    await screen.findByText(`${TRAIN_LIST}.toml`);
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    await screen.findByRole("button", { name: "Edit as text" });
  });
});

describe("Train Snout", () => {
  it("asks once before resizing placed crops, then changes the frame", async () => {
    await openTrain("train-snout");
    await screen.findByRole("img", { name: /Frame of/ });
    expect(screen.getByLabelText("Crop size in pixels").textContent).toBe("96");
    fireEvent.click(screen.getByRole("button", { name: "Larger crop" }));
    const ask = await screen.findByRole("dialog", { name: "Make every crop 104 px?" });
    expect(within(ask).getByText(/5 placed crops keep their centre/)).toBeTruthy();
    fireEvent.click(within(ask).getByRole("button", { name: "Resize" }));
    await waitFor(() => expect(screen.getByLabelText("Crop size in pixels").textContent).toBe("104"));

    fireEvent.click(screen.getByRole("button", { name: "Downsample to" }));
    fireEvent.click(await screen.findByRole("button", { name: /1\/4/ }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Downsample to" }).textContent).toContain("160 × 120"));
    expect(screen.queryByRole("dialog")).toBeNull(); // agreed once this visit
    expect(screen.getByLabelText("Crop size in pixels").textContent).toBe("104");

    fireEvent.click(screen.getByRole("button", { name: "Downsample to" }));
    fireEvent.change(await screen.findByLabelText("Width"), { target: { value: "400" } });
    fireEvent.change(screen.getByLabelText("Height"), { target: { value: "300" } });
    fireEvent.click(screen.getByRole("button", { name: "Apply" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Downsample to" }).textContent).toContain("400 × 300"));
  });

  it("says a video setting was set in its panel, not as a problem in the status bar", async () => {
    await openTrain("train-snout");
    await screen.findByRole("img", { name: /Frame of/ });
    fireEvent.click(screen.getByRole("button", { name: "Settings" }));
    const scale = await screen.findByLabelText("Input scale");
    fireEvent.change(scale, { target: { value: "2" } });
    fireEvent.submit(scale.closest("form")!);
    expect((await screen.findByRole("status")).textContent).toMatch(/^Input scale 2 set/);
    expect(useApp.getState().notice).toBeNull();
  });

  it("excludes a recording with X, uses it again, and moves on with N", async () => {
    await openTrain("train-snout");
    await screen.findByRole("img", { name: /Frame of/ });
    fireEvent.keyDown(window, { key: "x" });
    await waitFor(() => expect(screen.getAllByRole("option")[0]!.getAttribute("data-state")).toBe("excluded"));
    expect(screen.getByRole("button", { name: "Excluded" }).getAttribute("aria-pressed")).toBe("true");
    fireEvent.click(screen.getByRole("button", { name: "Excluded" }));
    await waitFor(() => expect(screen.getAllByRole("option")[0]!.getAttribute("data-state")).not.toBe("excluded"));
    fireEvent.keyDown(window, { key: "n" });
    expect(screen.getAllByRole("option")[1]!.getAttribute("aria-selected")).toBe("true");
    fireEvent.keyDown(window, { key: "r" });
    await waitFor(() => expect(screen.getAllByRole("option")[1]!.getAttribute("data-state")).toBe("todo"));
    fireEvent.keyDown(window, { key: "c" });
    await waitFor(() => expect(screen.getAllByRole("option")[1]!.getAttribute("data-state")).toBe("placed"));
  });
});

describe("Train list helpers", () => {
  it("reads clips check's report and gives each recording its result", () => {
    const parsed = parseCheck([
      "$ zephyr clips check clips.toml",
      "ok  data/video_face_1_part_1  [1]  timestamps 600 camera_hz 30.0",
      "BAD data/video_face_2_part_1  [2]  timestamps 600",
      "      - thermistor /x/thermistor_2_part_1.parquet does not exist",
      "      - no crop box: place one in `zephyr app` (Snout)",
      "1 of 2 clip(s) ok",
    ]);
    expect(parsed.summary).toBe("1 of 2 clip(s) ok");
    expect(parsed.clips.map((c) => [c.name, c.ok, c.problems.length])).toEqual([
      ["data/video_face_1_part_1", true, 0],
      ["data/video_face_2_part_1", false, 2],
    ]);
    expect(clipName("/d/data/video_face_2_part_1.mp4")).toBe("data/video_face_2_part_1");
    const row = { parts: [{ stem: "video_face_2_part_1", video: "/d/data/video_face_2_part_1.mp4" }] } as unknown as TrainVideoRow;
    const c = rowCheck({ ...parsed, at: 0 }, row)!;
    expect(c.problems).toHaveLength(2);
    expect(c.files).toEqual(["thermistor /x/thermistor_2_part_1.parquet does not exist"]);
  });

  it("reads a list's [derive] and names a list after its folder", () => {
    const text = '[preprocess]\ntarget_size = [64, 48]\n\n[derive]\npattern = "(?P<group>\\\\d+)_cam"\nthermistor = \'{group}.parquet\'\n\n[[clip]]\nvideo = "a.mp4"\n';
    expect(deriveOf(text)).toEqual({ pattern: "(?P<group>\\d+)_cam", thermistor: "{group}.parquet" });
    expect(listNameFor("my videos!", ["my-videos"])).toBe("my-videos-2");
  });
});

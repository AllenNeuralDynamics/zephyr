// Add data: one recording by its files. The session defaults to the video's stem, the
// frame rate its metadata states is prefilled and marked, the timestamps and sensor files
// found next to the video fill their fields (never one filled by hand), and Add sends
// what was chosen.
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { Job } from "@/lib/types";
import { TRAIN_LIST } from "@/mocks/train";
import { HOME } from "@/mocks/data";
import { mockState, server } from "@/test/setup";
import { AddDataDialog, type AddDataTarget } from "./AddData";
import { TooltipProvider } from "./ui/tooltip";

const RIG = "/home/ana/videos/rig-b";
const JOB: Job = { id: "j1", command: "annotate", command_line: "annotate", label: "Reading", state: "queued", progress: null, returncode: null };

function capture(route: string) {
  const sent: unknown[] = [];
  server.use(
    http.post(`*/api${route}`, async ({ request }) => {
      sent.push(await request.json());
      return HttpResponse.json({ job: JOB });
    }),
  );
  return sent;
}

function open(target: AddDataTarget) {
  const onStarted = vi.fn();
  render(
    <TooltipProvider>
      <AddDataDialog open onOpenChange={() => undefined} target={target} start={RIG} onStarted={onStarted} />
    </TooltipProvider>,
  );
  return onStarted;
}

/** Browse for a file and choose it with a double-click in the server's folder. */
async function choose(what: string, name: string) {
  fireEvent.click(screen.getByRole("button", { name: `Browse for the ${what}` }));
  const browser = await screen.findByRole("dialog", { name: new RegExp(`Choose (the|its) ${what}`) });
  fireEvent.doubleClick(await within(browser).findByRole("option", { name: new RegExp(name) }));
  await waitFor(() => expect(screen.queryByRole("dialog", { name: new RegExp(`Choose (the|its) ${what}`) })).toBeNull());
}

describe("Add data", () => {
  // The dialog opens inside a project: the list and the set it adds to are its own.
  beforeEach(() => {
    mockState.project = mockState.projects.get(`${HOME}/projects/df-side-camera`)!;
  });

  it("on a list: session from the stem, the stated rate prefilled and marked, Add sends the choices", async () => {
    const sent = capture(`/train/lists/${TRAIN_LIST}/clip`);
    server.use(
      http.get(`*/api/train/lists/${TRAIN_LIST}/groups`, () =>
        HttpResponse.json({ list: TRAIN_LIST, groups: [{ name: "806527_2024-05-14", clips: 1, sensed: 1, excluded: 0 }] }),
      ),
    );
    const onStarted = open({ kind: "list", name: TRAIN_LIST });
    expect((screen.getByRole("button", { name: "Add" }) as HTMLButtonElement).disabled).toBe(true);

    await choose("video", "mouse A day1.avi");
    expect(screen.getByLabelText("Video chosen").textContent).toBe("mouse A day1.avi");
    expect((screen.getByLabelText("Session") as HTMLInputElement).value).toBe("mouse A day1");
    const fps = screen.getByLabelText("Frames per second") as HTMLInputElement;
    await waitFor(() => expect(fps.value).toBe("59.94"));
    expect(screen.getByRole("note").textContent).toBe("from the file: 59.94 fps — check it");
    // The list's sessions are offered, to keep a recording with others.
    await waitFor(() => expect([...document.querySelectorAll("datalist option")].map((o) => o.getAttribute("value"))).toEqual(["806527_2024-05-14"]));

    await choose("sensor file", "breathing.csv");
    expect(screen.getByLabelText("Sensor file chosen").textContent).toBe("breathing.csv");
    // A timestamps file is the default timing: none chosen yet, so Add waits.
    expect((screen.getByRole("button", { name: "Add" }) as HTMLButtonElement).disabled).toBe(true);
    fireEvent.click(screen.getByRole("radio", { name: "Frame rate" }));
    fireEvent.click(screen.getByRole("button", { name: "Add" }));
    await waitFor(() => expect(onStarted).toHaveBeenCalledWith(JOB, RIG));
    expect(sent).toEqual([{ video: `${RIG}/mouse A day1.avi`, frame_rate: 59.94, group: "mouse A day1", thermistor: `${RIG}/breathing.csv` }]);
  });

  it("a rate typed over the stated one loses the mark; a session typed is kept", async () => {
    const sent = capture(`/train/lists/${TRAIN_LIST}/clip`);
    open({ kind: "list", name: TRAIN_LIST });
    fireEvent.change(screen.getByLabelText("Session"), { target: { value: "806527_2024-05-14" } });
    await choose("video", "mouse A day1.avi");
    expect((screen.getByLabelText("Session") as HTMLInputElement).value).toBe("806527_2024-05-14");
    const fps = screen.getByLabelText("Frames per second") as HTMLInputElement;
    await waitFor(() => expect(fps.value).toBe("59.94"));
    fireEvent.change(fps, { target: { value: "60" } });
    expect(screen.queryByRole("note")).toBeNull();
    expect((screen.getByRole("radio", { name: "Frame rate" }) as HTMLInputElement).checked).toBe(true);
    fireEvent.click(screen.getByRole("button", { name: "Add" }));
    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent[0]).toEqual({ video: `${RIG}/mouse A day1.avi`, frame_rate: 60, group: "806527_2024-05-14" });
  });

  it("on a set: no session and no sensor, the video and its timestamps file", async () => {
    const sent = capture("/measure/sets/2024-06/clip");
    const onStarted = open({ kind: "set", name: "2024-06" });
    expect(screen.queryByLabelText("Session")).toBeNull();
    expect(screen.queryByText("Sensor file")).toBeNull();
    await choose("video", "mouse A day1.avi");
    await choose("timestamps file", "mouse A day1 frames.csv");
    expect((screen.getByRole("radio", { name: "Timestamps file" }) as HTMLInputElement).checked).toBe(true);
    fireEvent.click(screen.getByRole("button", { name: "Add" }));
    await waitFor(() => expect(onStarted).toHaveBeenCalled());
    expect(sent).toEqual([{ video: `${RIG}/mouse A day1.avi`, timestamps: `${RIG}/mouse A day1 frames.csv` }]);
  });

  const NAMED = "video_face_812207_part_1";
  const found = () => screen.queryAllByText("found next to the video");

  it("a video with its files next to it: both filled and marked, timestamps selected", async () => {
    const sent = capture(`/train/lists/${TRAIN_LIST}/clip`);
    open({ kind: "list", name: TRAIN_LIST });
    fireEvent.click(screen.getByRole("radio", { name: "Frame rate" }));
    await choose("video", `${NAMED}.avi`);
    await waitFor(() => expect(screen.getByLabelText("Timestamps file chosen").textContent).toBe(`${NAMED}.parquet`));
    expect(screen.getByLabelText("Sensor file chosen").textContent).toBe("thermistor_812207_part_1.parquet");
    expect((screen.getByRole("radio", { name: "Timestamps file" }) as HTMLInputElement).checked).toBe(true);
    expect(found()).toHaveLength(2);
    fireEvent.click(screen.getByRole("button", { name: "Add" }));
    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent[0]).toEqual({ video: `${RIG}/${NAMED}.avi`, timestamps: `${RIG}/${NAMED}.parquet`, group: NAMED, thermistor: `${RIG}/thermistor_812207_part_1.parquet` });
  });

  it("an edit takes the mark off; another video takes the found files with it", async () => {
    open({ kind: "list", name: TRAIN_LIST });
    await choose("video", `${NAMED}.avi`);
    await waitFor(() => expect(found()).toHaveLength(2));
    await choose("sensor file", "breathing.csv");
    expect(found()).toHaveLength(1);
    await choose("video", "mouse A day1.avi");
    await waitFor(() => expect(screen.getByLabelText("Timestamps file chosen").textContent).toBe("None"));
    expect(screen.getByLabelText("Sensor file chosen").textContent).toBe("breathing.csv");
    expect(found()).toHaveLength(0);
  });

  it("nothing next to the video: the fields stay empty and the rate is prefilled", async () => {
    open({ kind: "list", name: TRAIN_LIST });
    await choose("video", "mouse A day1.avi");
    await waitFor(() => expect((screen.getByLabelText("Frames per second") as HTMLInputElement).value).toBe("59.94"));
    expect(screen.getByLabelText("Timestamps file chosen").textContent).toBe("None");
    expect(screen.getByLabelText("Sensor file chosen").textContent).toBe("None");
    expect(found()).toHaveLength(0);
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("a field filled by hand is never replaced by a found file", async () => {
    open({ kind: "list", name: TRAIN_LIST });
    await choose("sensor file", "breathing.csv");
    await choose("timestamps file", "mouse A day1 frames.csv");
    await choose("video", `${NAMED}.avi`);
    await waitFor(() => expect((screen.getByLabelText("Frames per second") as HTMLInputElement).value).toBe("59.94"));
    expect(screen.getByLabelText("Timestamps file chosen").textContent).toBe("mouse A day1 frames.csv");
    expect(screen.getByLabelText("Sensor file chosen").textContent).toBe("breathing.csv");
    expect(found()).toHaveLength(0);
  });

  it("on a set: only the timestamps file is looked for", async () => {
    const sent = capture("/measure/sets/2024-06/clip");
    open({ kind: "set", name: "2024-06" });
    await choose("video", `${NAMED}.avi`);
    await waitFor(() => expect(screen.getByLabelText("Timestamps file chosen").textContent).toBe(`${NAMED}.parquet`));
    expect(found()).toHaveLength(1);
    fireEvent.click(screen.getByRole("button", { name: "Add" }));
    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent[0]).toEqual({ video: `${RIG}/${NAMED}.avi`, timestamps: `${RIG}/${NAMED}.parquet` });
  });

  it("says what the server refused", async () => {
    server.use(http.post("*/api/measure/sets/2024-06/clip", () => HttpResponse.json({ detail: "mouse A day1.avi is in predictions/2024-06 already", reason: "listed" }, { status: 400 })));
    open({ kind: "set", name: "2024-06" });
    await choose("video", "mouse A day1.avi");
    fireEvent.click(screen.getByRole("radio", { name: "Frame rate" }));
    await waitFor(() => expect((screen.getByLabelText("Frames per second") as HTMLInputElement).value).toBe("59.94"));
    fireEvent.click(screen.getByRole("button", { name: "Add" }));
    expect(await screen.findByText(/already/)).toBeTruthy();
  });
});

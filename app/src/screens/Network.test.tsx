import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AppShell } from "@/components/shell/AppShell";
import { carryText } from "@/components/NetworkDialogs";
import { copyName, networkName, setNameProblem, useNetworkDialog } from "@/lib/network";
import { useMeasureNav } from "@/lib/measureNav";
import { startInferenceProject } from "@/lib/project";
import { mockState } from "@/test/setup";
import { useApp } from "@/store";

vi.mock("@/components/Tracks", () => ({ OVERVIEW_PX: 1600, Tracks: () => null }));

const ROOT = "/home/ana/projects/df-side-camera";
const V4 = `${ROOT}/experiments/side-v4/runs/0/best.pt`;
const WIDE = `${ROOT}/experiments/wide-v1/runs/0/best.pt`;

beforeEach(() => useNetworkDialog.setState({ open: null }, true));

async function openProject() {
  render(<AppShell />);
  fireEvent.click(await screen.findByText("df-side-camera"));
  await waitFor(() => expect(useApp.getState().setName).toBe("2024-06"));
}

/** Choose *label* in the dialog's network picker. */
async function pick(dialog: HTMLElement, label: string) {
  const trigger = within(dialog).getByRole("button", { name: "Network" });
  fireEvent.pointerDown(trigger, { button: 0, ctrlKey: false });
  fireEvent.click(await screen.findByRole("menuitem", { name: label }));
}

describe("names", () => {
  it("names a network by its file, or its run for best.pt, and proposes <set>-<network>", () => {
    expect(networkName("/p/experiments/side-v4/runs/seed-2/best.pt")).toBe("seed-2");
    expect(networkName("C:\\nets\\wide.pt")).toBe("wide");
    expect(copyName("2024-06", "/m/side-v4.pt", ["2024-06", "2024-06-side-v4"])).toBe("2024-06-side-v4-2");
    expect(copyName("2024-06", "/p/runs/0/best.pt", [], "wide / v1")).toBe("2024-06-wide-v1");
    expect(setNameProblem("ok-name", [])).toBeNull();
    expect(setNameProblem("../x", [])).not.toBeNull();
    expect(setNameProblem("con", [])).toBe("A name Windows keeps for a device");
    expect(setNameProblem("a", ["a"])).toBe("A set of this name exists");
  });

  it("says what the copy keeps", () => {
    const plan = { videos: 5, placed: 3, carry: true, why: null, frame: [[640, 480], [640, 480]], crop: [160, 160] } as const;
    expect(carryText({ ...plan, frame: [[640, 480], [640, 480]], crop: [160, 160] })).toContain("The 3 crops come along");
    expect(carryText({ ...plan, carry: false, why: "its frames are 800x600, not 640x480", frame: [[640, 480], [800, 600]], crop: [160, 200] })).toBe(
      "No crop comes along: its frames are 800x600, not 640x480. You place them again on the Snout step.",
    );
  });
});

describe("the top bar", () => {
  it("shows the open set's network, whole on hover, and each set's in the switcher", async () => {
    await openProject();
    const chip = await screen.findByRole("button", { name: "Network: side-v3 / runs / 0" });
    expect(chip.getAttribute("title")).toBe(`${ROOT}/experiments/side-v3/runs/0/best.pt`);
    fireEvent.pointerDown(screen.getByRole("button", { name: /2024-06/ }), { button: 0, ctrlKey: false });
    const items = await screen.findAllByRole("menuitem");
    expect(items.find((i) => i.textContent?.includes("2024-05"))!.textContent).toContain("side-v3 / runs / 0");
  });
});

describe("Change network", () => {
  it("states the new set first, keeps the crops for the same sizes, and lands on Snout without predicting", async () => {
    await openProject();
    const before = structuredClone(mockState.set("2024-06")); // made on first use, as the server would
    const predicts: string[] = [];
    const { server } = await import("@/test/setup");
    server.events.on("request:start", ({ request }) => {
      if (request.url.includes("/predict")) predicts.push(request.url);
    });
    fireEvent.pointerDown(screen.getByRole("button", { name: /^Network:/ }), { button: 0, ctrlKey: false });
    fireEvent.click(await screen.findByRole("menuitem", { name: "Change network…" }));
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByRole("button", { name: "Make the set" })).toHaveProperty("disabled", true);
    await pick(dialog, "side-v4");
    const name = (await within(dialog).findByLabelText("New set")) as HTMLInputElement;
    expect(name.value).toBe("2024-06-side-v4");
    const holds = within(dialog).getByRole("list", { name: "What the new set holds" });
    expect(holds.textContent).toContain("5 videos");
    expect(holds.textContent).toContain("The 3 crops come along");
    fireEvent.click(within(dialog).getByRole("button", { name: "Make the set" }));
    await waitFor(() => expect(useApp.getState().setName).toBe("2024-06-side-v4"));
    expect(useApp.getState().screen).toBe("snout");
    const copy = mockState.sets.get("2024-06-side-v4")!;
    expect(copy.checkpoint).toBe(V4);
    expect(copy.videos.filter((v) => v.placed)).toHaveLength(3);
    expect(mockState.sets.get("2024-06")).toEqual(before); // the set copied is untouched
    expect(useApp.getState().project!.sets.find((s) => s.name === "2024-06-side-v4")!.checkpoint).toBe(V4);
    expect(predicts).toEqual([]);
  });

  it("says no crop comes along for other sizes, and asks for another name when it is taken", async () => {
    await openProject();
    useNetworkDialog.setState({ open: "change" });
    const dialog = await screen.findByRole("dialog");
    await pick(dialog, "wide-v1");
    const name = (await within(dialog).findByLabelText("New set")) as HTMLInputElement;
    expect(within(dialog).getByRole("list", { name: "What the new set holds" }).textContent).toContain(
      "No crop comes along: its frames are 800x600, not 640x480",
    );
    fireEvent.change(name, { target: { value: "2024-05" } });
    expect(within(dialog).getByText("A set of this name exists")).toBeTruthy();
    expect(within(dialog).getByRole("button", { name: "Make the set" })).toHaveProperty("disabled", true);
    // Taken on the server only (made elsewhere since the page loaded): the 409 asks again.
    mockState.sets.set("taken-elsewhere", structuredClone(mockState.set("2024-06")!));
    fireEvent.change(name, { target: { value: "taken-elsewhere" } });
    fireEvent.click(within(dialog).getByRole("button", { name: "Make the set" }));
    expect(await within(dialog).findByText("A set of this name exists")).toBeTruthy();
    fireEvent.change(name, { target: { value: "2024-06-wide" } });
    fireEvent.click(within(dialog).getByRole("button", { name: "Make the set" }));
    await waitFor(() => expect(useApp.getState().setName).toBe("2024-06-wide"));
    const copy = mockState.sets.get("2024-06-wide")!;
    expect(copy.videos.some((v) => v.placed)).toBe(false);
    expect([copy.frame, copy.box_size]).toEqual([[800, 600], 200]);
    expect(copy.checkpoint).toBe(WIDE);
  });
});

describe("New inference project", () => {
  it("asks for the folder (and to make it a project), then the network, then the videos", async () => {
    render(<AppShell />);
    fireEvent.click(await screen.findByText("New inference project…"));
    expect(await screen.findByText("Choose a folder for the new project")).toBeTruthy();
    const field = screen.getByLabelText("Path");
    fireEvent.change(field, { target: { value: "/home/ana/projects/new-study" } });
    fireEvent.keyDown(field, { key: "Enter" });
    await screen.findByText("Empty folder");
    fireEvent.click(screen.getByRole("button", { name: "Open" }));
    fireEvent.click(await screen.findByRole("button", { name: "Make project" }));
    const dialog = await screen.findByRole("dialog", { name: "Which network?" });
    expect(useApp.getState().project?.name).toBe("new-study");
    expect(useApp.getState().screen).toBe("welcome"); // not yet the videos
    expect(within(dialog).getByRole("button", { name: "Choose the videos" })).toHaveProperty("disabled", true);
  });

  it("goes on to the videos with the chosen network", async () => {
    render(<AppShell />);
    await screen.findByText("New inference project…");
    await startInferenceProject(ROOT);
    const dialog = await screen.findByRole("dialog", { name: "Which network?" });
    await pick(dialog, "wide-v1");
    fireEvent.click(within(dialog).getByRole("button", { name: "Choose the videos" }));
    await waitFor(() => expect(useApp.getState().screen).toBe("videos"));
    expect(useMeasureNav.getState().newSet).toBe(true);
    expect(await screen.findByText("Choose your videos")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Network" }).getAttribute("title")).toBe(WIDE);
  });
});

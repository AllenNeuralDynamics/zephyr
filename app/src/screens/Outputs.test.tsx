import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AppShell } from "@/components/shell/AppShell";
import { formatStamp, splitOutputs } from "@/lib/outputs";
import type { OutputFile } from "@/lib/types";
import { server } from "@/test/setup";
import { useApp } from "@/store";

vi.mock("@/components/Tracks", () => ({ OVERVIEW_PX: 1600, Tracks: () => null }));

afterEach(() => vi.unstubAllGlobals());

async function openBreathing(set: string) {
  render(<AppShell />);
  fireEvent.click(await screen.findByText("df-side-camera"));
  await waitFor(() => expect(useApp.getState().project?.name).toBe("df-side-camera"));
  useApp.getState().setSetName(set);
  useApp.getState().go("review");
  return (await screen.findByRole("button", { name: "See output folder" })) as HTMLButtonElement;
}

describe("See output folder", () => {
  it("lists the set's files, predictions first, and marks those of videos taken out", async () => {
    const copied: string[] = [];
    vi.stubGlobal("navigator", { ...navigator, clipboard: { writeText: async (t: string) => void copied.push(t) } });
    const asked: string[] = [];
    const listen = ({ request }: { request: Request }) => asked.push(`${request.method} ${new URL(request.url).pathname}`);
    server.events.on("request:start", listen);
    fireEvent.click(await openBreathing("2024-05"));
    const dialog = await screen.findByRole("dialog", { name: "Output folder" });
    const path = within(dialog).getByLabelText("Output folder path") as HTMLInputElement;
    await waitFor(() => expect(path.value).toBe("/home/ana/projects/df-side-camera/predictions/2024-05"));

    const groups = within(dialog).getAllByRole("rowgroup");
    expect(groups.map((g) => g.getAttribute("aria-label"))).toEqual(["Predictions", "Other files"]);
    const predictions = within(groups[0]!).getAllByRole("row");
    expect(predictions.every((r) => r.textContent!.includes(".prediction.parquet"))).toBe(true);
    expect(predictions).toHaveLength(7); // six videos and one taken out
    const others = within(groups[1]!).getAllByRole("row").map((r) => r.textContent!);
    expect(others.some((t) => t.includes("predictions.json"))).toBe(true);
    expect(others.some((t) => t.includes(".qc.json"))).toBe(true);
    const gone = predictions.filter((r) => r.textContent!.includes("not in the set"));
    expect(gone).toHaveLength(1);
    expect(gone[0]!.textContent).toContain("806527_span3");
    // Each row: name, video, size, time.
    expect(within(predictions[0]!).getAllByRole("cell")[2]!.textContent).toMatch(/\d+(\.\d)? (KB|MB)/);
    expect(within(predictions[0]!).getAllByRole("cell")[3]!.textContent).toMatch(/^\d{4}-\d\d-\d\d \d\d:\d\d$/);

    fireEvent.click(within(dialog).getByRole("button", { name: "Copy" }));
    await waitFor(() => expect(copied).toEqual([path.value]));
    expect(within(dialog).getByRole("button", { name: "Copied" })).toBeTruthy();

    // Read-only: one listing, nothing written.
    server.events.removeListener("request:start", listen);
    expect(asked.filter((a) => a.endsWith("/outputs"))).toEqual(["GET /api/measure/sets/2024-05/outputs"]);
    expect(asked.filter((a) => !a.startsWith("GET ") && a.includes("/measure/"))).toEqual([]);
    // The Breathing keys stay off while it is open.
    const list = screen.getByRole("listbox", { name: "Videos", hidden: true });
    fireEvent.keyDown(window, { key: "n" });
    expect(within(list).getAllByRole("option", { hidden: true })[0]!.getAttribute("aria-selected")).toBe("true");
  });

  it("says so in one line for a set not predicted yet", async () => {
    fireEvent.click(await openBreathing("2024-06"));
    const dialog = await screen.findByRole("dialog", { name: "Output folder" });
    expect(await within(dialog).findByText("Nothing predicted yet: place the crops on Snout, then Predict breathing.")).toBeTruthy();
    expect(within(dialog).queryByRole("rowgroup", { name: "Predictions" })).toBeNull();
    expect(within(dialog).queryByRole("button", { name: "Download zip" })).toBeNull();
  });
});

describe("output listing helpers", () => {
  const file = (name: string, kind: OutputFile["kind"]): OutputFile => ({
    name,
    kind,
    size: 1,
    modified: "2026-12-16T13:05:00+00:00",
    stem: null,
    listed: null,
  });
  it("puts predictions apart from the rest, keeping order", () => {
    const got = splitOutputs([file("a.prediction.parquet", "prediction"), file("a.qc.json", "report"), file("b.prediction.parquet", "prediction")]);
    expect(got.predictions.map((f) => f.name)).toEqual(["a.prediction.parquet", "b.prediction.parquet"]);
    expect(got.others.map((f) => f.name)).toEqual(["a.qc.json"]);
  });
  it("words a time on this computer's clock", () => {
    const d = new Date(2026, 11, 6, 9, 4);
    expect(formatStamp(d.toISOString())).toBe("2026-12-06 09:04");
    expect(formatStamp("nope")).toBe("");
  });
});

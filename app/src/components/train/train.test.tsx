// The Train screens' pure parts: the Split form's bounds and body, a run's progress, the
// chart's paths and ticks, the run id of a folder, and the editor on a Train clip list.
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { ListEditor, trainListSource } from "@/components/ListEditor";
import { TooltipProvider } from "@/components/ui/tooltip";
import { runIdOf } from "@/lib/api/train";
import { useListEditor } from "@/lib/listDraft";
import type { HistoryRow } from "@/lib/types";
import { keyOf } from "@/mocks/measure";
import { TRAIN_LIST } from "@/mocks/train";
import { mockState } from "@/test/setup";
import { bandOf, niceTicks, pathOf, tickText } from "./LineChart";
import { formatDuration, mergeRows, progressOf, progressText } from "./progress";
import { sortRows } from "./ScoreTable";
import { experimentBody, formProblems, newForm, parseSeeds, splitProblem, withGroups } from "./splitForm";

describe("the Split form", () => {
  const groups = ["a", "b", "c"];
  it("checks names, sides, seeds and zephyr's bounds", () => {
    const form = newForm("clips", groups);
    expect(Object.keys(formProblems(form, []))).toEqual(["name", "sides"]);
    const ready = { ...form, name: "held-out", sides: { a: "train", b: "val", c: "test" } as const };
    expect(formProblems(ready, [])).toEqual({});
    expect(formProblems(ready, ["held-out"]).name).toMatch(/exists/);
    expect(formProblems({ ...ready, name: "-x" }, []).name).toMatch(/starting with a letter/);
    expect(formProblems({ ...ready, epochs: 10001, steps: 0, workers: 65, seeds: "1, 1" }, [])).toEqual({
      epochs: "1 to 10,000",
      steps: "1 to 100,000",
      workers: "0 to 64",
      seeds: "Whole numbers, each once",
    });
    expect(parseSeeds("1, 2 3")).toEqual([1, 2, 3]);
    expect(parseSeeds("1.5")).toBeNull();
  });

  it("draws only with train and test shares and enough sessions", () => {
    const form = newForm("clips", groups);
    expect(splitProblem(form)).toBeNull();
    expect(splitProblem({ ...form, shares: [60, 20, 0] })).toMatch(/Train and test/);
    expect(splitProblem({ ...form, shares: [60, 20, 101] })).toMatch(/0 to 100/);
    expect(splitProblem(withGroups(form, ["a", "b"]))).toMatch(/2 sessions cannot fill 3 sides/);
    expect(splitProblem({ ...withGroups(form, ["a", "b"]), shares: [50, 0, 50] })).toBeNull();
  });

  it("keeps the sides of sessions still in the list", () => {
    const form = { ...newForm("clips", groups), sides: { a: "train", b: "test", c: null } as const };
    expect(withGroups(form, ["b", "d"]).sides).toEqual({ b: "test", d: null });
    expect(withGroups(form, groups)).toBe(form);
  });

  it("sends the machine only when set", () => {
    const form = { ...newForm("clips", groups), name: "x", sides: { a: "train", b: null, c: "test" } as const };
    expect(experimentBody(form)).toEqual({ name: "x", list: "clips", train: ["a"], val: [], test: ["c"], seeds: [1], epochs: 200, steps_per_epoch: 200 });
    expect(experimentBody({ ...form, device: "cpu", amp: "off", workers: 0 })).toMatchObject({ device: "cpu", amp: "off", num_workers: 0 });
  });
});

describe("a run's progress", () => {
  const rows: HistoryRow[] = [0, 1, 2, 3].map((epoch) => ({ epoch, seconds: 60, since_best: epoch === 2 ? 0 : 1 }));
  it("says the epoch, time per epoch, time trained and a rough time left while it trains", () => {
    const run = { planned: 10, running: true, queued: false, stopped: false, finished: false };
    const p = progressOf(rows, run);
    expect(p).toMatchObject({ epochs: 4, elapsed: 240, perEpoch: 60, left: 360, best: 3 });
    expect(progressText(p, run)).toBe("epoch 4 of 10 · 60 s per epoch · trained 4 min · at most 6 min left");
    const stopped = { ...run, running: false, stopped: true };
    expect(progressText(progressOf(rows, stopped), stopped)).toMatch(/stopped: Resume continues it$/);
    expect(progressText(progressOf([], { ...run, running: false, queued: true }), { ...run, running: false, queued: true })).toBe("Waiting for its turn");
  });

  it("formats durations and merges pages of rows", () => {
    expect([formatDuration(45), formatDuration(600), formatDuration(7500)]).toEqual(["45 s", "10 min", "2 h 05 min"]);
    expect(mergeRows(rows.slice(0, 2), rows.slice(2), 2)).toHaveLength(4);
    expect(mergeRows(rows.slice(0, 2), rows.slice(3), 3)).toHaveLength(2); // a gap: kept
    expect(mergeRows(rows, rows.slice(0, 2), 0)).toHaveLength(2); // read again from the start
  });
});

describe("the chart", () => {
  const sx = (v: number) => v * 10;
  const sy = (v: number) => 100 - v * 100;
  it("breaks lines at missing values and bands between lows and highs", () => {
    expect(pathOf([1, 2, 3, 4], [0.5, null, 0.2, 0.3], sx, sy)).toBe("M10.0 50.0M30.0 80.0L40.0 70.0");
    expect(bandOf([1, 2], [0, 0.1], [0.5, 0.6], sx, sy)).toBe("M10.0 50.0L20.0 40.0L20.0 90.0L10.0 100.0Z");
  });
  it("ticks round values with the decimals their step needs", () => {
    expect(niceTicks(0, 1, 4)).toEqual([0, 0.25, 0.5, 0.75, 1]);
    const fine = niceTicks(0.83, 0.86, 3);
    expect(fine.length).toBeGreaterThanOrEqual(2);
    expect(fine.every((v) => v >= 0.83 && v <= 0.86)).toBe(true);
    expect(new Set(fine.map((v) => tickText(v, fine))).size).toBe(fine.length);
    expect(tickText(0.25, [0, 0.25])).toBe("0.25");
    expect(tickText(0.84, [0.83, 0.84])).toBe("0.84");
  });
  it("sorts scores with missing values last", () => {
    const rows = [1, null, 3].map((v, i) => ({ key: String(i), text: {}, values: { c: v } }));
    expect(sortRows(rows, "c", true, false).map((r) => r.key)).toEqual(["2", "0", "1"]);
    expect(sortRows(rows, "c", false, false).map((r) => r.key)).toEqual(["0", "2", "1"]);
  });
});

it("names a run folder as the server does", () => {
  expect(runIdOf("/home/ana/runs/x/seed-1")).toBe(keyOf("/home/ana/runs/x/seed-1"));
  // UTF-8 then URL-safe base64, as Python's urlsafe_b64encode(path.encode()) without "="
  expect(runIdOf("C:/Users/ana/runs/é/seed-2")).toBe("QzovVXNlcnMvYW5hL3J1bnMvw6kvc2VlZC0y");
  expect(runIdOf("C:\\a\\b\\")).toBe(runIdOf("C:/a/b"));
});

describe("the text editor on a Train clip list", () => {
  it("reads and saves the list through its own routes, and closes where it was opened", async () => {
    await fetch("http://localhost/api/project/open", {
      method: "POST",
      headers: { Authorization: `Bearer ${mockState.token}`, "Content-Type": "application/json" },
      body: JSON.stringify({ path: "/home/ana/projects/df-side-camera" }),
    });
    let closed = false;
    let saved = 0;
    render(
      <TooltipProvider>
      <ListEditor
        source={trainListSource(TRAIN_LIST, {
          onSaved: () => void (saved += 1),
          onClose: () => void (closed = true),
        })}
      />
      </TooltipProvider>,
    );
    expect(await screen.findByText(`${TRAIN_LIST}.toml`)).toBeTruthy();
    const key = `train-list:${TRAIN_LIST}`;
    await waitFor(() => expect(useListEditor.getState().drafts[key]?.text).toMatch(/\[\[clip\]\]/));
    const draft = useListEditor.getState().drafts[key]!;
    act(() => useListEditor.setState({ drafts: { [key]: { ...draft, text: `${draft.text}# note\n` } } }));
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(saved).toBe(1));
    expect(screen.getByRole("button", { name: "Check files" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    await waitFor(() => expect(closed).toBe(true));
    expect(useListEditor.getState().drafts[key]).toBeUndefined();
    expect(within(document.body).queryByRole("dialog")).toBeNull();
  });
});

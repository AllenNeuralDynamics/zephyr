// The Train path's Split, Train and Results screens against the mocks: making an
// experiment, the text editor's replace asks, starting a run with each ask, progress from
// the run's stream, reopening mid-run, results and "Use this network".
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AppShell } from "@/components/shell/AppShell";
import { useListEditor } from "@/lib/listDraft";
import { useNetworkDialog } from "@/lib/network";
import type { HistoryRow, RunSummary } from "@/lib/types";
import { TRAIN_EXPERIMENT, TRAIN_LIST, trainMock } from "@/mocks/train";
import { CHECKPOINT_KEY } from "@/lib/stored";
import { mockState, server } from "@/test/setup";
import { useApp } from "@/store";
import { useTrain } from "@/stores/train";

const ROOT = "/home/ana/projects/df-side-camera";

/** A stand-in for EventSource that the test drives. */
class FakeSource {
  static all: FakeSource[] = [];
  static find(part: string): FakeSource | undefined {
    return FakeSource.all.findLast((s) => s.url.includes(part) && !s.closed);
  }
  url: string;
  listeners: Record<string, ((e: MessageEvent<string>) => void)[]> = {};
  onerror: (() => void) | null = null;
  closed = false;
  constructor(url: string) {
    this.url = url;
    FakeSource.all.push(this);
  }
  addEventListener(type: string, fn: (e: MessageEvent<string>) => void) {
    (this.listeners[type] ??= []).push(fn);
  }
  emit(type: string, data: unknown) {
    for (const fn of this.listeners[type] ?? []) fn(new MessageEvent(type, { data: JSON.stringify(data) }));
  }
  close() {
    this.closed = true;
  }
}

beforeEach(() => {
  FakeSource.all = [];
  vi.stubGlobal("EventSource", FakeSource);
  useListEditor.setState({ open: false, drafts: {} }, true);
  useNetworkDialog.setState({ open: null, checkpoint: null }, true);
});
afterEach(() => vi.unstubAllGlobals());

/** The JSON bodies sent to *path* with *method* while the test runs. */
function bodiesOf(method: string, path: RegExp) {
  const seen: Record<string, unknown>[] = [];
  server.events.on("request:start", ({ request }) => {
    if (request.method === method && path.test(new URL(request.url).pathname))
      void request
        .clone()
        .json()
        .then((b) => seen.push(b as Record<string, unknown>))
        .catch(() => undefined);
  });
  return seen;
}

async function openOn(step: "split" | "run" | "results") {
  render(<AppShell />);
  fireEvent.click(await screen.findByText("df-side-camera"));
  await waitFor(() => expect(useApp.getState().project?.name).toBe("df-side-camera"));
  act(() => useApp.getState().go(step));
}

const row = (epoch: number): HistoryRow => ({
  epoch,
  train_loss: 0.8 - epoch * 0.01,
  val_loss: 0.9 - epoch * 0.01,
  xcorr: 0.5 + epoch * 0.01,
  since_best: 0,
  seconds: 30,
});

describe("Split", () => {
  it("draws a split, writes a new experiment, and asks for another name when it exists", async () => {
    const sent = bodiesOf("POST", /\/api\/train\/experiments$/);
    await openOn("split");
    const write = (await screen.findByRole("button", { name: "Write experiment" })) as HTMLButtonElement;
    await screen.findByRole("table", { name: "Sessions" });
    expect(write.disabled).toBe(true);

    fireEvent.click(screen.getByRole("button", { name: /Draw/ }));
    await waitFor(() => expect((screen.getByLabelText("Name") as HTMLInputElement).value).toBe("split-1"));
    const checked = screen.getAllByRole("radio").filter((r) => r.getAttribute("aria-checked") === "true");
    expect(checked).toHaveLength(5);

    fireEvent.change(screen.getByLabelText("Epochs"), { target: { value: "0" } });
    expect(await screen.findByText("1 to 10,000")).toBeTruthy();
    expect(write.disabled).toBe(true);
    fireEvent.change(screen.getByLabelText("Epochs"), { target: { value: "30" } });
    fireEvent.change(screen.getByLabelText("Seeds"), { target: { value: "1, 2" } });
    fireEvent.change(screen.getByLabelText("Device"), { target: { value: "cpu" } });
    await waitFor(() => expect(write.disabled).toBe(false));
    fireEvent.click(write);

    expect(await screen.findByText("Wrote experiments/split-1.toml")).toBeTruthy();
    await waitFor(() => expect(useTrain.getState().experiments?.map((e) => e.name)).toContain("split-1"));
    expect(sent[0]).toMatchObject({ name: "split-1", list: TRAIN_LIST, seeds: [1, 2], epochs: 30, steps_per_epoch: 200, device: "cpu" });
    expect(sent[0]).not.toHaveProperty("num_workers");
    expect(within(screen.getByRole("listbox", { name: "Experiments" })).getByText("split-1")).toBeTruthy();

    // A name taken: the form says so (the client knows the experiments); when the server
    // alone knows, its 409 does the same.
    fireEvent.change(screen.getByLabelText("Name"), { target: { value: "split-1" } });
    expect(await screen.findByText("An experiment of this name exists: choose another")).toBeTruthy();
    useTrain.setState({ experiments: useTrain.getState().experiments!.filter((e) => e.name !== "split-1") });
    await waitFor(() => expect(write.disabled).toBe(false));
    fireEvent.click(write);
    expect(await screen.findByText("An experiment of this name exists: choose another")).toBeTruthy();
    expect(sent).toHaveLength(2);
  });

  it("asks before writing an experiment without validation sessions (no calibration)", async () => {
    const sent = bodiesOf("POST", /\/api\/train\/experiments$/);
    await openOn("split");
    const write = (await screen.findByRole("button", { name: "Write experiment" })) as HTMLButtonElement;
    await screen.findByRole("table", { name: "Sessions" });
    fireEvent.change(screen.getByLabelText("Validation share"), { target: { value: "0" } });
    fireEvent.click(screen.getByRole("button", { name: /Draw/ }));
    await waitFor(() => expect((screen.getByLabelText("Name") as HTMLInputElement).value).toBe("split-1"));
    await waitFor(() => expect(write.disabled).toBe(false));

    fireEvent.click(write);
    let dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText("No calibration will be made")).toBeTruthy();
    expect(within(dialog).getByText(/Are you sure you want to continue\?/)).toBeTruthy();
    fireEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(useTrain.getState().experiments?.map((e) => e.name)).not.toContain("split-1");

    await waitFor(() => expect(write.disabled).toBe(false));
    fireEvent.click(write);
    dialog = await screen.findByRole("dialog");
    fireEvent.click(within(dialog).getByRole("button", { name: "Continue" }));
    expect(await screen.findByText("Wrote experiments/split-1.toml")).toBeTruthy();
    await waitFor(() => expect(sent).toHaveLength(3));
    expect(sent[0]).toMatchObject({ val: [] });
    expect(sent[0]).not.toHaveProperty("confirm_no_validation");
    expect(sent[2]).toMatchObject({ name: "split-1", val: [], confirm_no_validation: true });
  });
});

describe("The experiment as text", () => {
  it("replaces an experiment with runs only after asking, and asks again when it changed on disk", async () => {
    const saves = bodiesOf("PUT", /\/api\/train\/experiments\/[^/]+\/text$/);
    await openOn("split");
    fireEvent.click(await screen.findByRole("button", { name: `Edit ${TRAIN_EXPERIMENT} as text` }));
    expect(await screen.findByText(`experiments/${TRAIN_EXPERIMENT}.toml`)).toBeTruthy();
    expect(screen.getByText("2 runs trained from it")).toBeTruthy();
    const key = `experiment:${TRAIN_EXPERIMENT}`;
    await waitFor(() => expect(useListEditor.getState().drafts[key]).toBeTruthy());
    const draft = useListEditor.getState().drafts[key]!;
    act(() => useListEditor.setState({ drafts: { [key]: { ...draft, text: draft.text.replace("seeds = [1, 2]", "seeds = [1, 2, 3]") } } }));

    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    const ask = await screen.findByRole("dialog", { name: `Replace experiments/${TRAIN_EXPERIMENT}.toml?` });
    expect(within(ask).getByText(/2 runs were trained from it; they keep their own config.json/)).toBeTruthy();
    fireEvent.click(within(ask).getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(saves.at(-1)).not.toHaveProperty("replace");

    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    fireEvent.click(within(await screen.findByRole("dialog")).getByRole("button", { name: "Replace it" }));
    await waitFor(() => expect(screen.queryByText("not saved")).toBeNull());
    expect(saves.at(-1)).toMatchObject({ replace: true });
    await waitFor(() => expect(useTrain.getState().experiments?.find((e) => e.name === TRAIN_EXPERIMENT)?.seeds).toEqual([1, 2, 3]));

    // Changed on disk since read: Overwrite it, then the replace ask again.
    server.use(
      http.put("*/api/train/experiments/:name/text", async ({ request }) => {
        const b = (await request.json()) as { overwrite?: boolean; replace?: boolean; text: string };
        if (!b.overwrite) return HttpResponse.json({ detail: "changed", reason: "experiment_changed", version: "v9" }, { status: 409 });
        if (!b.replace) return HttpResponse.json({ detail: "exists", reason: "experiment_exists", runs: 0 }, { status: 409 });
        return HttpResponse.json({ text: b.text, version: "v10", experiment: useTrain.getState().experiments![0] });
      }),
    );
    const now = useListEditor.getState().drafts[key]!;
    act(() => useListEditor.setState({ drafts: { [key]: { ...now, text: `${now.text}# more\n` } } }));
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    fireEvent.click(within(await screen.findByRole("dialog", { name: "The experiment changed on disk" })).getByRole("button", { name: "Overwrite it" }));
    const replace = await screen.findByRole("dialog", { name: `Replace experiments/${TRAIN_EXPERIMENT}.toml?` });
    expect(within(replace).getByText("The file on the server is replaced by this text.")).toBeTruthy();
    fireEvent.click(within(replace).getByRole("button", { name: "Replace it" }));
    await waitFor(() => expect(useListEditor.getState().drafts[key]?.version).toBe("v10"));
    expect(saves.at(-1)).toMatchObject({ overwrite: true, replace: true });

    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    expect(await screen.findByRole("button", { name: "Write experiment" })).toBeTruthy();
  });

  it("marks the line a TOML error names and saves nothing", async () => {
    await openOn("split");
    fireEvent.click(await screen.findByRole("button", { name: `Edit ${TRAIN_EXPERIMENT} as text` }));
    const key = `experiment:${TRAIN_EXPERIMENT}`;
    await waitFor(() => expect(useListEditor.getState().drafts[key]).toBeTruthy());
    const draft = useListEditor.getState().drafts[key]!;
    act(() => useListEditor.setState({ drafts: { [key]: { ...draft, text: `${draft.text}oops\n` } } }));
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    expect((await screen.findByRole("alert")).textContent).toMatch(/is not saved: Expected '=' after a key/);
    expect(screen.queryByRole("dialog")).toBeNull();
  });
});

describe("Train", () => {
  it("shows what will run and starts a run through each ask", async () => {
    const sent = bodiesOf("POST", /\/api\/train\/runs$/);
    await openOn("run");
    const strip = await screen.findByLabelText("What will run");
    await waitFor(() => expect(strip.textContent).toMatch(/1 fold × 2 seeds.*40 epochs × 500 steps.*cuda.*bf16.*cache ready/));

    // runs_exist: Cancel sends nothing more; then Delete and train.
    fireEvent.click(screen.getByRole("button", { name: "Run" }));
    let ask = await screen.findByRole("dialog", { name: "Delete 2 runs and train from scratch?" });
    expect(within(ask).getByText(/checkpoints, history and scores go/)).toBeTruthy();
    fireEvent.click(within(ask).getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(sent).toHaveLength(1);

    fireEvent.click(screen.getByRole("button", { name: "Run" }));
    ask = await screen.findByRole("dialog", { name: "Delete 2 runs and train from scratch?" });
    fireEvent.click(within(ask).getByRole("button", { name: "Delete and train" }));
    expect(await screen.findByRole("button", { name: "Cancel" })).toBeTruthy();
    expect(sent.at(-1)).toMatchObject({ mode: "run", restart: true, snippets: { clips: 4, seconds: 20 } });
    expect(mockState.jobs.at(-1)!.job.label).toBe(`Training ${TRAIN_EXPERIMENT}`);

    // Cancel the job: back to the buttons.
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(await screen.findByRole("button", { name: "Smoke test" })).toBeTruthy();
  });

  it("cancels a run started a moment ago, while the runs are still being refreshed", async () => {
    let release = () => undefined as void;
    let holding = false;
    const gate = new Promise<void>((r) => (release = r));
    // The refresh after the start hangs until released; then the usual mock answers.
    server.use(
      http.get("*/api/train/runs", async () => {
        if (holding) await gate;
        return undefined;
      }),
    );
    const cancelled: string[] = [];
    server.events.on("request:start", ({ request }) => {
      if (/\/api\/jobs\/[^/]+\/cancel$/.test(new URL(request.url).pathname)) cancelled.push(request.url);
    });
    await openOn("run");
    await screen.findByLabelText("What will run");
    fireEvent.click(screen.getByRole("button", { name: "Run" }));
    const ask = await screen.findByRole("dialog", { name: "Delete 2 runs and train from scratch?" });
    holding = true;
    fireEvent.click(within(ask).getByRole("button", { name: "Delete and train" }));
    fireEvent.click(await screen.findByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(cancelled).toHaveLength(1)); // not swallowed by the start
    holding = false;
    release();
    expect(await screen.findByRole("button", { name: "Smoke test" })).toBeTruthy();
  });

  it("asks before resuming scores finished runs again, and before filling the cache", async () => {
    const sent = bodiesOf("POST", /\/api\/train\/runs$/);
    await openOn("run");
    await screen.findByLabelText("What will run");
    // A stopped run makes Resume appear; seed 1 is scored, so resuming asks. It stops
    // on the mock server, so the screen's own refresh of the runs agrees.
    trainMock.stopRun(2);
    const runs = await (await fetch(`http://localhost/api/train/runs`, { headers: { Authorization: `Bearer ${mockState.token}` } })).json();
    act(() => useTrain.setState({ runs: runs as RunSummary[] }));
    fireEvent.click(await screen.findByRole("button", { name: "Resume" }, { timeout: 4000 }));
    const ask = await screen.findByRole("dialog", { name: "Resuming also scores 1 finished run again" });
    fireEvent.click(within(ask).getByRole("button", { name: "Resume and score again" }));
    await screen.findByRole("button", { name: "Cancel" });
    expect(sent.at(-1)).toMatchObject({ mode: "resume", rescore: true });
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    await screen.findByRole("button", { name: "Smoke test" });

    // A new experiment needs the cache: the strip says how much, the run asks.
    await act(async () => {
      await fetch("http://localhost/api/train/experiments", {
        method: "POST",
        headers: { Authorization: `Bearer ${mockState.token}`, "Content-Type": "application/json" },
        body: JSON.stringify({ name: "fresh", list: TRAIN_LIST, train: ["806527_2024-05-14"], test: ["808728_2024-05-16"], confirm_no_validation: true }),
      });
    });
    act(() => useTrain.setState({ experiments: null, experiment: "fresh" }));
    await waitFor(() => expect(screen.getByLabelText("What will run").textContent).toMatch(/cache: 2.1 GB to write \(4 clips to cut, 1 cached\), 182 GB free/));
    fireEvent.click(screen.getByRole("button", { name: "Smoke test" }));
    const cache = await screen.findByRole("dialog", { name: "Cutting the frames takes 2.1 GB; 182 GB free" });
    fireEvent.click(within(cache).getByRole("button", { name: "Continue" }));
    await screen.findByRole("button", { name: "Cancel" });
    expect(sent.at(-1)).toMatchObject({ experiment: "fresh", mode: "smoke", confirm_cache: true });
  });

  it("follows the run's stream: curves and progress grow with each epoch", async () => {
    await openOn("run");
    // The running run (seed 2) is shown and followed through its event stream.
    await waitFor(() => expect(FakeSource.find("/train/runs/")).toBeTruthy(), { timeout: 4000 });
    const source = FakeSource.find("/train/runs/")!;
    expect(source.url).toMatch(/after=0/);
    const status = (useTrain.getState().runs ?? []).find((r) => r.running)!;
    act(() => {
      source.emit("history", { rows: [row(0), row(1), row(2)], next: 3 });
      source.emit("status", { ...status, epochs: 3, planned: 40, status: "3 of 40 epochs, best.pt from epoch 3, not scored" });
    });
    const progress = await screen.findByRole("status", { name: "Progress" });
    expect(progress.textContent).toMatch(/epoch 3 of 40 · 30 s per epoch · trained 2 min · at most 19 min left/);
    const loss = screen.getByRole("img", { name: "Loss by epoch" });
    expect(loss.querySelector('[data-series="validation"] path')!.getAttribute("d")!.match(/[ML]/g)).toHaveLength(3);

    act(() => source.emit("history", { rows: [row(3)], next: 4 }));
    expect(progress.textContent).toMatch(/epoch 4 of 40/);
    expect(loss.querySelector('[data-series="validation"] path')!.getAttribute("d")!.match(/[ML]/g)).toHaveLength(4);

    // It ends: the stream is let go and the run reads as scored.
    act(() => source.emit("status", { ...status, epochs: 4, running: false, finished: true, status: "4 of 4 epochs, scored" }));
    expect(source.closed).toBe(true);
  });

  it("shows a run still training when the page is opened mid-run, with its curves", async () => {
    // Reopening: nothing in memory but what the server says.
    await openOn("run");
    const list = await screen.findByRole("listbox", { name: "Runs" }, { timeout: 4000 });
    const training = within(list).getByRole("option", { name: "seed 2" });
    expect(training.getAttribute("aria-selected")).toBe("true");
    expect(within(training).getByText("training")).toBeTruthy();
    await waitFor(() => expect(FakeSource.find("/train/runs/")).toBeTruthy(), { timeout: 4000 });
    // The stream replays the history from the start.
    const source = FakeSource.find("/train/runs/")!;
    expect(source.url).toMatch(/after=0/);
    const history = await (
      await fetch(`http://localhost/api/train/runs/${/\/train\/runs\/([^/?]+)\/events/.exec(source.url)![1]}/history`, {
        headers: { Authorization: `Bearer ${mockState.token}` },
      })
    ).json();
    act(() => source.emit("history", history));
    const n = (history as { rows: unknown[] }).rows.length;
    expect(n).toBeGreaterThan(20);
    expect(screen.getByRole("status", { name: "Progress" }).textContent).toMatch(new RegExp(`epoch ${n} of 40`));
  });
});

describe("Results", () => {
  it("shows the runs with their scores, sorts clips, and scores again after asking", async () => {
    const evaluated = bodiesOf("POST", /\/api\/train\/runs\/[^/]+\/evaluate$/);
    await openOn("results");
    const runs = await screen.findByRole("listbox", { name: TRAIN_EXPERIMENT }, { timeout: 4000 });
    await waitFor(() => expect(within(runs).getByRole("option", { name: "seed 1" }).textContent).toMatch(/correlation 0\.\d+ · inhale F1 0\.\d+/));
    expect(within(await screen.findByRole("table", { name: "Scores by test group" })).getAllByRole("row")).toHaveLength(1);
    expect(document.body.textContent).not.toMatch(/reliable|pass|fail|good network/i);

    fireEvent.click(screen.getByRole("tab", { name: "Clips" }));
    const clips = await screen.findByRole("table", { name: "Scores by clip" });
    const header = screen.getByRole("columnheader", { name: "correlation" });
    fireEvent.click(header);
    expect(header.getAttribute("aria-sort")).toBe("descending");
    const values = within(clips)
      .getAllByRole("row")
      .map((r) => Number(within(r).getAllByRole("cell")[2]!.textContent));
    expect(values).toEqual([...values].sort((a, b) => b - a));

    fireEvent.pointerDown(screen.getByRole("button", { name: /Score/ }), { button: 0, ctrlKey: false });
    fireEvent.click(await screen.findByRole("menuitem", { name: "Score its test groups again…" }));
    const ask = await screen.findByRole("dialog", { name: "Replace the scores?" });
    fireEvent.click(within(ask).getByRole("button", { name: "Score again" }));
    await waitFor(() => expect(evaluated.at(-1)).toMatchObject({ rescore: true }));
    await waitFor(() => expect(mockState.jobs.at(-1)!.job.label).toMatch(/on its test groups/));
  });

  it("opens a run folder from elsewhere, read only", async () => {
    await openOn("results");
    await screen.findByRole("listbox", { name: TRAIN_EXPERIMENT }, { timeout: 4000 });
    const outside: RunSummary = {
      ...(useTrain.getState().runs![0]!),
      id: "elsewhere",
      label: "old/seed-1",
      path: "/data/old/seed-1",
      experiment: null,
      fold: null,
      seed: null,
      inside: false,
    };
    server.use(http.get("*/api/train/runs/:id", () => HttpResponse.json(outside)));
    act(() => useTrain.setState((s) => ({ extra: [...s.extra, outside], runId: outside.id })));
    expect(await screen.findByText("read only")).toBeTruthy();
    expect((screen.getByRole("button", { name: /Score/ }) as HTMLButtonElement).disabled).toBe(true);
    expect(within(screen.getByRole("listbox", { name: "From elsewhere" })).getByText("old/seed-1")).toBeTruthy();
  });

  it("hands the run's best.pt to the Measure path: a new set of videos, or Change network", async () => {
    await openOn("results");
    await screen.findByRole("listbox", { name: TRAIN_EXPERIMENT }, { timeout: 4000 });
    const run = useTrain.getState().runs!.find((r) => !r.smoke && r.finished)!;
    fireEvent.pointerDown(screen.getByRole("button", { name: /Use this network/ }), { button: 0, ctrlKey: false });
    fireEvent.click(await screen.findByRole("menuitem", { name: "Measure new videos with it…" }));
    await waitFor(() => expect(useApp.getState().screen).toBe("videos"));
    expect(localStorage.getItem(CHECKPOINT_KEY + ROOT)).toBe(run.checkpoint);
    expect((await screen.findByRole("button", { name: "Network" })).getAttribute("title")).toBe(run.checkpoint);

    act(() => useApp.getState().go("results"));
    fireEvent.pointerDown(await screen.findByRole("button", { name: /Use this network/ }), { button: 0, ctrlKey: false });
    fireEvent.click(await screen.findByRole("menuitem", { name: /New set of 2024-06's videos/ }));
    const dialog = await screen.findByRole("dialog", { name: "Change network" });
    expect(within(dialog).getByRole("button", { name: "Network" }).getAttribute("title")).toBe(run.checkpoint);
    expect(useApp.getState().setName).toBe("2024-06");
  });
});

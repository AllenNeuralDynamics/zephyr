import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { AppShell } from "@/components/shell/AppShell";
import { countTip, QualityPanel, type QualityPanelProps } from "@/components/QualityPanel";
import { TooltipProvider } from "@/components/ui/tooltip";
import { PAUSE, qualityOf, traceOf, windowsOf } from "@/mocks/signal";
import { mockState, server } from "@/test/setup";
import { startNewSet } from "@/lib/measureNav";
import { useApp } from "@/store";

// uPlot needs a canvas, which jsdom lacks; the trace itself is not under test here.
vi.mock("@/components/Tracks", () => ({ OVERVIEW_PX: 1600, Tracks: () => null }));

async function openProject(name = "df-side-camera") {
  render(<AppShell />);
  fireEvent.click(await screen.findByText(name));
  await waitFor(() => expect(useApp.getState().project?.name).toBe(name));
}

describe("Videos", () => {
  it("asks for the frame rate only when a video has no timestamps file", async () => {
    await openProject();
    startNewSet();
    const field = await screen.findByLabelText("Path");
    fireEvent.change(field, { target: { value: "/home/ana/videos/2024-06" } });
    fireEvent.keyDown(field, { key: "Enter" });

    expect((await screen.findByText(/without a timestamps file/)).textContent).toBe("5 without a timestamps file");
    const use = screen.getByRole("button", { name: "Use these 5 videos" }) as HTMLButtonElement;
    expect(use.disabled).toBe(true);
    fireEvent.change(screen.getByLabelText("Frames per second"), { target: { value: "60" } });
    expect(use.disabled).toBe(false);

    fireEvent.change(field, { target: { value: "/home/ana/videos/2024-07" } });
    fireEvent.keyDown(field, { key: "Enter" });
    await screen.findByRole("button", { name: "Use this video" });
    expect(screen.queryByLabelText("Frames per second")).toBeNull();
  });

  it("takes only the files the pattern names", async () => {
    await openProject();
    startNewSet();
    const field = await screen.findByLabelText("Path");
    fireEvent.change(field, { target: { value: "/home/ana/videos/2024-07" } });
    fireEvent.keyDown(field, { key: "Enter" });
    const use = (await screen.findByRole("button", { name: "Use this video" })) as HTMLButtonElement;
    await waitFor(() => expect(use.disabled).toBe(false));
    fireEvent.change(screen.getByLabelText("Files"), { target: { value: "nothing*.mp4" } });
    // Until the new pattern is applied, the old count must not be usable.
    expect(use.disabled).toBe(true);
    expect(await screen.findByText("No videos match")).toBeTruthy();
  });
});

describe("Videos, large folders", () => {
  it("resets the pattern on a new folder and asks before using many videos", async () => {
    await openProject();
    startNewSet();
    const field = await screen.findByLabelText("Path");
    fireEvent.change(field, { target: { value: "/home/ana/videos/2024-07" } });
    fireEvent.keyDown(field, { key: "Enter" });
    await screen.findByRole("button", { name: "Use this video" });
    fireEvent.change(screen.getByLabelText("Files"), { target: { value: "812*" } });
    fireEvent.change(field, { target: { value: "/home/ana/videos/all-sessions" } });
    fireEvent.keyDown(field, { key: "Enter" });
    const use = (await screen.findByRole("button", { name: "Use these 3,312 videos" }, { timeout: 5000 })) as HTMLButtonElement;
    expect((screen.getByLabelText("Files") as HTMLInputElement).value).toBe("*.mp4");
    await waitFor(() => expect(use.disabled).toBe(false));
    fireEvent.click(use);
    const ask = await screen.findByRole("dialog", { name: "Use all 3,312 videos?" }, { timeout: 4000 });
    fireEvent.click(within(ask).getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(useApp.getState().screen).toBe("videos");
  });
});

/** Give jsdom's elements a size, so the windowed grid draws its cards. */
function withSize(w = 1000, h = 700) {
  const cw = vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(w);
  const ch = vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(h);
  return () => {
    cw.mockRestore();
    ch.mockRestore();
  };
}

describe("Videos of a set", () => {
  it("lists the set's videos with their crop and prediction, and continues to the snout", async () => {
    const restore = withSize();
    await openProject();
    useApp.getState().go("videos");
    const grid = await screen.findByRole("list", { name: "Videos in this set" });
    await waitFor(() => expect(within(grid).getAllByRole("listitem")).toHaveLength(5));
    expect(screen.getAllByText("5 videos, 3 with a crop, 0 predicted").length).toBeGreaterThan(0);
    const states = within(grid)
      .getAllByRole("listitem")
      .map((c) => c.querySelector("button")!.getAttribute("aria-label"));
    expect(states).toEqual([
      "806527_span1: crop, not predicted",
      "806527_span2: crop, not predicted",
      "808728_span1: auto crop, not predicted",
      "808728_span2: no crop, not predicted",
      "811302_span1: no crop, not predicted",
    ]);
    fireEvent.click(screen.getByRole("button", { name: "Continue" }));
    expect(useApp.getState().screen).toBe("snout");
    restore();
  });

  it("opens a card's video on the snout", async () => {
    const restore = withSize();
    await openProject();
    useApp.getState().go("videos");
    const grid = await screen.findByRole("list", { name: "Videos in this set" });
    const card = await within(grid).findByRole("button", { name: "806527_span2: crop, not predicted" });
    fireEvent.click(card);
    expect(card.getAttribute("aria-pressed")).toBe("true");
    expect(useApp.getState().screen).toBe("videos");
    fireEvent.doubleClick(card);
    const strip = await screen.findByRole("listbox", { name: "Videos" });
    await waitFor(() => expect(within(strip).getAllByRole("option")[1]!.getAttribute("aria-selected")).toBe("true"));
    restore();
  });

  it("removes a video after saying its predictions are kept", async () => {
    const restore = withSize();
    await openProject();
    useApp.getState().go("videos");
    const grid = await screen.findByRole("list", { name: "Videos in this set" });
    const card = (await within(grid).findAllByRole("listitem"))[4]!;
    fireEvent.contextMenu(card);
    fireEvent.click(await screen.findByText("Remove from this set…"));
    const ask = await screen.findByRole("dialog");
    expect(ask.textContent).toContain("Its prediction files are kept.");
    fireEvent.click(within(ask).getByRole("button", { name: "Remove" }));
    await waitFor(() => expect(within(grid).getAllByRole("listitem")).toHaveLength(4));
    expect(mockState.sets.get("2024-06")!.videos.map((v) => v.stem)).not.toContain("811302_span1");
    expect(useApp.getState().project!.sets.find((s) => s.name === "2024-06")!.videos).toBe(4);
    restore();
  });

  it("adds videos from a folder, leaving out those already in the set", async () => {
    vi.stubGlobal(
      "EventSource",
      class {
        addEventListener() {}
        close() {}
      },
    );
    await openProject();
    useApp.getState().go("videos");
    fireEvent.click(await screen.findByRole("button", { name: "Add videos" }));
    const dialog = await screen.findByRole("dialog", { name: "Add videos to 2024-06" });
    const field = within(dialog).getByLabelText("Path");
    fireEvent.change(field, { target: { value: "/home/ana/videos/2024-06" } });
    fireEvent.keyDown(field, { key: "Enter" });
    await within(dialog).findByText("already in the set", { exact: false });
    expect((within(dialog).getByRole("button", { name: "Add videos" }) as HTMLButtonElement).disabled).toBe(true);
    fireEvent.change(field, { target: { value: "/home/ana/videos/2024-07" } });
    fireEvent.keyDown(field, { key: "Enter" });
    const add = await within(dialog).findByRole("button", { name: "Add this video" });
    await waitFor(() => expect((add as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(add);
    await waitFor(() => expect(mockState.jobs[0]?.job.command).toBe("annotate"));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    vi.unstubAllGlobals();
  });

  it("asks before adding many videos at once", async () => {
    await openProject();
    useApp.getState().go("videos");
    fireEvent.click(await screen.findByRole("button", { name: "Add videos" }));
    const dialog = await screen.findByRole("dialog", { name: "Add videos to 2024-06" });
    const field = within(dialog).getByLabelText("Path");
    fireEvent.change(field, { target: { value: "/home/ana/videos/all-sessions" } });
    fireEvent.keyDown(field, { key: "Enter" });
    const add = (await within(dialog).findByRole("button", { name: "Add 3,312 videos" }, { timeout: 5000 })) as HTMLButtonElement;
    await waitFor(() => expect(add.disabled).toBe(false));
    fireEvent.click(add);
    const ask = await screen.findByRole("dialog", { name: "Add all 3,312 videos?" }, { timeout: 4000 });
    fireEvent.click(within(ask).getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "Add all 3,312 videos?" })).toBeNull());
    expect(mockState.jobs).toHaveLength(0);
    expect(screen.getByRole("dialog", { name: "Add videos to 2024-06" })).toBeTruthy();
  });

  it("shows the first-time flow for a new set, and goes back to the set's videos", async () => {
    await openProject();
    startNewSet();
    expect(await screen.findByText("Choose your videos")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(await screen.findByText("Videos in this set")).toBeTruthy();
  });
});

describe("Breathing", () => {
  it("shows the tracks chosen, remembers them, and lists the set's videos with their counts", async () => {
    const asked: string[] = [];
    const listen = ({ request }: { request: Request }) => asked.push(new URL(request.url).pathname);
    server.events.on("request:start", listen);
    await openProject();
    useApp.getState().setSetName("2024-05");
    useApp.getState().go("review");
    await screen.findByRole("button", { name: "Compare" });
    const list = await screen.findByRole("listbox", { name: "Videos" });
    await waitFor(() => expect(within(list).getAllByRole("option").map((o) => o.textContent)).toHaveLength(6));
    const tracks = screen.getByRole("group", { name: "Tracks shown" });
    await waitFor(() =>
      expect(within(tracks).getAllByRole("button").map((b) => b.getAttribute("aria-pressed"))).toEqual(["true", "true", "true", "true"]),
    );
    fireEvent.click(within(tracks).getByRole("button", { name: "Rate" }));
    expect(JSON.parse(localStorage.getItem("zephyr.tracks")!).rate).toBe(false);
    // The noisy video has every window flagged; the others a few.
    const noisy = within(list)
      .getAllByRole("option")
      .find((o) => o.textContent!.startsWith("809114_span1_noisy"))!;
    await waitFor(() => expect(Number(noisy.lastElementChild!.textContent)).toBeGreaterThan(10));
    // The list's counts are one request, not one per video (a set may hold thousands).
    expect(asked.filter((p) => p.endsWith("/outside"))).toHaveLength(1);
    expect(asked.filter((p) => p.endsWith("/windows"))).toHaveLength(1);
    server.events.removeListener("request:start", listen);
    fireEvent.keyDown(window, { key: "n" });
    await waitFor(() => expect(within(list).getAllByRole("option")[1]!.getAttribute("aria-selected")).toBe("true"));
    fireEvent.click(screen.getByRole("radio", { name: "Trace peaks" }));
    expect(localStorage.getItem("zephyr.marks")).toBe("peaks");
    expect(screen.getByRole("button", { name: "Compare" })).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Previous video" })).toBeNull();
  });

  it("gives the seek bar and the window size keys of their own (no duplicate-key warning)", async () => {
    const errors = vi.spyOn(console, "error").mockImplementation(() => {});
    await openProject();
    useApp.getState().setSetName("2024-05");
    useApp.getState().go("review");
    await screen.findByRole("slider", { name: "Visible window" });
    await screen.findByLabelText("Window length in seconds");
    fireEvent.keyDown(window, { key: "n" });
    await new Promise((r) => setTimeout(r, 50));
    const dup = errors.mock.calls.filter((c) => String(c[0]).includes("same key"));
    errors.mockRestore();
    expect(dup).toEqual([]);
  });
});

describe("Snout", () => {
  it("moves between videos, removes and places the rest with the keys", async () => {
    await openProject();
    await waitFor(() => expect(useApp.getState().screen).toBe("snout"));
    const strip = await screen.findByRole("listbox", { name: "Videos" });
    await waitFor(() => expect(within(strip).getAllByRole("option")).toHaveLength(5));
    // Opens on the first video to place.
    expect(within(strip).getAllByRole("option")[3]!.getAttribute("aria-selected")).toBe("true");
    expect(useApp.getState().hints[0]).toBe("3 of 5 placed");

    fireEvent.keyDown(window, { key: "p" });
    expect(within(strip).getAllByRole("option")[2]!.getAttribute("aria-selected")).toBe("true");
    fireEvent.keyDown(window, { key: "r" });
    await waitFor(() => expect(useApp.getState().hints[0]).toBe("2 of 5 placed"));
    await waitFor(() => expect(mockState.sets.get("2024-06")!.videos[2]!.placed).toBe(false));
    // The rail follows the counts without a reload.
    expect(useApp.getState().project!.sets.find((s) => s.name === "2024-06")!.placed).toBe(2);

    fireEvent.keyDown(window, { key: "a" });
    await waitFor(() => expect(useApp.getState().hints[0]).toBe("5 of 5 placed"));
    expect(within(strip).getAllByRole("option").map((o) => o.getAttribute("data-state"))).toEqual([
      "placed",
      "placed",
      "auto",
      "auto",
      "auto",
    ]);
    expect(screen.getByRole("button", { name: "Predict breathing" })).toBeTruthy();
  });

  it("nudges a placed crop and saves it", async () => {
    await openProject();
    const strip = await screen.findByRole("listbox", { name: "Videos" });
    await waitFor(() => expect(within(strip).getAllByRole("option")).toHaveLength(5));
    fireEvent.click(within(strip).getAllByRole("option")[0]!);
    fireEvent.keyDown(window, { key: "ArrowRight", shiftKey: true });
    fireEvent.keyDown(window, { key: "ArrowDown" });
    await waitFor(() => expect(mockState.sets.get("2024-06")!.videos[0]!.box).toEqual([340, 211, 160, 160]));
  });

  it("asks before predicting again and before filling the cache", async () => {
    vi.stubGlobal(
      "EventSource",
      class {
        addEventListener() {}
        close() {}
      },
    );
    await openProject();
    const strip = await screen.findByRole("listbox", { name: "Videos" });
    await waitFor(() => expect(within(strip).getAllByRole("option")).toHaveLength(5));
    mockState.sets.get("2024-06")!.videos[0]!.predicted = true;
    fireEvent.keyDown(window, { key: "a" });
    fireEvent.click(await screen.findByRole("button", { name: "Predict breathing" }));

    expect((await screen.findByRole("dialog")).textContent).toContain("This set already has predictions");
    fireEvent.click(screen.getByRole("button", { name: "Only the new ones" }));
    await waitFor(() =>
      expect(screen.getByRole("dialog").textContent).toContain("Keeping frames needs 1.2 GB; 212 GB free. Continue?"),
    );
    fireEvent.click(screen.getByRole("button", { name: "Continue" }));
    await waitFor(() => expect(mockState.jobs[0]?.job.command).toBe("predict"));
    vi.unstubAllGlobals();
  });
});

describe("Set picker", () => {
  it("lists the project's sets and remembers the one chosen", async () => {
    await openProject();
    fireEvent.pointerDown(screen.getByTitle("/home/ana/projects/df-side-camera"), { button: 0, ctrlKey: false });
    fireEvent.click(await screen.findByText("2024-05"));
    expect(useApp.getState().setName).toBe("2024-05");
    expect(useApp.getState().screen).toBe("review");
    expect(localStorage.getItem("zephyr.set:/home/ana/projects/df-side-camera")).toBe("2024-05");
  });

  it("never asks for a video of the previous set under the new set's name", async () => {
    const asked: string[] = [];
    const listen = ({ request }: { request: Request }) => {
      if (request.url.includes("/trace")) asked.push(new URL(request.url).pathname);
    };
    server.events.on("request:start", listen);
    await openProject();
    useApp.getState().setSetName("2024-05");
    useApp.getState().go("review");
    await waitFor(() => expect(asked.length).toBeGreaterThan(0));
    const other = mockState.set("2024-06")!;
    for (const v of other.videos) Object.assign(v, { stem: `${v.stem}-b`, predicted: true, has_qc: true });
    asked.length = 0;
    useApp.getState().setSetName("2024-06");
    await waitFor(() => expect(asked.some((p) => p.includes("/sets/2024-06/") && p.includes("-b/"))).toBe(true));
    expect(asked.filter((p) => p.includes("/sets/2024-06/") && !p.includes("-b/"))).toEqual([]);
    server.events.removeListener("request:start", listen);
  });
});

const panel = (props: QualityPanelProps) =>
  render(
    <TooltipProvider>
      <QualityPanel {...props} />
    </TooltipProvider>,
  );

describe("QualityPanel", () => {
  const stems = ["a", "b"];
  it("shows three measures, then all, and the calibration", () => {
    panel({ quality: qualityOf(stems, 0.8, true), stem: "a", windows: windowsOf("a", "peak_confidence", true), onGoodF1: () => {} });
    expect(screen.getByText("windows beyond the good range", { exact: false })).toBeTruthy();
    expect(document.querySelectorAll("[data-measure]")).toHaveLength(3);
    fireEvent.click(screen.getByRole("button", { name: "All 9 measures" }));
    expect(document.querySelectorAll("[data-measure]")).toHaveLength(9);
    expect(screen.getByText("Network calibration")).toBeTruthy();
    expect(screen.getByText("Inhales used").nextElementSibling?.textContent).toBe("5,210");
    expect(screen.queryByText(/reliable/i)).toBeNull();
    // The legend says what splits the reference's windows, never right or wrong.
    expect(screen.getByText("true F1 ≥ 0.8")).toBeTruthy();
    expect(document.body.textContent).not.toMatch(/\b(right|wrong|reliable|pass|fail)\b/i);
  });

  it("refetches with a new split", () => {
    const onGoodF1 = vi.fn();
    panel({ quality: qualityOf(stems, 0.8, true), stem: "a", windows: null, onGoodF1 });
    const field = screen.getByLabelText("Split at true F1");
    fireEvent.change(field, { target: { value: "0.9" } });
    fireEvent.keyDown(field, { key: "Enter" });
    expect(onGoodF1).toHaveBeenCalledWith(0.9);
  });

  it("says so when the network has no reference", () => {
    panel({ quality: qualityOf(stems, 0.8, false), stem: "a", windows: windowsOf("a", "peak_confidence", false), onGoodF1: () => {} });
    expect(screen.getByText("This network has no reference; videos are shown against each other.")).toBeTruthy();
    expect(screen.queryByText("windows beyond the good range", { exact: false })).toBeNull();
    expect(screen.queryByText("Network calibration")).toBeNull();
  });
});

describe("count line", () => {
  const m = (better: "higher" | "lower" | null) => ({ name: "x", label: "Head vs trace F1", better });
  it("names the measure and its worse side, and is absent for a description", () => {
    expect(countTip(m("higher"))).toBe("Head vs trace F1 below what this network's well-predicted validation windows scored");
    expect(countTip(m("lower"))).toContain("above");
    expect(countTip(m(null))).toBeNull();
  });

  it("flags only windows on the measure's worse side", () => {
    for (const name of ["peak_confidence", "inhale_spread", "rate_variability"]) {
      const w = windowsOf("806527_span1", name, true);
      const [lo, hi] = w.good_range!;
      for (const win of w.windows) {
        if (win.outside) expect(name === "peak_confidence" ? win.value! < lo : win.value! > hi).toBe(true);
      }
      if (name === "rate_variability") expect(w.windows.some((x) => x.outside)).toBe(false);
    }
    expect(windowsOf("809114_span1_noisy", "peak_confidence", true).windows.every((x) => x.outside)).toBe(true);
  });
});

describe("mock trace", () => {
  it("returns at most 2 * px points, a real envelope, and the samples when zoomed in", () => {
    const whole = traceOf("806527_span1", null, null, 100);
    expect(whole.t.length).toBeLessThanOrEqual(100);
    expect(whole.duration).toBeGreaterThan(120);
    expect(whole.hi.every((h, i) => h >= whole.lo[i]!)).toBe(true);
    expect(whole.hi.some((h, i) => h - whole.lo[i]! > 1)).toBe(true);
    const near = traceOf("806527_span1", 10, 11, 1000);
    expect(near.t.length).toBe(61);
    expect(near.lo).toEqual(near.hi);
    expect(near.inhales.every((t) => t >= 10 && t <= 11)).toBe(true);
    const gaps = whole.inhales.slice(1).map((t, i) => t - whole.inhales[i]!);
    const breathing = gaps.filter((_, i) => whole.inhales[i + 1]! <= PAUSE[0] || whole.inhales[i]! >= PAUSE[1]);
    expect(Math.min(...gaps)).toBeGreaterThan(1 / 11);
    expect(Math.max(...breathing)).toBeLessThan(1 / 1.8);
    expect(Math.max(...gaps)).toBeGreaterThan(PAUSE[1] - PAUSE[0]); // the held breath
  });

  it("bins the rate as the server does: each breath zoomed in, fixed bins zoomed out, the held breath a gap", () => {
    const near = traceOf("806527_span1", 10, 20, 1200).rate;
    expect(near.start.length).toBeGreaterThan(10);
    near.start.forEach((s, i) => expect(near.hz[i]).toBeCloseTo(1 / (near.end[i]! - s)));
    const whole = traceOf("806527_span1", null, null, 1600).rate;
    const widths = new Set(whole.start.map((s, i) => +(whole.end[i]! - s).toFixed(6)));
    expect([...widths]).toEqual([2]);
    expect(whole.start.some((s, i) => s >= PAUSE[0] && whole.end[i]! <= PAUSE[1])).toBe(false);
  });
});

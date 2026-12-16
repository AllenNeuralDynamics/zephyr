import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { afterEach, describe, expect, it, vi } from "vitest";
import { followJob, runJob } from "@/lib/jobs";
import { followLog, stopLog } from "@/lib/log";
import type { Job, LogEntry } from "@/lib/types";
import { mockState, server } from "@/test/setup";
import { LOG_KEEP, useApp } from "@/store";
import { AppShell } from "./AppShell";
import { LogDrawer, logText } from "./LogDrawer";
import { StatusBar } from "./StatusBar";

/** A stand-in for EventSource that the test drives. */
class FakeSource {
  static all: FakeSource[] = [];
  /** The newest stream whose URL contains *part*. */
  static find(part: string): FakeSource {
    const found = FakeSource.all.findLast((s) => s.url.includes(part));
    if (!found) throw new Error(`no stream ${part}`);
    return found;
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

const job = (patch: Partial<Job> = {}): Job => ({
  id: "j7",
  command: "predict",
  command_line: "zephyr clips scan && zephyr predict --out predictions/s",
  label: "Predicting 5 videos",
  state: "running",
  progress: null,
  returncode: null,
  ...patch,
});

const entry = (seq: number, patch: Partial<LogEntry> = {}): LogEntry => ({
  seq,
  time: "2026-12-16T14:02:11Z",
  source: "app",
  level: "info",
  text: `entry ${seq}`,
  job: null,
  ...patch,
});

const session = () =>
  useApp.getState().setSession({ version: "1", host: "gpu-box", cuda: true, device: null, ffmpeg: true, project: null, recent: [] });

const lineTexts = () =>
  [...screen.getByRole("log").querySelectorAll("[data-level]")].map((row) => row.lastElementChild!.textContent);

afterEach(() => {
  stopLog();
  FakeSource.all = [];
  vi.unstubAllGlobals();
});

describe("jobs in the status bar", () => {
  it("follows a job; a failure turns the label poor and opens the log on that job's lines", () => {
    vi.stubGlobal("EventSource", FakeSource);
    useApp.getState().addLog([entry(1, { text: "Opened project /p" })]);
    render(<StatusBar />);
    act(() => followJob(job()));
    const source = FakeSource.find("/jobs/j7/events");
    expect(source.url).toBe("/api/jobs/j7/events?token=mock");

    act(() => {
      source.emit("state", job());
      source.emit("progress", { progress: 0.4 });
    });
    expect(screen.getByRole("progressbar").getAttribute("aria-valuenow")).toBe("40");
    expect(useApp.getState().logOpen).toBe(false);

    act(() => {
      useApp.getState().addLog([entry(2, { source: "output", level: "error", text: "RuntimeError: out of memory", job: "j7" })]);
      source.emit("state", job({ state: "failed", returncode: 1 }));
    });
    expect(source.closed).toBe(true);
    expect(useApp.getState().logOpen).toBe(true);
    expect(useApp.getState().logJob).toBe("j7");
    expect(screen.getByText("Predicting 5 videos: failed").className).toContain("text-poor");

    render(<LogDrawer />);
    expect(lineTexts()).toEqual(["RuntimeError: out of memory"]);
    expect(screen.getByRole("button", { name: "Copy command" })).toBeTruthy();
    fireEvent.click(screen.getByTitle("Show every job's lines"));
    expect(lineTexts()).toEqual(["Opened project /p", "RuntimeError: out of memory"]);
  });

  it("after the stream drops, keeps trying until the server answers, then shows the job's end", async () => {
    vi.stubGlobal("EventSource", FakeSource);
    session();
    render(<StatusBar />);
    act(() => followJob(job({ progress: 0.7 })));
    let reachable = false;
    server.use(
      http.get("*/api/jobs", () =>
        reachable ? HttpResponse.json([job({ state: "done", progress: 1, returncode: 0 })]) : HttpResponse.error(),
      ),
    );
    act(() => FakeSource.find("/jobs/").onerror!());
    await waitFor(() => expect(useApp.getState().boot).toBe("offline"));
    expect(screen.getByText("gpu-box: not reachable")).toBeTruthy();
    reachable = true;
    await waitFor(() => expect(useApp.getState().jobs.find((j) => j.id === "j7")?.state).toBe("done"), { timeout: 4000 });
    expect(useApp.getState().boot).toBe("ready");
  });

  it("settles a followed job as cancelled when the restarted server no longer has it", async () => {
    vi.stubGlobal("EventSource", FakeSource);
    session();
    server.use(http.get("*/api/jobs", () => HttpResponse.json([job({ id: "jnew-1", label: "Other" })])));
    let ended: Job | null = null;
    act(() => {
      void runJob(job()).then((j) => (ended = j));
    });
    act(() => FakeSource.find("/jobs/").onerror!());
    await waitFor(() => expect(ended).not.toBeNull());
    expect(ended!.state).toBe("cancelled");
    expect(useApp.getState().jobs.find((j) => j.id === "j7")?.state).toBe("cancelled");
    expect(useApp.getState().boot).toBe("ready");
  });

  it("asks for the new link when the server answers 401 after a restart, and stops trying", async () => {
    vi.stubGlobal("EventSource", FakeSource);
    render(<AppShell />);
    await waitFor(() => expect(useApp.getState().boot).toBe("ready"));
    let asked = 0;
    server.use(
      http.get("*/api/jobs", () => {
        asked += 1;
        return HttpResponse.json({ detail: "open the link `zephyr app` printed", reason: "token" }, { status: 401 });
      }),
    );
    let ended: Job | null = null;
    act(() => {
      void runJob(job()).then((j) => (ended = j));
    });
    act(() => FakeSource.find("/jobs/").onerror!());
    await waitFor(() => expect(useApp.getState().boot).toBe("token"));
    expect(screen.getByText(/Open the link/)).toBeTruthy();
    await waitFor(() => expect(ended?.state).toBe("cancelled"));
    await new Promise((r) => setTimeout(r, 1500)); // a retry would have come after 1 s
    expect(asked).toBe(1);
  });
});

describe("the log", () => {
  it("reads what the server logged, then follows the stream in batches, each entry once", async () => {
    vi.stubGlobal("EventSource", FakeSource);
    const before = mockState.log.length;
    expect(before).toBeGreaterThan(0);
    act(() => followLog());
    const source = FakeSource.find("/log/events");
    expect(source.url).toBe("/api/log/events?token=mock");
    await waitFor(() => expect(useApp.getState().log.length).toBe(before));

    let updates = 0;
    const stop = useApp.subscribe((s, prev) => {
      if (s.log !== prev.log) updates += 1;
    });
    const last = mockState.logSeq;
    act(() => {
      source.emit("entry", entry(last)); // already read: kept once
      for (let k = 1; k <= 500; k++) source.emit("entry", entry(last + k));
    });
    await waitFor(() => expect(useApp.getState().log.at(-1)?.seq).toBe(last + 500));
    stop();
    expect(updates).toBe(1);
    expect(useApp.getState().log.length).toBe(before + 500);
  });

  it("after the stream drops, says the server is not reachable until it answers, then catches up", async () => {
    vi.stubGlobal("EventSource", FakeSource);
    session();
    act(() => followLog());
    await waitFor(() => expect(useApp.getState().log.length).toBe(mockState.log.length));
    let reachable = false;
    const asked: (string | null)[] = [];
    server.use(
      http.get("*/api/log", ({ request }) => {
        asked.push(new URL(request.url).searchParams.get("after"));
        return reachable
          ? HttpResponse.json({ entries: [entry(mockState.logSeq + 1, { text: "while away" })], next: 0 })
          : HttpResponse.error();
      }),
    );
    const first = FakeSource.find("/log/events");
    act(() => first.onerror!());
    expect(first.closed).toBe(true);
    await waitFor(() => expect(useApp.getState().boot).toBe("offline"));
    reachable = true;
    await waitFor(() => expect(useApp.getState().log.at(-1)?.text).toBe("while away"), { timeout: 4000 });
    expect(asked[0]).toBe(String(mockState.logSeq));
    expect(useApp.getState().boot).toBe("ready");
    expect(FakeSource.find("/log/events")).not.toBe(first);
  });

  it("stops and asks for the new link when the server answers 401", async () => {
    vi.stubGlobal("EventSource", FakeSource);
    act(() => followLog());
    server.use(http.get("*/api/log", () => HttpResponse.json({ detail: "token" }, { status: 401 })));
    act(() => FakeSource.find("/log/events").onerror!());
    await waitFor(() => expect(useApp.getState().boot).toBe("token"));
    expect(FakeSource.all.filter((s) => s.url.includes("/log/events"))).toHaveLength(1);
  });

  it("filters to commands or warnings, colours them, and copies what it shows", async () => {
    const copied: string[] = [];
    vi.stubGlobal("navigator", { ...navigator, clipboard: { writeText: async (t: string) => void copied.push(t) } });
    useApp.setState({ jobs: [job({ state: "done" })] });
    useApp.getState().addLog([
      entry(1, { text: "Opened project /p" }),
      entry(2, { source: "command", text: "zephyr predict" }),
      entry(3, { source: "output", text: "decoding 12%", job: "j7" }),
      entry(4, { source: "output", level: "warning", text: "12 frames dropped", job: "j7" }),
      entry(5, { level: "error", text: "Failed: Predicting" }),
    ]);
    render(<LogDrawer />);
    expect(lineTexts()).toHaveLength(5);
    expect(screen.getByText("12 frames dropped").className).toContain("text-warn");
    expect(screen.getByText("Failed: Predicting").className).toContain("text-poor");
    expect(screen.getAllByText("predict")).toHaveLength(2); // output under its command's name

    fireEvent.click(screen.getByRole("button", { name: "Commands" }));
    expect(lineTexts()).toEqual(["zephyr predict", "decoding 12%", "12 frames dropped"]);
    fireEvent.click(screen.getByRole("button", { name: "Warnings" }));
    expect(lineTexts()).toEqual(["12 frames dropped", "Failed: Predicting"]);
    fireEvent.click(screen.getByRole("button", { name: "Copy" }));
    await waitFor(() => expect(copied).toHaveLength(1));
    expect(copied[0]).toBe(logText(useApp.getState().log.filter((e) => e.level !== "info"), useApp.getState().jobs));
    expect(copied[0]!.split("\n")).toHaveLength(2);
    expect(copied[0]).toMatch(/ {2}predict {2}12 frames dropped$/m);
  });

  it("keeps the last entries and renders only the lines in view", () => {
    useApp.getState().addLog(Array.from({ length: LOG_KEEP + 1000 }, (_, k) => entry(k + 1)));
    expect(useApp.getState().log).toHaveLength(LOG_KEEP);
    expect(useApp.getState().log[0]!.seq).toBe(1001);
    render(<LogDrawer />);
    const rows = screen.getByRole("log").querySelectorAll("[data-level]").length;
    expect(rows).toBeGreaterThan(0);
    expect(rows).toBeLessThan(100);
  });

  it("opens and closes with the status bar's Log and with L, but not while typing", async () => {
    render(
      <>
        <AppShell />
        <input aria-label="field" />
      </>,
    );
    await waitFor(() => expect(useApp.getState().boot).toBe("ready"));
    fireEvent.click(screen.getByRole("button", { name: "Log" }));
    expect(screen.getByRole("region", { name: "Log" })).toBeTruthy();
    fireEvent.keyDown(window, { key: "l" });
    expect(screen.queryByRole("region", { name: "Log" })).toBeNull();
    fireEvent.keyDown(screen.getByLabelText("field"), { key: "l" });
    expect(screen.queryByRole("region", { name: "Log" })).toBeNull();
    fireEvent.keyDown(window, { key: "L" });
    expect(screen.getByRole("region", { name: "Log" })).toBeTruthy();
    // Without EventSource (jsdom) the log is read once.
    await waitFor(() => expect(screen.getByText(/Opened project/)).toBeTruthy());
  });
});

import { act, render, screen, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { afterEach, describe, expect, it, vi } from "vitest";
import { followJob, runJob } from "@/lib/jobs";
import type { Job } from "@/lib/types";
import { server } from "@/test/setup";
import { useApp } from "@/store";
import { JobLog } from "./JobLog";
import { AppShell } from "./shell/AppShell";
import { StatusBar } from "./shell/StatusBar";

/** A stand-in for EventSource that the test drives. */
class FakeSource {
  static last: FakeSource | null = null;
  url: string;
  listeners: Record<string, ((e: MessageEvent<string>) => void)[]> = {};
  onerror: (() => void) | null = null;
  closed = false;
  constructor(url: string) {
    this.url = url;
    FakeSource.last = this;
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

afterEach(() => vi.unstubAllGlobals());

describe("job log", () => {
  it("follows a job; a failure turns the label poor and opens the drawer on the last lines", () => {
    vi.stubGlobal("EventSource", FakeSource);
    render(
      <>
        <JobLog />
        <StatusBar />
      </>,
    );
    act(() => followJob(job()));
    const source = FakeSource.last!;
    expect(source.url).toBe("/api/jobs/j7/events?token=mock");

    act(() => {
      source.emit("log", { line: "frame 1" });
      source.emit("state", job());
      source.emit("progress", { progress: 0.4 });
    });
    expect(screen.getByRole("progressbar").getAttribute("aria-valuenow")).toBe("40");
    expect(useApp.getState().logOpen).toBe(false);

    act(() => {
      source.emit("log", { line: "RuntimeError: out of memory" });
      source.emit("state", job({ state: "failed", returncode: 1 }));
    });
    expect(source.closed).toBe(true);
    expect(useApp.getState().logOpen).toBe(true);
    const label = screen.getByText("Predicting 5 videos: failed");
    expect(label.className).toContain("text-poor");
    expect(screen.getByLabelText("Job log").textContent).toContain("RuntimeError: out of memory");
  });

  it("replaces the log when the stream replays it on reconnect", async () => {
    vi.stubGlobal("EventSource", FakeSource);
    useApp.getState().setLog("j7", ["old 1", "old 2"]);
    act(() => followJob(job()));
    act(() => {
      FakeSource.last!.emit("log", { line: "old 1" });
      FakeSource.last!.emit("log", { line: "old 2" });
      FakeSource.last!.emit("log", { line: "new 3" });
    });
    await waitFor(() => expect(useApp.getState().logs.j7).toEqual(["old 1", "old 2", "new 3"]));
  });

  it("puts a replayed log in the store in one batch, not one copy per line", async () => {
    vi.stubGlobal("EventSource", FakeSource);
    act(() => followJob(job()));
    let updates = 0;
    const stop = useApp.subscribe((s, before) => {
      if (s.logs !== before.logs) updates += 1;
    });
    const lines = Array.from({ length: 5000 }, (_, k) => `line ${k}`);
    act(() => {
      for (const line of lines) FakeSource.last!.emit("log", { line });
    });
    await waitFor(() => expect(useApp.getState().logs.j7?.length).toBe(5000));
    act(() => {
      FakeSource.last!.emit("log", { line: "last" });
      FakeSource.last!.emit("state", job({ state: "done", returncode: 0 }));
    });
    expect(useApp.getState().logs.j7?.at(-1)).toBe("last"); // flushed with the state
    stop();
    expect(updates).toBe(2);
  });

  it("after the stream drops, keeps trying until the server answers, then shows the job's end", async () => {
    vi.stubGlobal("EventSource", FakeSource);
    useApp.getState().setSession({ version: "1", host: "gpu-box", cuda: true, device: null, ffmpeg: true, project: null, recent: [] });
    render(<StatusBar />);
    act(() => followJob(job({ progress: 0.7 })));
    let reachable = false;
    server.use(
      http.get("*/api/jobs", () =>
        reachable ? HttpResponse.json([job({ state: "done", progress: 1, returncode: 0 })]) : HttpResponse.error(),
      ),
    );
    act(() => FakeSource.last!.onerror!());
    await waitFor(() => expect(useApp.getState().boot).toBe("offline"));
    expect(screen.getByText("gpu-box: not reachable")).toBeTruthy();
    reachable = true;
    await waitFor(() => expect(useApp.getState().jobs.find((j) => j.id === "j7")?.state).toBe("done"), { timeout: 4000 });
    expect(useApp.getState().boot).toBe("ready");
  });
  it("settles a followed job as cancelled when the restarted server no longer has it", async () => {
    vi.stubGlobal("EventSource", FakeSource);
    useApp.getState().setSession({ version: "1", host: "gpu-box", cuda: true, device: null, ffmpeg: true, project: null, recent: [] });
    server.use(http.get("*/api/jobs", () => HttpResponse.json([job({ id: "jnew-1", label: "Other" })])));
    let ended: Job | null = null;
    act(() => {
      void runJob(job()).then((j) => (ended = j));
    });
    act(() => FakeSource.last!.onerror!());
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
    act(() => FakeSource.last!.onerror!());
    await waitFor(() => expect(useApp.getState().boot).toBe("token"));
    expect(screen.getByText(/Open the link/)).toBeTruthy();
    await waitFor(() => expect(ended?.state).toBe("cancelled"));
    await new Promise((r) => setTimeout(r, 1500)); // a retry would have come after 1 s
    expect(asked).toBe(1);
  });
});

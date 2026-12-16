import { act, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { followJob } from "@/lib/jobs";
import type { Job } from "@/lib/types";
import { useApp } from "@/store";
import { JobLog } from "./JobLog";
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

  it("replaces the log when the stream replays it on reconnect", () => {
    vi.stubGlobal("EventSource", FakeSource);
    useApp.getState().setLog("j7", ["old 1", "old 2"]);
    act(() => followJob(job()));
    act(() => {
      FakeSource.last!.emit("log", { line: "old 1" });
      FakeSource.last!.emit("log", { line: "old 2" });
      FakeSource.last!.emit("log", { line: "new 3" });
    });
    expect(useApp.getState().logs.j7).toEqual(["old 1", "old 2", "new 3"]);
  });
});

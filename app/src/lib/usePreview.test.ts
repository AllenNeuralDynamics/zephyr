import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { DEFAULT_GLOB, usePreview } from "./usePreview";

vi.mock("./api", async (original) => ({
  ...(await original<typeof import("./api")>()),
  measurePreview: vi.fn(() => new Promise(() => {})),
}));

describe("usePreview", () => {
  beforeEach(() => vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] }));
  afterEach(() => vi.useRealTimers());

  // The pause before a typed pattern applies must not outlive a new folder: React may run
  // the effect cleanup that cancels it only after the folder's render (a folder listing
  // resolves outside an event), so the old pattern used to land on the new folder.
  it("drops a pattern still waiting to apply when a new folder resets it", () => {
    const { result } = renderHook(() => usePreview());
    act(() => result.current.showFolder("/videos/a"));
    act(() => result.current.setGlob("812*"));
    act(() => {
      result.current.showFolder("/videos/b");
      vi.advanceTimersByTime(250); // the old pause ends before the folder's effects ran
    });
    expect(result.current.glob).toBe(DEFAULT_GLOB);
    expect(result.current.pattern).toBe(DEFAULT_GLOB);
    expect(result.current.pending).toBe(false);
  });

  it("still applies a pattern after the pause", () => {
    const { result } = renderHook(() => usePreview());
    act(() => result.current.showFolder("/videos/a"));
    act(() => result.current.setGlob("812*"));
    expect(result.current.pending).toBe(true);
    act(() => vi.advanceTimersByTime(250));
    expect(result.current.pattern).toBe("812*");
    expect(result.current.pending).toBe(false);
  });
});

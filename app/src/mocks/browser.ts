// The mock server in the browser (`VITE_MOCK=1`). Any token is replaced by the mock's.
import { setupWorker } from "msw/browser";
import { setToken } from "@/lib/api";
import { createHandlers, MockState } from "./handlers";

declare global {
  interface Window {
    /** For screenshots and manual checks: start a fake job, or one that fails. */
    zephyrMock?: {
      state: MockState;
      startJob: (opts?: { fail?: boolean }) => void;
      /** Log *n* lines of command output at once (for a long log). */
      flood: (n: number) => void;
    };
  }
}

export async function startMock() {
  const state = new MockState();
  const worker = setupWorker(...createHandlers(state));
  await worker.start({ onUnhandledFrame: "bypass", quiet: true });
  // `?token=none` shows what a tab without the token gets; `?recent=N` keeps N recent projects.
  const url = new URL(window.location.href);
  const recent = url.searchParams.get("recent");
  if (recent !== null) state.recent = state.recent.slice(0, Number(recent));
  url.searchParams.delete("recent");
  setToken(url.searchParams.get("token") === "none" ? null : state.token);
  url.searchParams.delete("token");
  window.history.replaceState(null, "", url.pathname + url.search);
  window.zephyrMock = {
    state,
    startJob: ({ fail = false } = {}) => {
      const job = state.startJob("Predicting video 5 of 5", "predict", "--out predictions/2024-06 --keep-frames", {
        steps: 40,
        ms: 500,
        failAt: fail ? 4 : undefined,
      });
      void import("@/lib/jobs").then(({ followJob }) => followJob(job.job));
    },
    flood: (n) => state.flood(n),
  };
}

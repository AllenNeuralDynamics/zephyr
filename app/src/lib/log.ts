// Keeps the store's log in step with the server's: `GET /log?after=` on open and after a
// reconnect, `GET /log/events` while the app runs. Entries are merged by `seq`, so a
// stretch read twice (the stream and a read overlapping) is kept once.
import { useApp } from "../store";
import { ApiError, getLog, logEvents } from "./api";
import { RETRY_S } from "./jobs";
import type { LogEntry } from "./types";

/** Milliseconds stream entries wait to reach the store together (a timer, so a hidden
 * tab still flushes and its buffer stays small). */
export const LOG_FLUSH_MS = 50;

let stopStream: (() => void) | null = null;
let retry: ReturnType<typeof setTimeout> | null = null;
/** Bumped by each (re)start, so callbacks of an older stream do nothing. */
let generation = 0;

const lastSeq = () => useApp.getState().log.at(-1)?.seq;

/** Read what the server logged since the last entry the app has. */
async function catchUp(): Promise<void> {
  const page = await getLog(lastSeq());
  useApp.getState().addLog(page.entries);
}

function connect(gen: number, attempt: number): void {
  let pending: LogEntry[] = [];
  let timer: ReturnType<typeof setTimeout> | null = null;
  const flush = () => {
    if (timer !== null) clearTimeout(timer);
    timer = null;
    if (pending.length && gen === generation) useApp.getState().addLog(pending);
    pending = [];
  };
  stopStream = logEvents({
    entry: (entry) => {
      pending.push(entry);
      timer ??= setTimeout(flush, LOG_FLUSH_MS);
    },
    error: () => {
      flush();
      if (gen !== generation) return;
      stopStream = null;
      recover(gen, attempt);
    },
  });
  // The stream sends only what comes next: read what came before (or while it opened).
  void catchUp().catch(() => undefined);
}

/**
 * The stream dropped (the server or the SSH tunnel went away): try reading the log
 * until the server answers, as a dropped job stream does, then follow again. A `401`:
 * the server restarted with a new token, so the page asks for the new link and stops.
 */
function recover(gen: number, attempt: number): void {
  void catchUp()
    .then(() => {
      if (gen !== generation) return;
      const app = useApp.getState();
      if (app.boot === "offline") app.setBoot("ready");
      connect(gen, 0);
    })
    .catch((e: unknown) => {
      if (gen !== generation) return;
      if (e instanceof ApiError && e.status === 401) {
        useApp.getState().setBoot("token");
        return;
      }
      useApp.getState().setBoot("offline");
      const wait = RETRY_S[Math.min(attempt, RETRY_S.length - 1)]!;
      retry = setTimeout(() => recover(gen, attempt + 1), wait * 1000);
    });
}

/** Stop following the log (a new `followLog` does it first). */
export function stopLog(): void {
  generation += 1;
  stopStream?.();
  stopStream = null;
  if (retry !== null) clearTimeout(retry);
  retry = null;
}

/** Follow the server's log from now on (where `EventSource` is missing: read it once). */
export function followLog(): void {
  stopLog();
  const gen = generation;
  if (typeof EventSource === "undefined") {
    void catchUp().catch(() => undefined);
    return;
  }
  connect(gen, 0);
}

// Follow one run: its history (and status) from `GET /train/runs/{id}/events` while it
// trains or waits, read once otherwise. Reopening the page mid-run reads the history
// from the start again (`after=0`), so the curves come back whole.
import { useEffect, useRef, useState } from "react";
import { getHistory, getRun, runEvents } from "@/lib/api/train";
import type { HistoryRow, RunSummary } from "@/lib/types";
import { patchRun } from "@/stores/train";
import { mergeRows } from "./progress";

/** Seconds before following again after the stream dropped. */
const RETRY_S = 3;

export function useRunFollow(run: RunSummary | null): { rows: HistoryRow[]; status: RunSummary | null } {
  const id = run?.id ?? null;
  const live = !!run && (run.running || run.queued);
  const [rows, setRows] = useState<HistoryRow[]>([]);
  const [status, setStatus] = useState<RunSummary | null>(run);
  const rowsRef = useRef<HistoryRow[]>([]);
  const statusRef = useRef<RunSummary | null>(run);
  statusRef.current = status && status.id === id ? status : run;

  useEffect(() => {
    rowsRef.current = [];
    setRows([]);
    setStatus(run);
    // Only a new run starts afresh; status changes of this one come through the stream.
  }, [id]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!id) return;
    let stopped = false;
    let stop: (() => void) | null = null;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const take = (page: HistoryRow[], next: number) => {
      rowsRef.current = mergeRows(rowsRef.current, page, next - page.length);
      setRows(rowsRef.current);
    };
    const once = () =>
      getHistory(id, 0)
        .then((h) => !stopped && take(h.rows, h.next))
        .catch(() => undefined);
    const follow = () => {
      stop = runEvents(
        id,
        {
          history: (h) => take(h.rows, h.next),
          status: (s) => {
            const full = { ...(statusRef.current ?? {}), ...s, modified: statusRef.current?.modified ?? null } as RunSummary;
            setStatus(full);
            patchRun(full);
            if (!s.running && !s.queued) {
              // It ended (or stopped): read the history once more, then let the stream go.
              stop?.();
              stop = null;
              void once();
              void getRun(id)
                .then((r) => !stopped && (setStatus(r), patchRun(r)))
                .catch(() => undefined);
            }
          },
          error: () => {
            stop = null;
            if (!stopped) timer = setTimeout(follow, RETRY_S * 1000);
          },
        },
        rowsRef.current.length,
      );
    };
    if (live && typeof EventSource !== "undefined") follow();
    else void once();
    return () => {
      stopped = true;
      stop?.();
      if (timer) clearTimeout(timer);
    };
  }, [id, live]);

  return { rows, status: status && status.id === id ? status : run };
}

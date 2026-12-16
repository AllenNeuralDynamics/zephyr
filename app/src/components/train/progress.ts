// A run's progress from its history: how long it has trained, and a rough time left
// (at most: early stopping may end it sooner), as the Qt Train page says it.
import type { HistoryRow, RunSummary } from "@/lib/types";

/** "45 s", "12 min", "2 h 05 min". */
export function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "–";
  if (seconds < 90) return `${Math.round(seconds)} s`;
  const minutes = Math.round(seconds / 60);
  if (minutes < 90) return `${minutes} min`;
  return `${Math.floor(minutes / 60)} h ${String(minutes % 60).padStart(2, "0")} min`;
}

export type Progress = {
  epochs: number;
  planned: number | null;
  /** Seconds trained (the history's `seconds`, summed). */
  elapsed: number | null;
  perEpoch: number | null;
  /** At most this long still, while it runs; null when the history cannot tell. */
  left: number | null;
  best: number | null;
};

/** What the history says of a run's progress. */
export function progressOf(rows: HistoryRow[], run: Pick<RunSummary, "planned" | "running" | "queued"> | null): Progress {
  const secs = rows.map((r) => r.seconds).filter((s): s is number => typeof s === "number" && Number.isFinite(s));
  const elapsed = secs.length ? secs.reduce((a, b) => a + b, 0) : null;
  const perEpoch = secs.length ? elapsed! / secs.length : null;
  const planned = run?.planned ?? null;
  const done = rows.length;
  const remaining = planned !== null ? Math.max(0, planned - done) : null;
  const left = run && (run.running || run.queued) && perEpoch !== null && remaining !== null && remaining > 0 ? remaining * perEpoch : null;
  const bests = rows.filter((r) => r.since_best === 0).map((r) => r.epoch + 1);
  return { epochs: done, planned, elapsed, perEpoch, left, best: bests.at(-1) ?? null };
}

/** "epoch 12 of 40 · 41 s per epoch · trained 8 min · at most 20 min left" */
export function progressText(p: Progress, run: Pick<RunSummary, "running" | "queued" | "stopped" | "finished"> | null): string {
  if (!run) return "";
  if (run.queued && !p.epochs) return "Waiting for its turn";
  if (!p.epochs) return run.running ? "Starting: preparing the data" : "Not started";
  const parts = [`epoch ${p.epochs}${p.planned ? ` of ${p.planned}` : ""}`];
  if (p.perEpoch !== null) parts.push(`${formatDuration(p.perEpoch)} per epoch`);
  if (p.elapsed !== null) parts.push(`trained ${formatDuration(p.elapsed)}`);
  if (p.left !== null) parts.push(`at most ${formatDuration(p.left)} left`);
  else if (run.stopped) parts.push("stopped: Resume continues it");
  return parts.join(" · ");
}

/** History rows appended to *rows* from a page starting at *from* (rows before it kept). */
export function mergeRows(rows: HistoryRow[], page: HistoryRow[], from: number): HistoryRow[] {
  if (from > rows.length) return rows; // a gap: wait for the full read
  return [...rows.slice(0, from), ...page];
}

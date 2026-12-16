import { Check, Copy, Square, X } from "lucide-react";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { cancelJob } from "@/lib/api";
import type { Job, LogEntry } from "@/lib/types";
import { cn } from "@/lib/utils";
import { isFinished, type LogFilter, logShows, useApp } from "@/store";
import { Button } from "../ui/button";

/** Height of one log line, px: the list renders only the lines in view. */
export const LOG_ROW = 18;
/** Lines rendered above and below the view, so a fast scroll does not show a gap. */
const OVERSCAN = 20;

const FILTERS: { id: LogFilter; label: string }[] = [
  { id: "all", label: "Everything" },
  { id: "commands", label: "Commands" },
  { id: "warnings", label: "Warnings" },
];

/** "14:02:11", the entry's time on this computer's clock. */
export function logTime(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "";
  const p = (n: number) => String(n).padStart(2, "0");
  return `${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
}

/** The source column: a command's output is shown under the command's name when known. */
function sourceOf(entry: LogEntry, jobs: Job[]): string {
  if (entry.source !== "output" || entry.job === null) return entry.source;
  return jobs.find((j) => j.id === entry.job)?.command ?? entry.source;
}

/** The lines as "Copy" puts them on the clipboard. */
export function logText(entries: LogEntry[], jobs: Job[] = []): string {
  return entries.map((e) => `${logTime(e.time)}  ${sourceOf(e, jobs)}  ${e.text}`).join("\n");
}

/** Index of the first entry with `seq >= seq` (entries are in `seq` order). */
function indexOfSeq(entries: LogEntry[], seq: number): number {
  let lo = 0;
  let hi = entries.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (entries[mid]!.seq < seq) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/**
 * The lines, windowed: only those in view (and `OVERSCAN` around) are in the page. It
 * follows the tail unless the user scrolled up; then the lines in view stay put while
 * new ones arrive or old ones are dropped.
 */
function LogLines({ entries, jobs, empty }: { entries: LogEntry[]; jobs: Job[]; empty: string }) {
  const body = useRef<HTMLDivElement>(null);
  const stick = useRef(true);
  /** The entry at the top of the view and how far it is scrolled past, kept while not following. */
  const anchor = useRef<{ seq: number; offset: number } | null>(null);
  const [view, setView] = useState({ top: 0, height: 0 });

  useLayoutEffect(() => {
    const el = body.current;
    if (!el) return;
    const measure = () => setView({ top: el.scrollTop, height: el.clientHeight });
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  useLayoutEffect(() => {
    const el = body.current;
    if (!el) return;
    if (stick.current) el.scrollTop = el.scrollHeight;
    else if (anchor.current) {
      const at = indexOfSeq(entries, anchor.current.seq);
      el.scrollTop = at * LOG_ROW + anchor.current.offset;
    }
    setView({ top: el.scrollTop, height: el.clientHeight });
  }, [entries]);

  const onScroll = (e: React.UIEvent<HTMLDivElement>) => {
    const el = e.currentTarget;
    stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < LOG_ROW / 2;
    const i = Math.min(entries.length - 1, Math.floor(el.scrollTop / LOG_ROW));
    anchor.current = i >= 0 ? { seq: entries[i]!.seq, offset: el.scrollTop - i * LOG_ROW } : null;
    setView({ top: el.scrollTop, height: el.clientHeight });
  };

  const height = view.height || 400; // before layout (and in tests): a screenful
  const first = Math.max(0, Math.floor(view.top / LOG_ROW) - OVERSCAN);
  const last = Math.min(entries.length, Math.ceil((view.top + height) / LOG_ROW) + OVERSCAN);

  return (
    <div
      ref={body}
      onScroll={onScroll}
      role="log"
      aria-label="Log lines"
      className="mono min-h-0 overflow-auto px-3 py-1.5 text-[11.5px] select-text"
    >
      {entries.length === 0 ? (
        <span className="text-faint">{empty}</span>
      ) : (
        <div className="relative w-max min-w-full" style={{ height: entries.length * LOG_ROW }}>
          <div style={{ transform: `translateY(${first * LOG_ROW}px)` }}>
            {entries.slice(first, last).map((e) => (
              <div
                key={e.seq}
                data-level={e.level}
                className="grid grid-cols-[62px_64px_auto] gap-2 whitespace-pre"
                style={{ height: LOG_ROW, lineHeight: `${LOG_ROW}px` }}
              >
                <span className="text-faint">{logTime(e.time)}</span>
                <span className="truncate text-faint">{sourceOf(e, jobs)}</span>
                <span className={e.level === "error" ? "text-poor" : e.level === "warning" ? "text-warn" : "text-dim"}>
                  {e.text}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

/** "Copy command" and "Stop" for the job the drawer is about. */
function JobControls({ job }: { job: Job }) {
  const [copied, setCopied] = useState(false);
  const [stopping, setStopping] = useState(false);
  useEffect(() => setStopping(false), [job.id, job.state]);

  const copy = async () => {
    await navigator.clipboard?.writeText(job.command_line).catch(() => undefined);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1200);
  };
  const stop = async () => {
    setStopping(true);
    try {
      useApp.getState().upsertJob(await cancelJob(job.id));
    } catch {
      setStopping(false);
    }
  };

  return (
    <>
      <span
        className={cn("min-w-0 truncate", job.state === "failed" ? "text-poor" : "text-dim")}
        title={job.command_line}
      >
        {job.label}
        {job.state === "failed" && `: failed${job.returncode !== null ? ` (exit ${job.returncode})` : ""}`}
      </span>
      <Button size="sm" onClick={() => void copy()}>
        {copied ? <Check size={12} /> : <Copy size={12} />}
        {copied ? "Copied" : "Copy command"}
      </Button>
      {!isFinished(job) && (
        <Button size="sm" disabled={stopping} onClick={() => void stop()}>
          <Square size={11} />
          Stop
        </Button>
      )}
    </>
  );
}

/**
 * The bottom drawer: the app's log on any screen, one line per entry, filtered to
 * everything, commands or warnings (and to one job, after it failed). "Copy" copies
 * what the filter shows.
 */
export function LogDrawer() {
  const log = useApp((s) => s.log);
  const jobs = useApp((s) => s.jobs);
  const filter = useApp((s) => s.logFilter);
  const logJob = useApp((s) => s.logJob);
  const setLogFilter = useApp((s) => s.setLogFilter);
  const setLogOpen = useApp((s) => s.setLogOpen);
  const [copied, setCopied] = useState(false);

  const shown = useMemo(() => log.filter((e) => logShows(e, filter, logJob)), [log, filter, logJob]);
  const filteredJob = logJob === null ? null : (jobs.find((j) => j.id === logJob) ?? null);
  const running = jobs.find((j) => !isFinished(j)) ?? null;
  const job = filteredJob ?? running;

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !document.querySelector("[role=dialog]")) setLogOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [setLogOpen]);

  const copy = async () => {
    await navigator.clipboard?.writeText(logText(shown, jobs)).catch(() => undefined);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1200);
  };

  const chip = "rounded-full border px-2 py-px leading-[1.45]";
  return (
    <section
      aria-label="Log"
      className="chrome grid h-[150px] grid-rows-[28px_minmax(0,1fr)] border-t border-line bg-[#0A0B0C] text-[11.5px]"
    >
      <header className="flex min-w-0 items-center gap-2.5 border-b border-line px-3 text-dim">
        <b className="font-medium text-text">Log</b>
        {FILTERS.map((f) => (
          <button
            key={f.id}
            type="button"
            aria-pressed={filter === f.id}
            onClick={() => setLogFilter(f.id)}
            className={cn(chip, filter === f.id ? "border-accent text-accent" : "border-line hover:text-text")}
          >
            {f.label}
          </button>
        ))}
        {logJob !== null && (
          <button
            type="button"
            title="Show every job's lines"
            onClick={() => useApp.getState().showJobLog(null)}
            className={cn(chip, "flex max-w-[220px] items-center gap-1 border-accent text-accent")}
          >
            <span className="truncate">Only {filteredJob?.label ?? "this job"}</span>
            <X size={11} className="flex-none" />
          </button>
        )}
        <span className="flex-1" />
        {job && <JobControls job={job} />}
        <Button size="sm" variant="ghost" disabled={!shown.length} onClick={() => void copy()}>
          {copied ? <Check size={12} /> : <Copy size={12} />}
          {copied ? "Copied" : "Copy"}
        </Button>
        <Button
          size="icon"
          variant="ghost"
          className="-mr-1.5 h-[22px] w-[22px]"
          aria-label="Close log"
          title="Close (Esc)"
          onClick={() => setLogOpen(false)}
        >
          <X size={14} />
        </Button>
      </header>
      <LogLines
        key={`${filter}:${logJob ?? ""}`}
        entries={shown}
        jobs={jobs}
        empty={log.length === 0 ? "Nothing logged yet" : logJob !== null ? "No lines from this job" : "No lines to show"}
      />
    </section>
  );
}

import { Check, Copy, Square, X } from "lucide-react";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { cancelJob } from "@/lib/api";
import { loadLog } from "@/lib/jobs";
import { cn } from "@/lib/utils";
import { isFinished, shownJob, useApp } from "@/store";
import { Button } from "./ui/button";

const STATE_TEXT = {
  queued: "Waiting",
  running: "Running",
  done: "Done",
  failed: "Failed",
  cancelled: "Stopped",
} as const;

/** The bottom drawer: the shown job's log, "Copy command" and "Stop". */
export function JobLog() {
  const job = useApp(shownJob);
  const lines = useApp((s) => (job ? s.logs[job.id] : undefined));
  const jobs = useApp((s) => s.jobs);
  const showJob = useApp((s) => s.showJob);
  const setLogOpen = useApp((s) => s.setLogOpen);
  const body = useRef<HTMLDivElement>(null);
  const stick = useRef(true);
  const [copied, setCopied] = useState(false);
  const [stopping, setStopping] = useState(false);

  useLayoutEffect(() => {
    const el = body.current;
    if (el && stick.current) el.scrollTop = el.scrollHeight;
  }, [lines, job?.id]);

  useEffect(() => {
    setStopping(false);
  }, [job?.id, job?.state]);

  // A job that ended before this page loaded is not followed: read its log once.
  const ended = !!job && isFinished(job);
  useEffect(() => {
    if (job && ended && !useApp.getState().logs[job.id]) void loadLog(job.id);
  }, [job?.id, ended]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !document.querySelector("[role=dialog]")) setLogOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [setLogOpen]);

  const copy = async () => {
    if (!job) return;
    await navigator.clipboard?.writeText(job.command_line).catch(() => undefined);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1200);
  };

  const stop = async () => {
    if (!job) return;
    setStopping(true);
    try {
      useApp.getState().upsertJob(await cancelJob(job.id));
    } catch {
      setStopping(false);
    }
  };

  return (
    <section
      aria-label="Job log"
      className="chrome grid h-[220px] grid-rows-[32px_minmax(0,1fr)] border-t border-line bg-panel"
    >
      <header className="flex min-w-0 items-center gap-2.5 border-b border-line px-2.5">
        {jobs.length > 1 ? (
          <select
            aria-label="Job"
            className="h-[22px] max-w-[260px] rounded-sm border border-line bg-raise px-1 text-[12px] text-text outline-none"
            value={job?.id ?? ""}
            onChange={(e) => showJob(e.target.value)}
          >
            {jobs.map((j) => (
              <option key={j.id} value={j.id}>
                {j.label}
              </option>
            ))}
          </select>
        ) : (
          <span className="font-medium">{job?.label ?? "No jobs yet"}</span>
        )}
        {job && (
          <span
            className={cn(
              "text-[11.5px]",
              job.state === "failed" ? "text-poor" : job.state === "done" ? "text-good" : "text-dim",
            )}
          >
            {STATE_TEXT[job.state]}
            {job.state === "failed" && job.returncode !== null && (
              <span className="mono"> (exit {job.returncode})</span>
            )}
          </span>
        )}
        <span className="mono min-w-0 flex-1 truncate text-[11.5px] text-faint" title={job?.command_line}>
          {job?.command_line}
        </span>
        <Button size="sm" disabled={!job} onClick={() => void copy()}>
          {copied ? <Check size={12} /> : <Copy size={12} />}
          {copied ? "Copied" : "Copy command"}
        </Button>
        <Button size="sm" disabled={!job || isFinished(job) || stopping} onClick={() => void stop()}>
          <Square size={11} />
          Stop
        </Button>
        <Button
          size="icon"
          variant="ghost"
          className="h-[22px] w-[22px]"
          aria-label="Close log"
          title="Close (Esc)"
          onClick={() => setLogOpen(false)}
        >
          <X size={14} />
        </Button>
      </header>
      <div
        ref={body}
        onScroll={(e) => {
          const el = e.currentTarget;
          stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 8;
        }}
        className="mono overflow-auto bg-bg px-2.5 py-1.5 text-[11.5px] leading-[1.5] whitespace-pre text-dim select-text"
      >
        {lines?.length ? lines.join("\n") : <span className="text-faint">No output yet</span>}
      </div>
    </section>
  );
}

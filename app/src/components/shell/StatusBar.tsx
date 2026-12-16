import { cn } from "@/lib/utils";
import { isFinished, shownJob, useApp } from "@/store";

/** The bottom line: "Log", then the running job (or the screen's hints), then the server. */
export function StatusBar() {
  const job = useApp(shownJob);
  const hints = useApp((s) => s.hints);
  const notice = useApp((s) => s.notice);
  const host = useApp((s) => s.session?.host);
  const boot = useApp((s) => s.boot);
  const logOpen = useApp((s) => s.logOpen);
  const setLogOpen = useApp((s) => s.setLogOpen);

  const live = job && (!isFinished(job) || job.state === "failed") ? job : null;
  const failed = live?.state === "failed";

  return (
    <footer className="chrome flex min-w-0 items-center gap-4 border-t border-line bg-panel px-3 text-[11.5px] text-dim">
      <button
        type="button"
        aria-pressed={logOpen}
        title="Log (L)"
        onClick={() => setLogOpen(!logOpen)}
        className="-ml-1.5 flex-none rounded-[4px] px-1.5 py-0.5 hover:bg-raise hover:text-text aria-pressed:bg-raise aria-pressed:text-text"
      >
        Log
      </button>
      {live ? (
        <>
          <button
            type="button"
            onClick={() => useApp.getState().showJobLog(failed ? live.id : null)}
            className={cn("min-w-0 truncate hover:text-text", failed && "text-poor hover:text-poor")}
            data-state={live.state}
          >
            {failed ? `${live.label}: failed` : live.label}
          </button>
          {!failed && live.progress !== null && (
            <span
              role="progressbar"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={Math.round(live.progress * 100)}
              className="-ml-2 h-1 w-[90px] flex-none overflow-hidden rounded-sm bg-line"
            >
              <b className="block h-full bg-accent" style={{ width: `${Math.round(live.progress * 100)}%` }} />
            </span>
          )}
          {!failed && live.progress !== null && (
            <span className="mono -ml-2">{Math.round(live.progress * 100)}%</span>
          )}
        </>
      ) : notice ? (
        <span className="truncate text-poor" role="alert">
          {notice}
        </span>
      ) : hints.length ? (
        hints.map((h) => (
          <span key={h} className="truncate">
            {h}
          </span>
        ))
      ) : (
        <span>{boot === "offline" ? "Server not reachable" : boot === "ready" ? "Ready" : ""}</span>
      )}
      <span className="ml-auto flex flex-none items-center gap-1.5">
        <i
          className={cn(
            "inline-block h-[7px] w-[7px] rounded-full",
            boot === "ready" ? "bg-good" : boot === "loading" ? "bg-faint" : "bg-poor",
          )}
        />
        {host && boot === "offline"
          ? `${host}: not reachable`
          : (host ?? { loading: "Connecting", token: "No token", offline: "Offline", ready: "" }[boot])}
      </span>
    </footer>
  );
}

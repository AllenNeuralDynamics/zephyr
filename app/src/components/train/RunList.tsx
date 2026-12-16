// A compact list of runs (each fold × seed, smoke runs after): where each stands, the one
// shown marked. Used by Train (the experiment's runs) and Results (the project's).
import type { RunSummary } from "@/lib/types";
import { cn } from "@/lib/utils";

/** "training", "waiting", "stopped", "scored", "trained", "not started". */
export function stateOf(r: RunSummary): { text: string; tone: string } {
  if (r.running) return { text: r.epochs ? "training" : "starting", tone: "bg-accent" };
  if (r.queued) return { text: "waiting", tone: "bg-faint" };
  if (r.finished) return { text: "scored", tone: "bg-good" };
  if (r.stopped) return { text: "stopped", tone: "bg-warn" };
  if (r.trained) return { text: "trained", tone: "bg-good/60" };
  return { text: "not started", tone: "bg-line" };
}

/** A run's name within a list that shares its experiment: "seed 2", "cv_1 · seed 2", "smoke · seed 1". */
export function shortLabel(r: RunSummary, folds = 1): string {
  if (r.experiment === null || r.seed === null) return r.label;
  const parts = [folds > 1 && r.fold && r.fold !== r.experiment ? r.fold : null, `seed ${r.seed}`];
  return (r.smoke ? ["smoke", ...parts] : parts).filter(Boolean).join(" · ");
}

export function RunList({
  runs,
  selected,
  onSelect,
  label,
  name = (r) => r.label,
  detail,
}: {
  runs: RunSummary[];
  selected: string | null;
  onSelect: (id: string) => void;
  label: string;
  name?: (r: RunSummary) => string;
  /** The second line; default where it stands. */
  detail?: (r: RunSummary) => React.ReactNode;
}) {
  return (
    <ul role="listbox" aria-label={label} className="m-0 grid list-none content-start p-0">
      {runs.map((r) => {
        const s = stateOf(r);
        const frac = r.planned ? Math.min(1, r.epochs / r.planned) : r.finished ? 1 : 0;
        return (
          <li
            key={r.id}
            role="option"
            aria-selected={r.id === selected}
            aria-label={name(r)}
            title={r.path}
            onClick={() => onSelect(r.id)}
            className={cn(
              "grid cursor-pointer gap-0.5 border-l-2 border-transparent px-3 py-1.5 hover:bg-raise/60",
              r.id === selected && "border-accent bg-raise",
              r.smoke && r.id !== selected && "opacity-70",
            )}
          >
            <span className="flex min-w-0 items-center gap-1.5">
              <i className={cn("h-[7px] w-[7px] flex-none rounded-full", s.tone, r.running && "animate-pulse")} />
              <span className="mono min-w-0 flex-1 truncate text-[12px]">{name(r)}</span>
              <span className="text-[11px] whitespace-nowrap text-faint">{s.text}</span>
            </span>
            {detail ? (
              <span className="min-w-0 truncate pl-[13px] text-[11px] text-faint">{detail(r)}</span>
            ) : (
              <span className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-2 pl-[13px]">
                <span className="h-[3px] overflow-hidden rounded bg-line">
                  <span className={cn("block h-full", r.running ? "bg-accent" : "bg-faint")} style={{ width: `${frac * 100}%` }} />
                </span>
                <span className="mono text-[10.5px] text-faint">
                  {r.epochs}
                  {r.planned ? `/${r.planned}` : ""}
                </span>
              </span>
            )}
          </li>
        );
      })}
    </ul>
  );
}

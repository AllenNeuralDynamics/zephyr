// The Editor's Events tab: the inhale / exhale / violations filters and the event table
// (time, kind, rate), out-of-band breaths in poor. Clicking an event (or moving with the
// arrows while the table has the focus) centres the traces on it. Drawn as a window of
// rows: a long recording has thousands.
import { useMemo, useRef, useState } from "react";
import type { LabelAnalysis } from "@/lib/types";
import { cn } from "@/lib/utils";

const ROW = 19;

export type Filters = { inhale: boolean; exhale: boolean; violations: boolean };

/** The events the filters keep, as `[time, kind, rate, flagged]`. */
export function shownEvents(events: LabelAnalysis["events"] | undefined, f: Filters) {
  const out: { t: number; kind: "inhale" | "exhale"; rate: number | null; flagged: boolean }[] = [];
  if (!events) return out;
  for (let i = 0; i < events.t.length; i++) {
    const kind = events.kind[i]!;
    if (!f[kind]) continue;
    if (f.violations && !events.flagged[i]) continue;
    out.push({ t: events.t[i]!, kind, rate: events.rate[i] ?? null, flagged: !!events.flagged[i] });
  }
  return out;
}

export function Checks({ filters, onFilters }: { filters: Filters; onFilters: (f: Filters) => void }) {
  const box = (name: keyof Filters, label: string) => (
    <label className="flex cursor-pointer items-center gap-1.5">
      <input
        type="checkbox"
        className="h-[12px] w-[12px] cursor-pointer accent-[var(--accent)]"
        checked={filters[name]}
        onChange={(e) => onFilters({ ...filters, [name]: e.target.checked })}
      />
      {label}
    </label>
  );
  return (
    <div className="flex items-center gap-3 px-2.5 py-1.5 text-[11.5px] text-dim">
      {box("inhale", "inhale")}
      {box("exhale", "exhale")}
      {box("violations", "violations")}
    </div>
  );
}

export function EventTable({ events, onPick }: { events: ReturnType<typeof shownEvents>; onPick: (t: number) => void }) {
  const scroller = useRef<HTMLDivElement>(null);
  const [top, setTop] = useState(0);
  const [height, setHeight] = useState(400);
  const [current, setCurrent] = useState(-1);
  const first = Math.max(0, Math.floor(top / ROW) - 4);
  const last = Math.min(events.length, Math.ceil((top + height) / ROW) + 4);
  const slice = useMemo(() => events.slice(first, last), [events, first, last]);
  const pick = (i: number) => {
    const e = events[i];
    if (!e) return;
    setCurrent(i);
    onPick(e.t);
    const el = scroller.current;
    if (el) {
      if (i * ROW < el.scrollTop) el.scrollTop = i * ROW;
      else if ((i + 1) * ROW > el.scrollTop + el.clientHeight) el.scrollTop = (i + 1) * ROW - el.clientHeight;
    }
  };
  return (
    <div className="grid min-h-0 grid-rows-[auto_minmax(0,1fr)]">
      <div className="mono grid grid-cols-[1fr_1fr_1fr] border-b border-line px-2.5 py-[3px] text-[10.5px] text-faint">
        <span className="text-right">time (s)</span>
        <span className="pl-3">kind</span>
        <span className="text-right">rate (Hz)</span>
      </div>
      <div
        ref={(el) => {
          scroller.current = el;
          if (el && el.clientHeight && el.clientHeight !== height) setHeight(el.clientHeight);
        }}
        role="grid"
        aria-label="Events"
        aria-rowcount={events.length}
        tabIndex={0}
        data-own-keys=""
        className="min-h-0 overflow-y-auto outline-none focus-visible:ring-1 focus-visible:ring-accent focus-visible:ring-inset"
        onScroll={(e) => setTop(e.currentTarget.scrollTop)}
        onKeyDown={(e) => {
          if (e.key === "ArrowDown") pick(Math.min(events.length - 1, current + 1));
          else if (e.key === "ArrowUp") pick(Math.max(0, current - 1));
          else return;
          e.preventDefault();
          e.stopPropagation();
        }}
      >
        <div style={{ height: events.length * ROW, position: "relative" }}>
          {slice.map((e, k) => {
            const i = first + k;
            return (
              <div
                key={i}
                role="row"
                aria-selected={i === current}
                className={cn(
                  "mono absolute inset-x-0 grid cursor-pointer grid-cols-[1fr_1fr_1fr] items-center px-2.5 text-[11px] hover:bg-raise/60",
                  e.flagged ? "text-poor" : "text-dim",
                  i === current && "bg-raise text-text",
                )}
                style={{ top: i * ROW, height: ROW }}
                onClick={() => pick(i)}
              >
                <span className="text-right">{e.t.toFixed(2)}</span>
                <span className="pl-3">{e.kind}</span>
                <span className="text-right">{e.rate === null ? "" : e.rate.toFixed(2)}</span>
              </div>
            );
          })}
        </div>
        {!events.length && <p className="m-0 px-2.5 py-2 text-[11.5px] text-faint">No events</p>}
      </div>
    </div>
  );
}

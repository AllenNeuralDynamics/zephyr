import { useLayoutEffect, useRef, useState } from "react";
import { formatTime, keepFor } from "@/lib/format";
import type { Mods } from "@/lib/selection";
import type { MeasureSet, VideoRow } from "@/lib/types";
import { cn } from "@/lib/utils";
import { Name } from "./Name";

const ROW = 26;
const COLUMNS = "grid-cols-[minmax(120px,1fr)_minmax(0,2.4fr)_64px_56px_84px_64px_72px]";

/** How many characters of a path stay at its end when cut: its file name (dates sit there). */
export function pathKeep(path: string): number {
  return Math.min(48, path.length - path.lastIndexOf("/"));
}

/** "60 fps", or how the frame times are known. */
export function timingText(v: VideoRow): { fps: string; times: string } {
  if (v.frame_rate !== null) return { fps: `${+v.frame_rate.toFixed(3)}`, times: "rate" };
  return { fps: "–", times: v.timestamps === null ? "–" : v.timestamps ? "yes" : "missing" };
}

/**
 * The set's videos as a list, one row each: name, full path (cut in the middle, its end
 * kept; whole on hover), length, frame rate, timestamps, snout, predicted. Only the rows
 * on screen are drawn.
 */
export function VideoTable({
  set,
  selected,
  onPick,
  onOpen,
}: {
  set: MeasureSet;
  selected: Set<string>;
  onPick: (key: string, mods: Mods) => void;
  onOpen: (v: VideoRow) => void;
}) {
  const box = useRef<HTMLDivElement>(null);
  const [h, setH] = useState(0);
  const [top, setTop] = useState(0);
  useLayoutEffect(() => {
    const el = box.current;
    if (!el) return;
    const measure = () => setH(el.clientHeight);
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const a = Math.max(0, Math.floor(top / ROW) - 5);
  const b = Math.min(set.videos.length, Math.ceil((top + h) / ROW) + 5);
  const head = "px-2 text-[11.5px] text-faint";
  return (
    <div className="chrome grid min-h-0 grid-rows-[26px_minmax(0,1fr)]" data-tour="videos-set">
      <div className={cn("grid items-center border-b border-line", COLUMNS)} aria-hidden>
        <span className={head}>Name</span>
        <span className={head}>Path</span>
        <span className={head}>Length</span>
        <span className={head}>fps</span>
        <span className={head}>Timestamps</span>
        <span className={head}>Snout</span>
        <span className={head}>Predicted</span>
      </div>
      <div
        ref={box}
        role="list"
        aria-label="Videos in this set"
        className="relative min-h-0 overflow-x-hidden overflow-y-auto"
        onScroll={(e) => setTop(e.currentTarget.scrollTop)}
      >
        <div style={{ height: set.videos.length * ROW }} />
        {set.videos.slice(a, b).map((v, i) => {
          const on = selected.has(v.key);
          const t = timingText(v);
          return (
            <div key={v.key} role="listitem" className="absolute inset-x-0" style={{ top: (a + i) * ROW, height: ROW }}>
              <button
                type="button"
                aria-pressed={on}
                aria-label={v.stem}
                title={v.video}
                onClick={(e) => onPick(v.key, { shift: e.shiftKey, toggle: e.ctrlKey || e.metaKey })}
                onDoubleClick={() => onOpen(v)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    onOpen(v);
                  }
                }}
                className={cn(
                  "grid h-full w-full cursor-default items-center border-0 bg-transparent p-0 text-left text-text outline-offset-[-2px] hover:bg-raise/60",
                  COLUMNS,
                  on && "bg-raise hover:bg-raise",
                )}
              >
                <Name text={v.stem} keep={keepFor(set.videos, "stem")} className="px-2" />
                <Name text={v.video} keep={pathKeep(v.video)} className="px-2 text-dim" />
                <span className="mono px-2 text-dim">{v.duration === null ? "–" : formatTime(v.duration)}</span>
                <span className="mono px-2 text-dim">{t.fps}</span>
                <span className={cn("px-2", t.times === "missing" ? "text-warn" : "text-dim")}>{t.times}</span>
                <span className={cn("px-2", !v.placed ? "text-faint" : v.by === "auto" ? "text-warn" : "text-dim")}>
                  {!v.placed ? "no" : v.by === "auto" ? "auto" : "yes"}
                </span>
                <span className={cn("px-2", v.predicted ? "text-dim" : "text-faint")}>{v.predicted ? "yes" : "no"}</span>
              </button>
            </div>
          );
        })}
      </div>
    </div>
  );
}

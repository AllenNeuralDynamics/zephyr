// A Train list's videos as thumbnails or as a list (the Measure Videos step's two views),
// with what training needs at a glance: the sensor file, the crop, and Check files' result.
import { MoreHorizontal } from "lucide-react";
import { memo, useLayoutEffect, useRef, useState } from "react";
import { Name } from "@/components/Name";
import { Button } from "@/components/ui/button";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuSeparator, DropdownMenuTrigger } from "@/components/ui/dropdown-menu";
import { pathKeep } from "@/components/VideoTable";
import { trainFrameUrl } from "@/lib/api/lists";
import { formatTime, keepFor } from "@/lib/format";
import type { Mods } from "@/lib/selection";
import type { BoxSet, TrainVideoRow } from "@/lib/types";
import { cn } from "@/lib/utils";
import { gridLayout, visibleRows } from "@/screens/SetVideos";
import { clipName, type RowCheck } from "./checks";
import { SensorMark } from "./SensorMark";

const PAD = 14;
const GAP = 12;

export const CROP = {
  user: { dot: "bg-good", text: "crop", tip: "Crop placed by you" },
  auto: { dot: "bg-warn", text: "auto crop", tip: "Crop placed automatically, please check" },
  none: { dot: "bg-faint", text: "no crop", tip: "No crop yet" },
  excluded: { dot: "bg-poor", text: "excluded", tip: "Excluded: never used (Snout, X)" },
} as const;

function cropOf(v: TrainVideoRow) {
  return v.excluded ? CROP.excluded : !v.placed ? CROP.none : v.by === "auto" ? CROP.auto : CROP.user;
}

/** Check files' word for a recording: files ok, the first refusal, or not checked. */
function checkText(c: RowCheck | null): { text: string; tip: string; tone: "good" | "poor" | "faint" } {
  if (!c) return { text: "–", tip: "Not checked", tone: "faint" };
  if (!c.files.length) return { text: "files ok", tip: [c.facts, ...c.problems].filter(Boolean).join("\n") || "Files ok", tone: "good" };
  return { text: c.files[0]!, tip: c.files.join("\n"), tone: "poor" };
}

const TONE = { good: "text-good", poor: "text-poor", faint: "text-faint" } as const;

type ViewProps = {
  set: BoxSet;
  checks: Map<string, RowCheck | null>;
  selected: Set<string>;
  onPick: (key: string, mods: Mods) => void;
  onOpen: (v: TrainVideoRow) => void;
  onRemove: (v: TrainVideoRow) => void;
};

/** The list's videos as cards, only the rows on screen drawn. */
export function TrainVideoGrid({ set, checks, selected, onPick, onOpen, onRemove }: ViewProps) {
  const box = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ w: 0, h: 0 });
  const [top, setTop] = useState(0);
  const [menu, setMenu] = useState<string | null>(null);
  useLayoutEffect(() => {
    const el = box.current;
    if (!el) return;
    const measure = () => setSize({ w: el.clientWidth, h: el.clientHeight });
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const g = gridLayout(size.w, set.videos.length, set.frame[0] / Math.max(1, set.frame[1]));
  const [r0, r1] = visibleRows(g, top, size.h);
  const cards: React.ReactNode[] = [];
  if (size.w > 0) {
    for (let r = r0; r < r1; r++) {
      for (let c = 0; c < g.cols; c++) {
        const v = set.videos[r * g.cols + c];
        if (!v) break;
        cards.push(
          <Card
            key={v.key}
            set={set}
            v={v}
            check={checks.get(v.key) ?? null}
            x={PAD + c * (g.cardW + GAP)}
            y={PAD + r * g.rowH}
            w={g.cardW}
            imgH={g.imgH}
            menuOpen={menu === v.key}
            onMenu={setMenu}
            selected={selected.has(v.key)}
            onPick={onPick}
            onOpen={onOpen}
            onRemove={onRemove}
          />,
        );
      }
    }
  }
  return (
    <div
      ref={box}
      role="list"
      aria-label="Videos in this list"
      data-tour="train-list-videos"
      className="chrome relative min-h-0 overflow-x-hidden overflow-y-auto"
      onScroll={(e) => setTop(e.currentTarget.scrollTop)}
    >
      <div style={{ height: g.height }} />
      {cards}
    </div>
  );
}

type CardProps = {
  set: BoxSet;
  v: TrainVideoRow;
  check: RowCheck | null;
  x: number;
  y: number;
  w: number;
  imgH: number;
  menuOpen: boolean;
  onMenu: (key: string | null) => void;
  selected: boolean;
  onPick: (key: string, mods: Mods) => void;
  onOpen: (v: TrainVideoRow) => void;
  onRemove: (v: TrainVideoRow) => void;
};

const Card = memo(function Card({ set, v, check, x, y, w, imgH, menuOpen, onMenu, selected, onPick, onOpen, onRemove }: CardProps) {
  const crop = cropOf(v);
  const [fw, fh] = v.parts[0]?.frame ?? v.frame ?? set.frame;
  const box = v.parts[0]?.box ?? v.box;
  const missing = set.missing.includes(clipName(v.parts[0]?.video ?? v.video));
  const checked = checkText(check);
  return (
    <div
      role="listitem"
      className={cn(
        "group absolute overflow-hidden rounded-md border border-line bg-panel hover:border-faint focus-within:border-faint",
        selected && "border-accent bg-raise hover:border-accent focus-within:border-accent",
      )}
      style={{ left: x, top: y, width: w }}
      onContextMenu={(e) => {
        e.preventDefault();
        onMenu(v.key);
      }}
    >
      <button
        type="button"
        className="block w-full cursor-pointer border-0 bg-transparent p-0 text-left text-text outline-offset-[-2px]"
        title={`${v.video}\nSession ${v.group}${v.parts.length > 1 ? `\n${v.parts.length} parts` : ""}`}
        aria-label={`${v.stem}: ${v.sensor ? "sensor" : "no sensor"}, ${crop.text}`}
        aria-pressed={selected}
        onClick={(e) => onPick(v.key, { shift: e.shiftKey, toggle: e.ctrlKey || e.metaKey })}
        onDoubleClick={() => onOpen(v)}
        onKeyDown={(e) => {
          if (e.key === "Enter") {
            e.preventDefault();
            onOpen(v);
          }
        }}
      >
        <div className={cn("relative bg-stage", v.excluded && "opacity-45")} style={{ height: imgH }}>
          {missing ? (
            <span className="absolute inset-0 grid place-items-center text-[11.5px] text-faint">no frame yet</span>
          ) : (
            <img src={trainFrameUrl(set.name, v.key)} alt="" loading="lazy" draggable={false} className="absolute inset-0 h-full w-full object-fill" />
          )}
          {box && v.placed && (
            <i
              className={cn("absolute border-[1.5px]", v.by === "auto" ? "border-warn" : "border-accent")}
              style={{
                left: `${(box[0] / fw) * 100}%`,
                top: `${(box[1] / fh) * 100}%`,
                width: `${(box[2] / fw) * 100}%`,
                height: `${(box[3] / fh) * 100}%`,
              }}
            />
          )}
          {v.parts.length > 1 && (
            <span className="mono absolute bottom-1 left-1 rounded-[3px] bg-bg/75 px-1 text-[10.5px] text-dim" title={`${v.parts.length} parts`}>
              ×{v.parts.length}
            </span>
          )}
        </div>
        <div className="grid gap-[3px] px-2 py-1.5">
          <span className="flex min-w-0 items-center gap-1.5">
            <SensorMark sensor={v.sensor} />
            <Name text={v.stem} keep={keepFor(set.videos, "stem")} className="flex-1" />
          </span>
          <span className="flex min-w-0 gap-2.5 text-[11.5px] whitespace-nowrap text-dim">
            <span title={crop.tip} className="flex-none">
              <i className={cn("mr-1 inline-block h-[7px] w-[7px] rounded-full", crop.dot)} />
              {crop.text}
            </span>
            {!v.sensor && (
              <span className="flex-none text-warn" title="No breathing sensor file: it cannot teach the network">
                no sensor
              </span>
            )}
            {check && (
              <span className={cn("min-w-0 truncate", TONE[checked.tone])} title={checked.tip}>
                {checked.text}
              </span>
            )}
          </span>
        </div>
      </button>
      <DropdownMenu modal={false} open={menuOpen} onOpenChange={(o) => onMenu(o ? v.key : null)}>
        <DropdownMenuTrigger asChild>
          <Button
            size="icon"
            aria-label={`More for ${v.stem}`}
            className={cn(
              "absolute top-1.5 right-1.5 h-[24px] w-[24px] border-transparent bg-bg/70 opacity-0 group-hover:opacity-100 focus-visible:opacity-100",
              menuOpen && "opacity-100",
            )}
          >
            <MoreHorizontal size={14} />
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end">
          <DropdownMenuItem onSelect={() => onOpen(v)}>Open on Snout</DropdownMenuItem>
          <DropdownMenuSeparator />
          <DropdownMenuItem className="text-poor" onSelect={() => onRemove(v)}>
            Remove from this list…
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
    </div>
  );
});

const ROW = 26;
const COLUMNS = "grid-cols-[minmax(150px,1.3fr)_minmax(64px,0.5fr)_minmax(0,1.4fr)_52px_74px_80px_52px_minmax(80px,1fr)]";

/** The list's videos as rows: name, session, path, length, timestamps, sensor, snout, check. */
export function TrainVideoTable({ set, checks, selected, onPick, onOpen }: Omit<ViewProps, "onRemove">) {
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
    <div className="chrome grid min-h-0 grid-rows-[26px_minmax(0,1fr)]" data-tour="train-list-videos">
      <div className={cn("grid items-center border-b border-line", COLUMNS)} aria-hidden>
        <span className={head}>Name</span>
        <span className={head}>Session</span>
        <span className={head}>Path</span>
        <span className={head}>Length</span>
        <span className={head}>Timestamps</span>
        <span className={head}>Sensor</span>
        <span className={head}>Snout</span>
        <span className={head}>Check</span>
      </div>
      <div
        ref={box}
        role="list"
        aria-label="Videos in this list"
        className="relative min-h-0 overflow-x-hidden overflow-y-auto"
        onScroll={(e) => setTop(e.currentTarget.scrollTop)}
      >
        <div style={{ height: set.videos.length * ROW }} />
        {set.videos.slice(a, b).map((v, i) => {
          const on = selected.has(v.key);
          const crop = cropOf(v);
          const checked = checkText(checks.get(v.key) ?? null);
          const times = v.frame_rate !== null ? `${+v.frame_rate.toFixed(3)} fps` : v.timestamps === null ? "–" : v.timestamps ? "yes" : "missing";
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
                  v.excluded && "text-dim",
                )}
              >
                <Name text={v.stem} keep={keepFor(set.videos, "stem")} className="overflow-hidden px-2" />
                <span className="mono overflow-hidden px-2 text-dim" title={v.group}>
                  <Name text={v.group} keep={keepFor(set.videos, "group")} />
                </span>
                <Name text={v.video} keep={Math.min(28, pathKeep(v.video))} className="overflow-hidden px-2 text-dim" />
                <span className="mono px-2 text-dim">{v.duration === null ? "–" : formatTime(v.duration)}</span>
                <span className={cn("px-2", times === "missing" ? "text-warn" : "text-dim")}>{times}</span>
                <span className="overflow-hidden px-2 whitespace-nowrap">
                  <SensorMark sensor={v.sensor} label />
                </span>
                <span className={cn("truncate px-2", v.excluded ? "text-poor" : !v.placed ? "text-faint" : v.by === "auto" ? "text-warn" : "text-dim")} title={crop.tip}>
                  {v.excluded ? "excluded" : !v.placed ? "no" : v.by === "auto" ? "auto" : "yes"}
                </span>
                <span className={cn("truncate px-2", TONE[checked.tone])} title={checked.tip}>
                  {checked.text}
                </span>
              </button>
            </div>
          );
        })}
      </div>
    </div>
  );
}

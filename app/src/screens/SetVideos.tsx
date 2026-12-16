import { MoreHorizontal } from "lucide-react";
import { memo, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { AddVideosDialog } from "@/components/AddVideos";
import { confirm } from "@/components/ConfirmDialog";
import { ListEditor } from "@/components/ListEditor";
import { Name } from "@/components/Name";
import { Bar, BarTitle } from "@/components/shell/Bar";
import { Button } from "@/components/ui/button";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuSeparator, DropdownMenuTrigger } from "@/components/ui/dropdown-menu";
import { ApiError, frameUrl, getSet, removeVideo } from "@/lib/api";
import { formatCount } from "@/lib/format";
import { runJob } from "@/lib/jobs";
import { openListEditor, useListEditor } from "@/lib/listDraft";
import { openVideo } from "@/lib/measureNav";
import { refreshProject, summarise } from "@/lib/project";
import type { Job, MeasureSet, VideoRow } from "@/lib/types";
import { cn } from "@/lib/utils";
import { type Step, useApp } from "@/store";

const FOLDER_KEY = "zephyr.videos:";
/** The grid's cards: at least this wide (CSS px), this far apart, this much text under the frame. */
const CARD_MIN = 170;
const GAP = 12;
const PAD = 14;
const TEXT = 46;

/** Where a video opens: Breathing once predicted, else Snout (to place or check its crop). */
export function stepFor(v: VideoRow): Step {
  return v.predicted ? "review" : "snout";
}

/** "6 videos, 5 with a crop, 4 predicted" */
export function setLine(set: MeasureSet): string {
  const n = set.videos.length;
  const placed = set.videos.filter((v) => v.placed).length;
  const predicted = set.videos.filter((v) => v.predicted).length;
  return `${formatCount(n)} ${n === 1 ? "video" : "videos"}, ${formatCount(placed)} with a crop, ${formatCount(predicted)} predicted`;
}

export type GridLayout = { cols: number; cardW: number; imgH: number; rowH: number; rows: number; height: number };

/** The grid's columns and row height for a width, as `repeat(auto-fill, minmax(170px, 1fr))` would lay it out. */
export function gridLayout(width: number, count: number, aspect: number): GridLayout {
  const inner = Math.max(0, width - 2 * PAD);
  const cols = Math.max(1, Math.floor((inner + GAP) / (CARD_MIN + GAP)));
  const cardW = Math.max(1, (inner - (cols - 1) * GAP) / cols);
  const imgH = Math.round(cardW / aspect);
  const rowH = imgH + TEXT + GAP;
  const rows = Math.ceil(count / cols);
  return { cols, cardW, imgH, rowH, rows, height: rows ? 2 * PAD + rows * rowH - GAP : 0 };
}

/** The first and last row (exclusive) to draw for a scroll position, with a row to spare each side. */
export function visibleRows(g: GridLayout, scrollTop: number, viewH: number): [number, number] {
  const a = Math.max(0, Math.floor((scrollTop - PAD) / g.rowH) - 1);
  const b = Math.min(g.rows, Math.ceil((scrollTop + viewH - PAD) / g.rowH) + 1);
  return [a, Math.max(a, b)];
}

/** The Videos step of a set that has videos: what is in it, then on to the snout or the breathing. */
export function SetVideos({ setName }: { setName: string }) {
  const root = useApp((s) => s.project?.root ?? "");
  const [set, setSet] = useState<MeasureSet | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const [adding, setAdding] = useState(false);
  const [busy, setBusy] = useState(false);
  const alive = useRef(true);
  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
    };
  }, []);

  const editing = useListEditor((s) => s.open);
  const adopt = useCallback((s: MeasureSet) => {
    if (!alive.current) return;
    setSet(s);
    setFailed(null);
    useApp.getState().patchSet(summarise(s));
  }, []);

  const load = useCallback(() => {
    return getSet(setName)
      .then(adopt)
      .catch((e) => alive.current && setFailed(e instanceof ApiError ? e.detail : "Could not read the set"));
  }, [setName, adopt]);

  useEffect(() => {
    void load();
  }, [load]);

  useEffect(() => {
    if (!set || editing) return;
    useApp.getState().setHints([setLine(set), "Click a video to open it; right-click to remove it"]);
  }, [set, editing]);

  const remove = useCallback(
    async (v: VideoRow) => {
      const answer = await confirm({
        title: `Take ${v.stem} out of this set?`,
        detail: "Its prediction files are kept.",
        confirmLabel: "Remove",
        danger: true,
      });
      if (answer !== "confirm") return;
      try {
        adopt(await removeVideo(setName, v.key));
      } catch (e) {
        useApp.getState().setNotice(e instanceof ApiError ? e.detail : "Could not remove the video");
      }
    },
    [setName, adopt],
  );

  const onStarted = async (job: Job, folder: string) => {
    setAdding(false);
    setBusy(true);
    try {
      localStorage.setItem(FOLDER_KEY + root, folder);
    } catch {
      // The dialog then starts at the home folder next time.
    }
    try {
      const done = await runJob(job);
      if (done.state === "done") {
        await load();
        await refreshProject();
      }
    } finally {
      if (alive.current) setBusy(false);
    }
  };

  const missing = set?.videos.some((v) => !v.placed) ?? false;
  const predicted = set?.videos.some((v) => v.predicted) ?? false;
  const next: Step = missing || !predicted ? "snout" : "review";
  let start: string | undefined;
  try {
    start = localStorage.getItem(FOLDER_KEY + root) ?? undefined;
  } catch {
    start = undefined;
  }

  if (editing)
    return (
      <ListEditor
        setName={setName}
        onSaved={async () => {
          await load();
          await refreshProject();
        }}
      />
    );

  return (
    <section className="grid h-full grid-rows-[42px_minmax(0,1fr)]">
      <Bar>
        <BarTitle>Videos in this set</BarTitle>
        {set && <span className="min-w-0 truncate text-dim">{setLine(set)}</span>}
        <span className="flex-1" />
        <Button variant="ghost" onClick={openListEditor} title="The set's list of videos as text">
          Edit as text
        </Button>
        <Button disabled={!set || busy} onClick={() => setAdding(true)}>
          {busy ? "Adding videos…" : "Add videos"}
        </Button>
        <Button
          variant="primary"
          disabled={!set || !set.videos.length}
          title={next === "snout" ? "Place the snout crops and predict" : "See the breathing"}
          onClick={() => useApp.getState().go(next)}
        >
          Continue
        </Button>
      </Bar>
      {failed ? (
        <div className="chrome grid place-items-center text-poor">{failed}</div>
      ) : set ? (
        <VideoGrid set={set} onRemove={remove} />
      ) : (
        <div />
      )}
      {set && <AddVideosDialog open={adding} onOpenChange={setAdding} set={set} start={start} onStarted={onStarted} />}
    </section>
  );
}

/** The set's videos as cards, only the rows on screen drawn (a set may hold thousands). */
function VideoGrid({ set, onRemove }: { set: MeasureSet; onRemove: (v: VideoRow) => void }) {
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

  const aspect = set.frame[0] / Math.max(1, set.frame[1]);
  const g = gridLayout(size.w, set.videos.length, aspect);
  const [r0, r1] = visibleRows(g, top, size.h);
  const cards: React.ReactNode[] = [];
  if (size.w > 0) {
    for (let r = r0; r < r1; r++) {
      for (let c = 0; c < g.cols; c++) {
        const i = r * g.cols + c;
        const v = set.videos[i];
        if (!v) break;
        cards.push(
          <Card
            key={v.key}
            set={set}
            v={v}
            x={PAD + c * (g.cardW + GAP)}
            y={PAD + r * g.rowH}
            w={g.cardW}
            imgH={g.imgH}
            menuOpen={menu === v.key}
            onMenu={setMenu}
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
      aria-label="Videos in this set"
      className="chrome relative min-h-0 overflow-x-hidden overflow-y-auto"
      onScroll={(e) => setTop(e.currentTarget.scrollTop)}
    >
      <div style={{ height: g.height }} />
      {cards}
    </div>
  );
}

const CROP = {
  user: { dot: "bg-good", text: "crop", tip: "Crop placed by you" },
  auto: { dot: "bg-warn", text: "auto crop", tip: "Crop placed automatically, please check" },
  none: { dot: "bg-faint", text: "no crop", tip: "No crop yet" },
} as const;

type CardProps = {
  set: MeasureSet;
  v: VideoRow;
  x: number;
  y: number;
  w: number;
  imgH: number;
  menuOpen: boolean;
  onMenu: (key: string | null) => void;
  onRemove: (v: VideoRow) => void;
};

const Card = memo(function Card({ set, v, x, y, w, imgH, menuOpen, onMenu, onRemove }: CardProps) {
  const crop = !v.placed ? CROP.none : v.by === "auto" ? CROP.auto : CROP.user;
  const [fw, fh] = set.frame;
  const open = () => openVideo(v.key, stepFor(v));
  return (
    <div
      role="listitem"
      className="group absolute overflow-hidden rounded-md border border-line bg-panel hover:border-faint focus-within:border-faint"
      style={{ left: x, top: y, width: w }}
      onContextMenu={(e) => {
        e.preventDefault();
        onMenu(v.key);
      }}
    >
      <button
        type="button"
        className="block w-full cursor-pointer border-0 bg-transparent p-0 text-left text-text outline-offset-[-2px]"
        title={v.video}
        aria-label={`${v.stem}: ${crop.text}, ${v.predicted ? "predicted" : "not predicted"}`}
        onClick={open}
      >
        <div className="relative bg-stage" style={{ height: imgH }}>
          <img
            src={frameUrl(set.name, v.key)}
            alt=""
            loading="lazy"
            draggable={false}
            className="absolute inset-0 h-full w-full object-fill"
          />
          {v.box && (
            <i
              className="absolute border-[1.5px] border-accent"
              style={{
                left: `${(v.box[0] / fw) * 100}%`,
                top: `${(v.box[1] / fh) * 100}%`,
                width: `${(v.box[2] / fw) * 100}%`,
                height: `${(v.box[3] / fh) * 100}%`,
              }}
            />
          )}
        </div>
        <div className="grid gap-[3px] px-2 py-1.5">
          <Name text={v.stem} keep={14} />
          <span className="flex gap-2.5 text-[11.5px] whitespace-nowrap text-dim">
            <span title={crop.tip}>
              <i className={cn("mr-1 inline-block h-[7px] w-[7px] rounded-full", crop.dot)} />
              {crop.text}
            </span>
            <span>
              <i className={cn("mr-1 inline-block h-[7px] w-[7px] rounded-full", v.predicted ? "bg-good" : "bg-faint")} />
              {v.predicted ? "predicted" : "not predicted"}
            </span>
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
          <DropdownMenuItem onSelect={open}>{v.predicted ? "Open in Breathing" : "Open on Snout"}</DropdownMenuItem>
          <DropdownMenuSeparator />
          <DropdownMenuItem className="text-poor" onSelect={() => onRemove(v)}>
            Remove from this set…
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
    </div>
  );
});

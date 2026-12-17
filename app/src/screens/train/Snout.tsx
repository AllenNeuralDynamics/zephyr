// The Train path's Snout step (app/PLAN.md, "The screens"): the Measure Snout screen on
// a list made without a network, so its crop size and frame are free, with per-recording
// tools (exclude, copy previous, parts and their own crop, input scale). Every change is saved to the list at once.
import { Copy, Crosshair, Ban } from "lucide-react";
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { agreeToChange, type Change } from "@/components/train-lists/askFirst";
import { centreBox, partOf, placed as placedRow, withRow } from "@/components/train-lists/boxes";
import { CropSize, FrameMenu, nativeText } from "@/components/train-lists/CropControls";
import { SensorMark } from "@/components/train-lists/SensorMark";
import { TrainVideoSettings } from "@/components/train-lists/TrainVideoSettings";
import { refreshSoon, useBoxSet } from "@/components/train-lists/useBoxSet";
import { clipName } from "@/components/train-lists/checks";
import { Bar, BarTitle } from "@/components/shell/Bar";
import { SidePanel } from "@/components/shell/SidePanel";
import { Button } from "@/components/ui/button";
import { Tooltip } from "@/components/ui/tooltip";
import { ApiError } from "@/lib/api";
import {
  autoTrainBoxes,
  copyPrevious,
  excludeVideo,
  ownCrop,
  placeTrainBox,
  prepareFrames,
  removeTrainBox,
  setBoxSize,
  setTarget,
  trainFrameUrl,
} from "@/lib/api/lists";
import { runJob } from "@/lib/jobs";
import type { BoxSet, TrainVideoRow } from "@/lib/types";
import { cn, isTyping } from "@/lib/utils";
import { useApp } from "@/store";
import { currentList, useLists } from "@/stores/lists";

type Wish = { cx: number; cy: number; part: number };

function stateOf(v: TrainVideoRow): "excluded" | "auto" | "placed" | "todo" {
  return v.excluded ? "excluded" : v.by === "auto" ? "auto" : v.placed ? "placed" : "todo";
}
const TITLE = { excluded: "Excluded: never used", auto: "Placed automatically, please check", placed: "Placed by you", todo: "To place" } as const;
const DOT = { excluded: "bg-poor", auto: "bg-warn", placed: "bg-good", todo: "bg-faint" } as const;

export function Snout() {
  const listName = useLists((s) => s.listName);
  const list = useApp((s) => currentList(s.project, listName));
  if (!list) {
    return (
      <section className="grid h-full grid-rows-[42px_minmax(0,1fr)]">
        <Bar>
          <BarTitle>Click the snout</BarTitle>
        </Bar>
        <div className="chrome grid place-items-center content-center gap-3 text-dim">
          <span>No clip list yet</span>
          <Button onClick={() => useApp.getState().go("train-videos")}>Make a list</Button>
        </div>
      </section>
    );
  }
  return <ListSnout key={list.name} name={list.name} listPath={list.path} />;
}

function ListSnout({ name, listPath }: { name: string; listPath: string }) {
  const { set, failed, reload, adopt } = useBoxSet(name);
  const [index, setIndex] = useState(0);
  const [part, setPart] = useState(0);
  const [busy, setBusy] = useState<null | "auto" | "prepare" | "change">(null);
  const [panel, setPanel] = useState(false);
  const [stage, setStage] = useState({ w: 0, h: 0 });
  const [local, setLocal] = useState<BoxSet | null>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const stripRef = useRef<HTMLDivElement>(null);
  const alive = useRef(true);
  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
    };
  }, []);

  // What is drawn: the server's set, with clicks not yet confirmed laid over it.
  const shown = local ?? set;
  const wishes = useRef(new Map<string, Wish>());
  const scheduled = useRef(new Set<string>());
  const chain = useRef<Promise<void>>(Promise.resolve());

  const take = useCallback(
    (next: BoxSet) => {
      adopt(next);
      if (!wishes.current.size) setLocal(null);
      refreshSoon();
    },
    [adopt],
  );

  /** Run a change after the ones before it (answers never arrive out of order). */
  const serial = useCallback(
    (fn: () => Promise<BoxSet | null>, fallback = "Could not save the crop") => {
      const run = chain.current.then(async () => {
        try {
          const next = await fn();
          if (next && alive.current) take(next);
        } catch (e) {
          useApp.getState().setNotice(e instanceof ApiError ? e.detail : fallback);
          wishes.current.clear();
          if (alive.current) {
            setLocal(null);
            await reload();
          }
        }
      });
      chain.current = run;
      return run;
    },
    [take, reload],
  );

  // Open on the recording asked for (from Videos), else the first to place.
  const opened = useRef(false);
  useEffect(() => {
    if (!set || opened.current) return;
    opened.current = true;
    const focus = useLists.getState().focus;
    useLists.setState({ focus: null });
    const asked = focus ? set.videos.findIndex((v) => v.key === focus) : -1;
    const first = set.videos.findIndex((v) => !v.placed && !v.excluded);
    setIndex(asked >= 0 ? asked : first < 0 ? 0 : first);
  }, [set]);

  const total = shown?.videos.length ?? 0;
  const row = shown?.videos[Math.min(index, Math.max(0, total - 1))] ?? null;
  const p = shown && row ? partOf(shown, row, part) : null;
  useEffect(() => setPart(0), [row?.key]);

  useEffect(() => {
    if (!shown) return;
    const excluded = shown.videos.filter((v) => v.excluded).length;
    const at = p?.box && row?.placed ? `, at ${p.box[0]}, ${p.box[1]}` : "";
    useApp
      .getState()
      .setHints([
        `${shown.placed} of ${shown.total} placed${excluded ? `, ${excluded} excluded` : ""}`,
        `crop ${nativeText(shown)}${at}`,
        "Click to place, arrows nudge, [ ] size, N/P video, 1-3 part, O own, C copy, R remove, X exclude, A auto",
      ]);
  }, [shown, p?.box, row?.placed]);

  useLayoutEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const measure = () => setStage({ w: el.clientWidth, h: el.clientHeight });
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [failed, set === null]);

  useEffect(() => {
    stripRef.current?.querySelector(`[data-index="${index}"]`)?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [index]);

  // ---- changes ----

  const placeAt = (cx: number, cy: number) => {
    if (!shown || !row || !p) return;
    const box = centreBox(cx, cy, shown.box_size, p.frame);
    const wish = { cx: box[0] + box[2] / 2, cy: box[1] + box[3] / 2, part };
    const next = withRow(shown, placedRow(shown, row, part, wish.cx, wish.cy));
    setLocal({ ...next, placed: next.videos.filter((v) => v.placed && !v.excluded).length, total: next.videos.filter((v) => !v.excluded).length });
    wishes.current.set(row.key, wish);
    if (scheduled.current.has(row.key)) return;
    scheduled.current.add(row.key);
    const key = row.key;
    void serial(async () => {
      scheduled.current.delete(key);
      const w = wishes.current.get(key);
      if (!w) return null;
      wishes.current.delete(key);
      return placeTrainBox(name, key, w.cx, w.cy, w.part);
    });
  };

  const nudge = (dx: number, dy: number) => {
    if (!p?.box || !row || row.excluded) return;
    const [x, y, w, h] = p.box;
    placeAt(x + w / 2 + dx, y + h / 2 + dy);
  };

  const act = (fn: () => Promise<BoxSet>, fallback?: string) => void serial(fn, fallback);
  const remove = () => row && (row.placed || p?.own) && act(() => removeTrainBox(name, row.key, part), "Could not remove the crop");
  const exclude = () => row && act(() => excludeVideo(name, row.key, !row.excluded), "Could not exclude the recording");
  const copy = () => row && index > 0 && act(() => copyPrevious(name, row.key), "Could not copy the previous crop");
  const own = () => row && p && row.parts.length > 1 && act(() => ownCrop(name, row.key, !p.own, part), "Could not change the crop");

  const change = async (c: Change, fn: () => Promise<BoxSet>) => {
    if (!shown || busy) return;
    if (!(await agreeToChange(shown, c, listPath))) return;
    setBusy("change");
    await serial(fn, c.kind === "size" ? "Could not resize the crops" : "Could not change the frame");
    if (alive.current) setBusy(null);
  };
  const step = (delta: number) => {
    if (!shown) return;
    const box = Math.min(Math.max(shown.box_size + delta, shown.min_box), Math.min(...shown.frame));
    if (box === shown.box_size) return;
    void change({ kind: "size", box }, () => setBoxSize(name, { delta }));
  };
  const toSize = (size: [number, number]) => void change({ kind: "frame", frame: size }, () => setTarget(name, { size }));
  const toDivisor = (divisor: number) => {
    const d = shown?.divisors.find((x) => x.divisor === divisor);
    const frame = d?.size ?? [Math.floor(shown!.native[0] / divisor), Math.floor(shown!.native[1] / divisor)];
    void change({ kind: "frame", frame: frame as [number, number] }, () => setTarget(name, { divisor }));
  };

  const byHand = !!shown?.videos.some((v) => v.placed && v.by === "user");
  const canAuto = !!shown && byHand && shown.placed < shown.total;
  const auto = async () => {
    if (!canAuto || busy) return;
    setBusy("auto");
    await serial(() => autoTrainBoxes(name), "Could not place the rest");
    if (alive.current) setBusy(null);
  };

  const prepare = async () => {
    setBusy("prepare");
    try {
      const job = await runJob((await prepareFrames(name)).job);
      if (job.state === "done") await reload();
    } catch (e) {
      useApp.getState().setNotice(e instanceof ApiError ? e.detail : "Could not read the frames");
    } finally {
      if (alive.current) setBusy(null);
    }
  };

  const go = (i: number) => setIndex(Math.max(0, Math.min(total - 1, i)));

  // Keys: arrows nudge (Shift: 10), [ ] size, N/P, 1-3 part,
  // O own crop, C copy previous, R remove (re-centre), X exclude, A auto.
  const keys = useRef<(e: KeyboardEvent) => void>(() => undefined);
  keys.current = (e: KeyboardEvent) => {
    if (e.ctrlKey || e.metaKey || e.altKey || isTyping(e) || !shown || !row) return;
    if (document.querySelector("[role=dialog]")) return;
    const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
    const by = e.shiftKey ? 10 : 1;
    if (k === "ArrowLeft") nudge(-by, 0);
    else if (k === "ArrowRight") nudge(by, 0);
    else if (k === "ArrowUp") nudge(0, -by);
    else if (k === "ArrowDown") nudge(0, by);
    else if (k === "n") go(index + 1);
    else if (k === "p") go(index - 1);
    else if (k === "[") step(-shown.step);
    else if (k === "]") step(shown.step);
    else if (k === "1" || k === "2" || k === "3") {
      const i = Number(k) - 1;
      if (i < row.parts.length) setPart(i);
    } else if (k === "o") own();
    else if (k === "c") copy();
    else if (k === "r") remove();
    else if (k === "x") exclude();
    else if (k === "a") void auto();
    else return;
    e.preventDefault();
  };
  useEffect(() => {
    const on = (e: KeyboardEvent) => keys.current(e);
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, []);

  if (failed) {
    return (
      <section className="grid h-full grid-rows-[42px_minmax(0,1fr)]">
        <Bar>
          <BarTitle>Click the snout</BarTitle>
        </Bar>
        <div className="chrome grid place-items-center content-center gap-3 p-6 text-center">
          {failed.reason === "not_prepared" ? (
            <>
              <span className="text-dim">The videos' frames are not read yet</span>
              <Button variant="primary" disabled={!!busy} onClick={() => void prepare()}>
                {busy === "prepare" ? "Reading frames…" : "Read the frames"}
              </Button>
            </>
          ) : (
            <>
              <pre className="mono m-0 max-w-[640px] text-[11.5px] whitespace-pre-wrap text-poor">{failed.detail}</pre>
              <Button onClick={() => useApp.getState().go("train-videos")}>Back to the videos</Button>
            </>
          )}
        </div>
      </section>
    );
  }

  const [W, H] = p?.frame ?? shown?.frame ?? [4, 3];
  const scale = Math.max(0, Math.min((stage.w - 20) / W, (stage.h - 20) / H));
  const thumbW = shown ? Math.round((42 * shown.frame[0]) / shown.frame[1]) : 56;
  const missing = shown?.missing.length ?? 0;
  const partMissing = !!row && !!shown && shown.missing.includes(clipName(row.parts[part]?.video ?? row.video));
  const done = !!shown && shown.total > 0 && shown.placed >= shown.total;
  const sensed = useApp.getState().project?.lists.find((l) => l.name === name)?.sensed ?? 0;

  const primary = done ? (
    <Button variant="primary" onClick={() => useApp.getState().go(sensed > 0 ? "labels" : "split")} title={sensed > 0 ? "Label the breathing" : "Split the sessions"}>
      Continue
    </Button>
  ) : (
    <Button variant="primary" disabled={!canAuto || !!busy} onClick={() => void auto()} title="Place the rest where the crops you placed match their frame (A)">
      {busy === "auto" ? "Placing…" : "Place the rest for me"}
    </Button>
  );

  const tool = "h-[24px] gap-1 px-2 text-[11.5px]";
  return (
    <section className="grid h-full grid-rows-[42px_32px_minmax(0,1fr)_62px]">
      <Bar>
        <BarTitle>Click the snout</BarTitle>
        <span className="min-w-0 truncate text-dim" title={row?.video}>
          {row?.label}
        </span>
        {row?.by === "auto" && !row.excluded && (
          // Shrinks first, so the controls on the right stay in the bar beside Settings' panel.
          <span className="min-w-0 truncate text-[11.5px] text-warn" title="Placed automatically">
            Placed automatically
          </span>
        )}
        <span className="flex-1" />
        {missing > 0 && (
          <Button size="sm" disabled={!!busy} onClick={() => void prepare()} title="Cache one frame of each video without one (annotate --prepare)">
            {busy === "prepare" ? "Reading…" : `Read ${missing} ${missing === 1 ? "frame" : "frames"}`}
          </Button>
        )}
        {shown && (
          <span className="flex items-center gap-2.5" data-tour="train-snout-size">
            <CropSize set={shown} disabled={busy === "change"} onStep={step} />
            <FrameMenu set={shown} disabled={busy === "change"} onSize={toSize} onDivisor={toDivisor} />
          </span>
        )}
        <Button variant="ghost" aria-pressed={panel} disabled={!row} title="The video's input scale and frame rate" onClick={() => setPanel((o) => !o)}>
          Settings
        </Button>
        <Tooltip content={!done && shown && !byHand ? "Place one by hand first" : null} side="bottom">
          <span tabIndex={!done && shown && !byHand ? 0 : undefined} data-tour="train-snout-primary">
            {primary}
          </span>
        </Tooltip>
      </Bar>

      <div className="chrome flex min-w-0 items-center gap-2 border-b border-line px-3 text-[11.5px]" data-tour="train-snout-tools">
        {row && (
          <>
            <SensorMark sensor={row.sensor} label />
            <span className="mono min-w-0 truncate text-faint" title={`Session ${row.group}`}>
              {row.group}
            </span>
            {row.parts.length > 1 && (
              <div role="radiogroup" aria-label="Part" className="flex items-center gap-1">
                <span className="text-dim">Part</span>
                {row.parts.map((x, i) => (
                  <Button
                    key={x.video}
                    size="sm"
                    role="radio"
                    aria-checked={part === i}
                    aria-pressed={part === i}
                    className="h-[22px] min-w-[22px] px-1.5"
                    title={`${x.stem}${x.own ? " (own crop)" : ""} (${i + 1})`}
                    onClick={() => setPart(i)}
                  >
                    {i + 1}
                    {x.own && <i className="h-[5px] w-[5px] rounded-full bg-accent" />}
                  </Button>
                ))}
                <Button
                  size="sm"
                  variant="ghost"
                  className={tool}
                  aria-pressed={!!p?.own}
                  disabled={row.excluded}
                  title="This part's own crop, apart from the recording's (O)"
                  onClick={own}
                >
                  Own crop
                </Button>
              </div>
            )}
            <span className="flex-1" />
            <Button size="sm" variant="ghost" className={tool} disabled={index === 0} title="The previous recording's crop here (C)" onClick={copy}>
              <Copy size={12} /> Copy previous
            </Button>
            <Button size="sm" variant="ghost" className={tool} disabled={!row.placed && !p?.own} title="Remove this crop: back to the centre, not placed (R)" onClick={remove}>
              <Crosshair size={12} /> Remove crop
            </Button>
            <Button
              size="sm"
              variant="ghost"
              className={cn(tool, row.excluded && "text-poor hover:text-poor")}
              aria-pressed={row.excluded}
              title={row.excluded ? "Use this recording again (X)" : "Never use this recording: its crop is removed (X)"}
              onClick={exclude}
            >
              <Ban size={12} /> {row.excluded ? "Excluded" : "Exclude"}
            </Button>
          </>
        )}
      </div>

      <div ref={stageRef} data-tour="train-snout-frame" className="relative grid min-h-0 place-items-center overflow-hidden bg-stage">
        {shown && row && p && (
          <div
            role="img"
            aria-label={`Frame of ${p.stem}: click the snout`}
            className="relative cursor-crosshair overflow-hidden rounded-[4px] bg-raise"
            style={{ width: W * scale, height: H * scale }}
            onClick={(e) => {
              const r = e.currentTarget.getBoundingClientRect();
              if (r.width <= 0 || r.height <= 0) return;
              placeAt(((e.clientX - r.left) / r.width) * W, ((e.clientY - r.top) / r.height) * H);
            }}
          >
            {partMissing ? (
              <span className="absolute inset-0 grid place-items-center text-faint">No cached frame</span>
            ) : (
              <img
                key={`${row.key}:${part}`}
                src={trainFrameUrl(shown.name, row.key, part || undefined)}
                alt=""
                draggable={false}
                className={cn("pointer-events-none block h-full w-full select-none", row.excluded && "opacity-40")}
              />
            )}
            {p.box && !row.excluded && (row.placed || p.own) && (
              <div
                data-testid="crop"
                className={cn(
                  "pointer-events-none absolute border-2",
                  !row.placed ? "border-faint" : row.by === "auto" ? "border-warn" : "border-accent",
                  p.own && "border-dashed",
                )}
                style={{
                  left: `${(p.box[0] / W) * 100}%`,
                  top: `${(p.box[1] / H) * 100}%`,
                  width: `${(p.box[2] / W) * 100}%`,
                  height: `${(p.box[3] / H) * 100}%`,
                  boxShadow: "0 0 0 4000px rgba(0,0,0,.35)",
                }}
              >
                <i className="absolute top-1/2 left-1/2 h-[12px] w-[1.5px] -translate-x-1/2 -translate-y-1/2 bg-current opacity-80" />
                <i className="absolute top-1/2 left-1/2 h-[1.5px] w-[12px] -translate-x-1/2 -translate-y-1/2 bg-current opacity-80" />
              </div>
            )}
            {row.excluded && (
              <span className="pointer-events-none absolute inset-x-0 top-1/2 -translate-y-1/2 text-center text-poor">Excluded: never used</span>
            )}
          </div>
        )}
      </div>

      <div
        ref={stripRef}
        role="listbox"
        aria-label="Videos"
        data-tour="train-snout-strip"
        className="chrome flex min-w-0 items-center gap-2 overflow-x-auto overflow-y-hidden border-t border-line px-3 [scrollbar-width:thin]"
      >
        {shown?.videos.map((v, i) => {
          const s = stateOf(v);
          return (
            <button
              key={v.key}
              type="button"
              role="option"
              aria-selected={i === index}
              aria-label={`${v.label}: ${TITLE[s]}`}
              title={`${v.label}: ${TITLE[s]}${v.sensor ? "" : " (no sensor)"}`}
              data-index={i}
              data-state={s}
              onClick={() => setIndex(i)}
              className={cn(
                "relative h-[42px] flex-none overflow-hidden rounded-[4px] border-2 border-transparent bg-raise p-0",
                i === index && "border-accent",
              )}
              style={{ width: thumbW }}
            >
              <img
                src={trainFrameUrl(shown.name, v.key)}
                alt=""
                loading="lazy"
                draggable={false}
                className={cn("block h-full w-full", v.excluded && "opacity-35")}
              />
              <i className={cn("absolute top-[3px] right-[3px] h-2 w-2 rounded-full border-[1.5px] border-bg", DOT[s])} />
            </button>
          );
        })}
      </div>

      {shown && row && (
        <SidePanel open={panel}>
          <TrainVideoSettings set={shown} row={row} part={part} onChanged={take} />
        </SidePanel>
      )}
    </section>
  );
}

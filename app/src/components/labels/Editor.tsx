// The Editor tab, with everything visible. Left: the
// videos, the Events / Spans tabs, the marks and previous / next. Centre: the five counts,
// the controls row, the traces and the overview. Right: the three distributions, the band
// reset, the detector and its parameters.
import { useEffect, useMemo, useRef, useState } from "react";
import { centreOn, TraceModel } from "@/lib/trace";
import type { Labels, LabelTrace } from "@/lib/types";
import { blurField, cn, leaveField } from "@/lib/utils";
import {
  addSpanHere,
  applyLive,
  applyToClip,
  currentVideo,
  type LimitName,
  mark,
  moveSpan,
  openVideo,
  pointer,
  removeSpanAt,
  removeSpanRows,
  resetBand,
  review,
  setBand,
  step,
  useLabels,
} from "@/stores/labels";
import { SeekBar } from "../SeekBar";
import { Button } from "../ui/button";
import { WindowSize } from "../WindowSize";
import { type Card, cardDetector, DetectorCard, field } from "./DetectorCard";
import { Distributions } from "./Distributions";
import { Checks, EventTable, shownEvents } from "./EventTable";
import { COLOURS, LabelTracks } from "./LabelTracks";
import { MARKER_MAX_WINDOW_S, SELECTIONS, selectionLabel, walkOrder } from "./logic";
import { SpanTable } from "./SpanTable";
import { VideoList } from "./VideoList";
import { alpha, THEME } from "@/lib/theme";

/** Where each video opens: the last window's length when markers show at it, else 10 s. */
const lastSpan = { s: 10 };

function useVideoModel(overview: LabelTrace | null, key: string | null) {
  const duration = overview && overview.key === key ? overview.duration : null;
  return useMemo(() => {
    if (duration === null) return null;
    const span = lastSpan.s <= MARKER_MAX_WINDOW_S ? lastSpan.s : 10;
    const m = new TraceModel(duration, [], span);
    m.subscribe((c) => c === "view" && (lastSpan.s = m.view.t1 - m.view.t0));
    return m;
  }, [duration, key]);
}

function Tile({ label, value, sub, bad }: { label: string; value: string; sub: string; bad?: boolean }) {
  return (
    <div className="min-w-0 overflow-hidden rounded-[4px] border border-line bg-panel px-2 py-[3px]" title={`${label}: ${value} (${sub})`}>
      <div className="truncate text-[10.5px] text-faint">{label}</div>
      <div className={cn("mono truncate text-[15px] leading-[19px] font-medium", bad ? "text-poor" : "text-text")}>{value}</div>
      <div className="truncate text-[10px] text-faint">{sub}</div>
    </div>
  );
}

function Counts() {
  const a = useLabels((s) => s.analysis);
  const band = useLabels((s) => s.band);
  const c = a?.counts;
  const n = (v: number | undefined) => (v === undefined ? "–" : String(v));
  return (
    <div className="grid grid-cols-5 gap-1.5 border-b border-line px-2 py-1.5">
      <Tile label="inhales" value={n(c?.inhales)} sub={c ? `${c.exhales} exhales` : ""} />
      <Tile label="mean rate" value={c?.mean_rate == null ? "–" : `${c.mean_rate.toFixed(2)} Hz`} sub={c ? `${c.breaths} breaths` : ""} />
      <Tile label="out of band" value={n(c?.outside)} sub={`outside ${+band[0].toFixed(1)}-${+band[1].toFixed(1)} Hz`} bad={!!c?.outside} />
      <Tile label="inhale > inhale" value={n(c?.ii_breaks)} sub="without an exhale" bad={!!c?.ii_breaks} />
      <Tile label="exhale > exhale" value={n(c?.ee_breaks)} sub="without an inhale" bad={!!c?.ee_breaks} />
    </div>
  );
}

/** One y limit: applied on Enter or leaving the field (empty follows the data). */
function Limit({ name, side }: { name: LimitName; side: 0 | 1 }) {
  const value = useLabels((s) => s.limits[name][side]);
  const [text, setText] = useState(value);
  const reverting = useRef(false);
  useEffect(() => setText(value), [value]);
  const bad = text.trim() !== "" && !Number.isFinite(Number(text));
  const commit = () => {
    if (bad) return setText(value);
    useLabels.setState((s) => {
      const pair: [string, string] = [...s.limits[name]];
      pair[side] = text.trim();
      return { limits: { ...s.limits, [name]: pair } };
    });
  };
  return (
    <input
      aria-label={`${name} ${side ? "max" : "min"}`}
      aria-invalid={bad}
      placeholder={side ? "max" : "min"}
      inputMode="decimal"
      spellCheck={false}
      className={cn(field, "w-[38px] flex-none px-1 placeholder:text-faint/80")}
      value={text}
      onChange={(e) => setText(e.target.value)}
      onBlur={() => {
        if (reverting.current) reverting.current = false;
        else commit();
      }}
      // Enter leaves the field and its blur commits; Escape puts the value back first.
      onKeyDown={(e) =>
        leaveField(e, {
          revert: () => {
            reverting.current = true;
            setText(value);
          },
        })
      }
    />
  );
}

function Controls({ model }: { model: TraceModel | null }) {
  const video = useLabels((s) => currentVideo(s));
  return (
    <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-1 border-b border-line px-2 py-1 text-[11.5px] text-dim">
      <label className="flex items-center gap-1.5">
        This video
        <select
          aria-label="This video's mark"
          title="Exclude: never used once saved. Include: a note only. Neither changes the video's spans or detector (Ctrl+E cycles)"
          className={cn(field, "w-[78px] cursor-pointer px-1 text-left")}
          value={selectionLabel(video?.selection ?? null)}
          disabled={!video}
          onChange={(e) => video && void mark([video.key], SELECTIONS.find((s) => selectionLabel(s) === e.target.value) ?? null)}
          onKeyDown={(e) => leaveField(e)}
        >
          {SELECTIONS.map((s) => (
            <option key={String(s)} value={selectionLabel(s)}>
              {selectionLabel(s)}
            </option>
          ))}
        </select>
      </label>
      <span className="flex items-center gap-1.5">
        Window (s)
        {model ? <WindowSize model={model} /> : <span className="h-[24px] w-[96px]" />}
      </span>
      <span className="flex flex-wrap items-center gap-x-1 gap-y-1" title="The y range of each track: empty follows the data in view">
        <span className="text-faint">y</span>
        {(["raw", "proc", "rate", "amp"] as const).map((n) => (
          <span key={n} className="flex items-center gap-[3px] pl-1">
            <span className={n === "amp" ? "text-[#B79CFF]" : undefined}>{n}</span>
            <Limit name={n} side={0} />
            <Limit name={n} side={1} />
          </span>
        ))}
      </span>
    </div>
  );
}

function Overview({ model, overview }: { model: TraceModel; overview: LabelTrace }) {
  const spans = useLabels((s) => s.analysis?.spans);
  const env = overview.proc;
  const paint = useMemo(
    () => (g: CanvasRenderingContext2D, w: number, h: number, d: number) => {
      for (const kind of ["exclude", "include"] as const)
        for (const [a, b] of spans?.[kind] ?? []) {
          g.fillStyle = kind === "exclude" ? alpha(THEME.warn, 0.28) : alpha(THEME.good, 0.22);
          g.fillRect((a / d) * w, 3, Math.max(1.5, ((b - a) / d) * w), h - 6);
        }
      g.fillStyle = COLOURS.poor;
      for (const t of overview.flagged.t) g.fillRect((t / d) * w - 1, h - 7, 2.5, 2.5);
    },
    [spans, overview],
  );
  return <SeekBar model={model} overview={env} windows={null} paint={paint} />;
}

function Left({ labels, model }: { labels: Labels; model: TraceModel | null }) {
  const videoKey = useLabels((s) => s.videoKey);
  const sorted = useLabels((s) => s.sorted);
  const listTab = useLabels((s) => s.listTab);
  const filters = useLabels((s) => s.filters);
  const analysis = useLabels((s) => s.analysis);
  const video = labels.videos.find((v) => v.key === videoKey) ?? null;
  const events = useMemo(() => shownEvents(analysis?.events, filters), [analysis, filters]);
  const spanCount = (analysis?.spans.exclude.length ?? 0) + (analysis?.spans.include.length ?? 0);
  const look = (t: number) => {
    if (!model) return;
    model.setView(centreOn(t, model.view.t1 - model.view.t0, model.duration));
    model.setPlayhead(t);
  };
  const tab = (id: "events" | "spans", label: string) => (
    <button
      type="button"
      role="tab"
      aria-selected={listTab === id}
      className={cn(
        "-mb-px rounded-t-[4px] border border-transparent px-2.5 py-[3px] text-[11.5px] text-dim hover:text-text",
        listTab === id && "border-line border-b-panel bg-panel text-text",
      )}
      onClick={() => useLabels.setState({ listTab: id })}
    >
      {label}
    </button>
  );
  return (
    <div className="chrome grid min-h-0 grid-rows-[minmax(72px,26%)_auto_minmax(0,1fr)_auto] border-r border-line">
      <VideoList videos={labels.videos} order={walkOrder(labels.videos, sorted)} current={videoKey} onOpen={(k) => void openVideo(k)} />
      <div role="tablist" aria-label="Events and spans" data-tour="labels-spans" className="flex gap-0.5 border-b border-line px-2 pt-1.5">
        {tab("events", "Events")}
        {tab("spans", spanCount ? `Spans (${spanCount})` : "Spans")}
      </div>
      <div className="grid min-h-0 bg-panel">
        {listTab === "events" ? (
          <div className="grid min-h-0 grid-rows-[auto_minmax(0,1fr)]">
            <Checks filters={filters} onFilters={(f) => useLabels.setState({ filters: f })} />
            <EventTable events={events} onPick={look} />
          </div>
        ) : (
          <SpanTable
            spans={analysis?.spans}
            onLook={look}
            onMove={(kind, i, a, b) => void moveSpan(kind, i, a, b)}
            onDelete={(rows) => void removeSpanRows(rows)}
            onAdd={(kind) => model && addSpanHere(kind, model.view)}
          />
        )}
      </div>
      <div className="grid gap-1 border-t border-line px-2 py-1.5">
        <div className="grid grid-cols-4 gap-1" role="group" aria-label="This video" data-tour="labels-mark">
          {SELECTIONS.map((s) => (
            <Button
              key={String(s)}
              size="sm"
              className="px-1 capitalize"
              aria-pressed={video?.selection === s}
              disabled={!video}
              onClick={() => video && void mark([video.key], s)}
            >
              {selectionLabel(s)}
            </Button>
          ))}
          <Button
            size="sm"
            className="px-1"
            variant={video?.reviewed ? "primary" : "default"}
            aria-pressed={!!video?.reviewed}
            title="A person confirmed this video's mark (Ctrl+R)"
            disabled={!video}
            onClick={() => video && void review([video.key], !video.reviewed)}
          >
            Reviewed
          </Button>
        </div>
        <div className="grid grid-cols-2 gap-1">
          <Button size="sm" aria-label="Previous video" title="Previous video (P)" onClick={() => step(-1)}>
            ‹ Previous
          </Button>
          <Button size="sm" aria-label="Next video" title="Next video (N)" onClick={() => step(1)}>
            Next ›
          </Button>
        </div>
      </div>
    </div>
  );
}

function Right({ labels }: { labels: Labels }) {
  const analysis = useLabels((s) => s.analysis);
  const band = useLabels((s) => s.band);
  const card = useLabels((s) => s.card);
  const detector = cardDetector(labels.detectors, card);
  const same = (d: typeof detector) =>
    !!d && !!analysis && d.method === analysis.detector.method && Object.entries(d.params).every(([k, v]) => analysis.detector.params[k] === v);
  const onCard = (c: Card) => {
    useLabels.setState({ card: c });
    const d = cardDetector(labels.detectors, c);
    if (d && !same(d)) applyLive(d);
  };
  return (
    <div className="chrome grid min-h-0 grid-rows-[minmax(0,1fr)_minmax(0,1fr)_minmax(0,1fr)_auto_auto] border-l border-line">
      <Distributions analysis={analysis} band={band} onBand={(lo, hi, done) => setBand(lo, hi, { now: done })} />
      <div className="border-b border-line px-2 py-1.5">
        <Button size="sm" className="w-full" title="The rate band back to 2-15 Hz" onClick={resetBand}>
          Reset band to 2-15 Hz
        </Button>
      </div>
      <div className="px-2 pt-1.5 pb-2" data-tour="labels-detector" title="A parameter changed runs the detector on this video at once">
        <DetectorCard schemas={labels.detectors} card={card} onCard={onCard} onEnter={() => detector && applyToClip(detector)}>
          <Button
            variant="primary"
            size="sm"
            disabled={!detector}
            title="Run this detector on this video (Ctrl+Enter); a parameter changed runs it by itself"
            onClick={() => detector && applyToClip(detector)}
          >
            Apply to this clip
          </Button>
        </DetectorCard>
        <div className="mt-1 h-[14px] truncate text-[10.5px] text-faint">
          {analysis ? (analysis.detector.custom ? "its own detector" : "the list's detector") : ""}
          {analysis?.took_ms !== undefined ? ` · ran in ${Math.round(analysis.took_ms)} ms` : ""}
        </div>
      </div>
    </div>
  );
}

export function Editor({ labels }: { labels: Labels }) {
  const videoKey = useLabels((s) => s.videoKey);
  const overview = useLabels((s) => s.overview);
  const analysis = useLabels((s) => s.analysis);
  const band = useLabels((s) => s.band);
  const limits = useLabels((s) => s.limits);
  const pending = useLabels((s) => s.pending);
  const rev = useLabels((s) => s.rev);
  const name = useLabels((s) => s.name);
  const model = useVideoModel(overview, videoKey);
  const spans = analysis?.spans ?? overview?.spans ?? { exclude: [], include: [] };
  useEffect(() => {
    editorModel.current = model;
    return () => {
      editorModel.current = null;
    };
  }, [model]);
  return (
    <div className="grid h-full min-h-0 grid-cols-[clamp(214px,17vw,300px)_minmax(0,1fr)_clamp(212px,16vw,290px)]">
      <Left labels={labels} model={model} />
      <div className="grid min-h-0 min-w-0 grid-rows-[auto_auto_minmax(0,1fr)_36px]">
        <Counts />
        <Controls model={model} />
        <div className="relative min-h-0 min-w-0" data-tour="labels-tracks" data-testid="labels-tracks" onPointerDownCapture={blurField}>
          {model && overview && name && videoKey ? (
            <LabelTracks
              key={videoKey}
              model={model}
              list={name}
              videoKey={videoKey}
              overview={overview}
              rev={rev}
              band={band}
              spans={spans}
              limits={limits}
              pending={pending}
              onMoveSpan={(kind, i, a, b) => void moveSpan(kind, i, a, b)}
              onDeleteAt={(t) => void removeSpanAt(t)}
              onPointer={(t) => (pointer.t = t)}
            />
          ) : (
            <div className="chrome grid h-full place-items-center text-dim">{videoKey ? "Reading the trace…" : "No video"}</div>
          )}
        </div>
        <div className="chrome flex items-center border-t border-line px-[14px]" onPointerDownCapture={blurField}>
          <div className="min-w-0 flex-1">
            {model && overview && overview.key === videoKey ? <Overview key={videoKey} model={model} overview={overview} /> : null}
          </div>
        </div>
      </div>
      <Right labels={labels} />
    </div>
  );
}

/** The Editor's view model, for the keys the screen handles (arrows). */
export const editorModel: { current: TraceModel | null } = { current: null };

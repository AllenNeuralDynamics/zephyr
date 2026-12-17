import { Pause, Play } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Chips } from "@/components/Chips";
import { Name } from "@/components/Name";
import { OutputsDialog } from "@/components/OutputsDialog";
import { Player } from "@/components/Player";
import { QualityPanel } from "@/components/QualityPanel";
import { SeekBar } from "@/components/SeekBar";
import { Bar } from "@/components/shell/Bar";
import { SidePanel } from "@/components/shell/SidePanel";
import { OVERVIEW_PX, Tracks } from "@/components/Tracks";
import { Button } from "@/components/ui/button";
import { WindowSize } from "@/components/WindowSize";
import { Tooltip } from "@/components/ui/tooltip";
import { ApiError, exportUrl, getOutside, getQuality, getSet, getTrace, getWindows } from "@/lib/api";
import { formatCount, formatHz, formatTime, keepFor } from "@/lib/format";
import { clearFocus, focusIndex, openVideo } from "@/lib/measureNav";
import { summarise } from "@/lib/project";
import { rateAt as rateFromInhales, TraceModel } from "@/lib/trace";
import {
  chooseMeasure,
  loadMarks,
  loadShown,
  type Marks,
  rateAt,
  saveMarks,
  saveShown,
  type Shown,
  TRACKS,
  type TrackId,
  toggleTrack,
  visibleTracks,
} from "@/lib/tracks";
import type { MeasureSet, Quality, Trace, VideoRow, Windows } from "@/lib/types";
import { cn, isTyping } from "@/lib/utils";
import { useApp } from "@/store";

/** The whole-video trace of one video and the model its views share; reset per video. */
function useVideoTrace(setName: string | null, stem: string | null) {
  const [got, setGot] = useState<{ stem: string; trace: Trace } | { stem: string; error: string } | null>(null);
  useEffect(() => {
    if (!setName || !stem) return;
    let live = true;
    getTrace(setName, stem, { px: OVERVIEW_PX })
      .then((trace) => live && setGot({ stem, trace }))
      .catch((e) => live && setGot({ stem, error: e instanceof ApiError ? e.detail : "Could not read the trace" }));
    return () => {
      live = false;
    };
  }, [setName, stem]);
  const current = got && got.stem === stem ? got : null;
  const overview = current && "trace" in current ? current.trace : null;
  const model = useMemo(() => (overview ? new TraceModel(overview.duration, overview.inhales, 10) : null), [overview]);
  return { overview, model, error: current && "error" in current ? current.error : null };
}

/** Counts of windows beyond the good range per video (for the list), in one request for the set. */
function useOutsideCounts(setName: string | null, measure: string | undefined, goodF1: number | undefined) {
  const [got, setGot] = useState<{ tag: string; counts: Record<string, number> } | null>(null);
  const tag = `${setName}|${measure}|${goodF1 ?? ""}`;
  useEffect(() => {
    if (!setName || !measure) return;
    let live = true;
    getOutside(setName, measure, goodF1)
      .then((o) => live && setGot({ tag, counts: o.counts }))
      .catch(() => live && setGot({ tag, counts: {} }));
    return () => {
      live = false;
    };
  }, [setName, measure, goodF1, tag]);
  return got && got.tag === tag ? got.counts : {};
}

/** Review each predicted video: its video, its tracks, and its quality control on demand. */
export function Review() {
  const setName = useApp((s) => s.setName);
  const root = useApp((s) => s.project?.root);
  const [set, setSet] = useState<MeasureSet | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const [index, setIndex] = useState(0);
  const [panel, setPanel] = useState(false);
  const [goodF1, setGoodF1] = useState<number | undefined>(undefined);
  const [quality, setQuality] = useState<Quality | "none" | null>(null);
  const [windows, setWindows] = useState<{ stem: string; measure: string; data: Windows } | null>(null);
  const [chosenMeasure, setChosenMeasure] = useState<string | null>(null);
  const [shownChoice, setShownChoice] = useState<Shown>(loadShown);
  const [marks, setMarks] = useState<Marks>(loadMarks);
  const [playing, setPlaying] = useState(false);
  const [driven, setDriven] = useState(false);
  const [outputsOpen, setOutputsOpen] = useState(false);

  useEffect(() => {
    if (!setName) return;
    let live = true;
    getSet(setName)
      .then((s) => {
        if (!live) return;
        setSet(s);
        useApp.getState().patchSet(summarise(s));
        const asked = focusIndex(s.videos.filter((v) => v.predicted));
        clearFocus();
        if (asked >= 0) setIndex(asked);
      })
      .catch((e) => live && setFailed(e instanceof ApiError ? e.detail : "Could not read the set"));
    return () => {
      live = false;
    };
  }, [setName]);

  // The set read for an earlier name must not name videos of the new one.
  const current = set && set.name === setName ? set : null;
  const videos = useMemo(() => current?.videos.filter((v) => v.predicted) ?? [], [current]);
  const video = videos[Math.min(index, videos.length - 1)] ?? null;
  const stem = video?.stem ?? null;
  const { overview, model, error: traceError } = useVideoTrace(setName, stem);

  useEffect(() => {
    if (!setName) return;
    let live = true;
    getQuality(setName, goodF1)
      .then((q) => live && setQuality(q))
      .catch((e) => live && setQuality(e instanceof ApiError && e.status === 404 ? "none" : null));
    return () => {
      live = false;
    };
  }, [setName, goodF1]);

  const q = quality && quality !== "none" ? quality : null;
  const measure = chooseMeasure(q, chosenMeasure);
  const measureName = measure?.name;
  useEffect(() => {
    if (!setName || !stem || !measureName) return;
    let live = true;
    getWindows(setName, stem, measureName, goodF1)
      .then((w) => live && setWindows({ stem, measure: measureName, data: w }))
      .catch(() => live && setWindows(null));
    return () => {
      live = false;
    };
  }, [setName, stem, measureName, goodF1]);
  const shownWindows = windows && windows.stem === stem && windows.measure === measureName ? windows.data : null;
  const counts = useOutsideCounts(setName, measureName, goodF1);

  const available: Shown = {
    trace: true,
    onset: !!overview?.onset?.length,
    rate: true,
    quality: !!q && q.measures.length > 0,
  };
  const shown = visibleTracks(shownChoice, available);
  const toggle = (id: string) => {
    const next = toggleTrack(shownChoice, id as TrackId, available);
    setShownChoice(next);
    saveShown(next);
  };
  const hasPeaks = !!overview?.peaks?.length;
  const markMode: Marks = marks === "peaks" && hasPeaks ? "peaks" : "inhales";
  const chooseMarks = (id: string) => {
    const next = id === "peaks" ? "peaks" : "inhales";
    setMarks(next);
    saveMarks(next);
  };

  useEffect(() => {
    useApp.getState().setHints(["Wheel to zoom, drag to pan, Shift+drag to zoom to a range, Space to play, N and P for the next and previous video"]);
  }, []);

  // A new video starts paused.
  useEffect(() => setPlaying(false), [stem]);

  const step = useCallback((d: number) => setIndex((i) => Math.min(Math.max(0, i + d), Math.max(0, videos.length - 1))), [videos.length]);
  const keys = useRef<(e: KeyboardEvent) => void>(() => undefined);
  keys.current = (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || isTyping(e) || outputsOpen) return;
    const k = e.key.toLowerCase();
    if (k === "n") step(1);
    else if (k === "p") step(-1);
    else if (k === "q") setPanel((p) => !p);
    else if (e.key === " ") {
      const t = e.target;
      if (t instanceof HTMLElement && t.closest("button")) t.blur(); // Space must not also press the focused button
      setPlaying((p) => !p);
    } else return;
    e.preventDefault();
  };
  useEffect(() => {
    const on = (e: KeyboardEvent) => keys.current(e);
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, []);

  // Play without the video as the clock (Crop, or a video the browser cannot play): the
  // playhead advances in real time and the view pages along with it.
  useEffect(() => {
    if (!model || !playing || driven) return;
    if (model.playhead >= model.duration - 0.01) model.setPlayhead(0, true);
    else model.setPlayhead(model.playhead, true);
    let raf = 0;
    let last = performance.now();
    const tick = (now: number) => {
      const t = model.playhead + (now - last) / 1000;
      last = now;
      if (t >= model.duration) {
        model.setPlayhead(model.duration, true);
        setPlaying(false);
        return;
      }
      model.setPlayhead(t, true);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [model, playing, driven]);

  const exportZip = () => {
    if (!setName) return;
    const a = document.createElement("a");
    a.href = exportUrl(setName);
    a.download = `${setName}.zip`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    if (root) useApp.getState().setHints([`Also on the server in ${root}/predictions/${setName}`]);
  };

  const empty = !setName || failed || (current && videos.length === 0);
  const trackChips = TRACKS.map((t) => ({
    id: t.id,
    label: t.chip,
    on: shown.includes(t.id),
    disabled: !available[t.id],
    tip: available[t.id]
      ? null
      : t.id === "onset"
        ? "This network has no onset head"
        : t.id === "quality"
          ? "No quality reports for this set"
          : null,
  }));

  return (
    <section className="grid h-full grid-rows-[42px_minmax(0,1fr)]">
      <Bar>
        <h2 className="m-0 min-w-0 truncate text-[14px] font-semibold" title={video?.video}>
          {stem ?? "Breathing"}
        </h2>
        <span className="flex-1" />
        <span className="flex items-center gap-2.5" data-tour="review-chips">
        <Chips label="Tracks shown" chips={trackChips} onToggle={toggle} />
        <Chips
          label="Inhale marks"
          radio
          onToggle={chooseMarks}
          chips={[
            { id: "inhales", label: "Network inhales", on: markMode === "inhales", tip: "The inhales the network found" },
            {
              id: "peaks",
              label: "Trace peaks",
              on: markMode === "peaks",
              disabled: !!overview && !hasPeaks,
              tip: overview && !hasPeaks ? "No peaks for this trace" : "Peaks (above) and troughs (below) found in the trace",
            },
          ]}
        />
        </span>
        <Button data-tour="review-compare" aria-pressed={panel} title="Compare with videos with a known answer (Q)" onClick={() => setPanel(!panel)} disabled={!stem}>
          Compare
        </Button>
        <Button data-tour="review-outputs" onClick={() => setOutputsOpen(true)} disabled={!setName} title="The files written for this set, on the server">
          See output folder
        </Button>
        <Button variant="primary" onClick={exportZip} disabled={!current || videos.length === 0} title="Download the predictions">
          Export
        </Button>
      </Bar>
      {empty ? (
        <div className="chrome grid place-items-center content-center gap-3 text-dim">
          <span className={failed ? "text-poor" : undefined}>{failed ?? "Nothing predicted yet"}</span>
          {!failed && <Button onClick={() => useApp.getState().go("snout")}>Back to the snout</Button>}
        </div>
      ) : (
        <div className="grid min-h-0 grid-cols-[250px_minmax(0,1fr)]">
          <div className="chrome grid min-h-0 grid-rows-[auto_auto_minmax(0,1fr)] border-r border-line">
            {model && video && current && setName ? (
              <Player
                key={stem}
                model={model}
                setName={setName}
                video={video}
                frame={current.frame}
                playing={playing}
                setPlaying={setPlaying}
                onDrive={setDriven}
              />
            ) : (
              <div className="m-2.5 aspect-[4/3] rounded-[4px] bg-stage" />
            )}
            <Numbers model={model} overview={overview} />
            <VideoList
              videos={current?.videos ?? []}
              current={stem}
              counts={counts}
              counted={!!shownWindows?.good_range && measure?.better !== null}
              onOpen={(v) => {
                const i = videos.findIndex((x) => x.key === v.key);
                if (i >= 0) setIndex(i);
                else openVideo(v.key, "snout");
              }}
            />
          </div>
          <div className="grid min-h-0 min-w-0 grid-rows-[minmax(0,1fr)_46px]">
            <div className="relative min-h-0 min-w-0" data-tour="review-tracks">
              {traceError ? (
                <div className="chrome grid h-full place-items-center text-poor">{traceError}</div>
              ) : model && overview && setName && stem ? (
                <Tracks
                  key={stem}
                  model={model}
                  setName={setName}
                  stem={stem}
                  overview={overview}
                  shown={shown}
                  marks={markMode}
                  windows={shownWindows}
                  measures={q?.measures ?? []}
                  measure={measure}
                  onMeasure={setChosenMeasure}
                />
              ) : null}
            </div>
            <div className="chrome grid grid-cols-[auto_minmax(0,1fr)_auto_auto] items-center gap-3 border-t border-line px-3">
              <Button
                size="icon"
                aria-label={playing ? "Pause" : "Play"}
                title={playing ? "Pause (Space)" : "Play (Space)"}
                disabled={!model}
                onClick={() => setPlaying((p) => !p)}
              >
                {playing ? <Pause size={14} /> : <Play size={14} />}
              </Button>
              {model && overview ? <SeekBar key={`seek-${stem}`} model={model} overview={overview} windows={shownWindows} tour="review-overview" /> : <span />}
              {model ? (
                <span className="flex" data-tour="review-window">
                  <WindowSize key={`length-${stem}`} model={model} />
                </span>
              ) : (
                <span />
              )}
              <ClockText model={model} />
            </div>
          </div>
        </div>
      )}
      {setName && <OutputsDialog setName={setName} open={outputsOpen} onOpenChange={setOutputsOpen} onDownload={exportZip} />}
      {stem && (
        <SidePanel open={panel}>
          <QualityPanel
            quality={quality}
            stem={stem}
            windows={shownWindows}
            onGoodF1={setGoodF1}
            measure={measure}
            onMeasure={setChosenMeasure}
          />
        </SidePanel>
      )}
    </section>
  );
}

/** "1:12 / 5:01", following the playhead without re-rendering. */
function ClockText({ model }: { model: TraceModel | null }) {
  const ref = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    if (!model) return;
    let last = "";
    const tick = () => {
      const text = `${formatTime(model.playhead)} / ${formatTime(model.duration)}`;
      if (text !== last && ref.current) ref.current.textContent = last = text;
    };
    tick();
    return model.subscribe((c) => c === "playhead" && tick());
  }, [model]);
  return <span ref={ref} className="mono text-dim" />;
}

/** The rate at the playhead, the inhales and the length of the video. */
function Numbers({ model, overview }: { model: TraceModel | null; overview: Trace | null }) {
  const rate = useRef<HTMLElement>(null);
  useEffect(() => {
    if (!model || !overview) return;
    let last = "";
    const tick = () => {
      const hz = rateAt(overview.rate, model.playhead) ?? rateFromInhales(model.inhales, model.playhead);
      const text = formatHz(hz);
      if (text !== last && rate.current) rate.current.textContent = last = text;
    };
    tick();
    return model.subscribe((c) => c === "playhead" && tick());
  }, [model, overview]);
  return (
    <div className="grid grid-cols-3 gap-1.5 border-b border-line px-2.5 pb-2.5">
      <Tooltip content="Breathing rate at the playhead" side="bottom">
        <div className="grid">
          <b ref={rate} className="mono text-[15px] font-medium">
            –
          </b>
          <span className="text-dim">rate now</span>
        </div>
      </Tooltip>
      <div className="grid">
        <b className="mono text-[15px] font-medium">{overview ? formatCount(overview.inhales.length) : "–"}</b>
        <span className="text-dim">inhales</span>
      </div>
      <div className="grid">
        <b className="mono text-[15px] font-medium">{overview ? formatTime(overview.duration) : "–"}</b>
        <span className="text-dim">length</span>
      </div>
    </div>
  );
}

/** The set's videos: the predicted with their count of flagged windows, the rest "not predicted". */
function VideoList({
  videos,
  current,
  counts,
  counted,
  onOpen,
}: {
  videos: VideoRow[];
  current: string | null;
  counts: Record<string, number | null>;
  /** Whether the counts mean something (a reference and a measure with a worse side). */
  counted: boolean;
  onOpen: (v: VideoRow) => void;
}) {
  const list = useRef<HTMLDivElement>(null);
  useEffect(() => {
    list.current?.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: "nearest" });
  }, [current]);
  return (
    <div ref={list} role="listbox" aria-label="Videos" className="grid min-h-0 grid-cols-[minmax(0,1fr)] content-start gap-px overflow-y-auto p-1.5">
      {videos.map((v) => {
        const sel = v.stem === current;
        const c = counts[v.stem];
        return (
          <div
            key={v.key}
            role="option"
            aria-selected={sel}
            tabIndex={-1}
            title={v.predicted ? v.video : `${v.video}: not predicted yet, opens on Snout`}
            onClick={() => onOpen(v)}
            className={cn("flex cursor-pointer items-center gap-2 rounded-[5px] px-1.5 py-[5px] hover:bg-raise/60", sel && "bg-raise hover:bg-raise")}
          >
            <Name text={v.stem} keep={keepFor(videos, "stem")} className={cn("flex-1", !v.predicted && "text-dim")} />
            {!v.predicted ? (
              <span className="flex-none text-faint">not predicted</span>
            ) : counted && c !== undefined && c !== null ? (
              <span
                className={cn("mono flex-none", c > 0 ? "text-poor" : "text-dim")}
                title={`${c} windows beyond the good range`}
              >
                {c}
              </span>
            ) : null}
          </div>
        );
      })}
    </div>
  );
}

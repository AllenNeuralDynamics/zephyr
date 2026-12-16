import { ChevronLeft, ChevronRight, Pause, Play } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { CropView } from "@/components/CropView";
import { CountLine, QualityPanel } from "@/components/QualityPanel";
import { SeekBar } from "@/components/SeekBar";
import { Bar } from "@/components/shell/Bar";
import { SidePanel } from "@/components/shell/SidePanel";
import { OVERVIEW_PX, TraceView } from "@/components/TraceView";
import { Button } from "@/components/ui/button";
import { ApiError, exportUrl, getQuality, getSet, getTrace, getWindows } from "@/lib/api";
import { formatTime } from "@/lib/format";
import { summarise } from "@/lib/project";
import { TraceModel } from "@/lib/trace";
import type { MeasureSet, Quality, Trace, Windows } from "@/lib/types";
import { isTyping } from "@/lib/utils";
import { useApp } from "@/store";

/** Review each predicted video's trace, with its quality control on demand. */
export function Review() {
  const setName = useApp((s) => s.setName);
  const root = useApp((s) => s.project?.root);
  const [set, setSet] = useState<MeasureSet | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const [index, setIndex] = useState(0);
  const [panel, setPanel] = useState(false);
  const [goodF1, setGoodF1] = useState<number | undefined>(undefined);
  const [quality, setQuality] = useState<Quality | "none" | null>(null);
  const [windows, setWindows] = useState<{ stem: string; data: Windows } | null>(null);

  useEffect(() => {
    if (!setName) return;
    let live = true;
    getSet(setName)
      .then((s) => {
        if (!live) return;
        setSet(s);
        useApp.getState().patchSet(summarise(s));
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

  const counted = quality && quality !== "none" ? quality.measures[0] : undefined;
  const measure = counted?.name;
  useEffect(() => {
    if (!setName || !stem || !measure) return;
    let live = true;
    getWindows(setName, stem, measure, goodF1)
      .then((w) => live && setWindows({ stem, data: w }))
      .catch(() => live && setWindows(null));
    return () => {
      live = false;
    };
  }, [setName, stem, measure, goodF1]);
  const shownWindows = windows && windows.stem === stem ? windows.data : null;

  useEffect(() => {
    useApp.getState().setHints(["Wheel to zoom, drag to pan, Space to play"]);
  }, []);

  const keys = useRef<(e: KeyboardEvent) => void>(() => undefined);
  keys.current = (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || isTyping(e)) return;
    const k = e.key.toLowerCase();
    if (k === "n") setIndex((i) => Math.min(videos.length - 1, i + 1));
    else if (k === "p") setIndex((i) => Math.max(0, i - 1));
    else if (k === "q") setPanel((p) => !p);
    else return;
    e.preventDefault();
  };
  useEffect(() => {
    const on = (e: KeyboardEvent) => keys.current(e);
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, []);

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

  return (
    <section className="grid h-full grid-rows-[42px_minmax(0,1fr)]">
      <Bar>
        <Button
          size="icon"
          title="Previous video (P)"
          aria-label="Previous video"
          disabled={index <= 0}
          onClick={() => setIndex((i) => Math.max(0, i - 1))}
        >
          <ChevronLeft size={15} />
        </Button>
        <h2 className="m-0 truncate text-[14px] font-semibold" title={video?.video}>
          {stem ?? "Breathing"}
        </h2>
        <Button
          size="icon"
          title="Next video (N)"
          aria-label="Next video"
          disabled={index >= videos.length - 1}
          onClick={() => setIndex((i) => Math.min(videos.length - 1, i + 1))}
        >
          <ChevronRight size={15} />
        </Button>
        <CountLine windows={shownWindows} measure={counted} className="truncate text-dim" />
        <span className="flex-1" />
        <Button aria-pressed={panel} title="Quality (Q)" onClick={() => setPanel(!panel)} disabled={!stem}>
          Quality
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
      ) : setName && stem ? (
        <ReviewVideo key={stem} setName={setName} stem={stem} windows={shownWindows} />
      ) : (
        <div />
      )}
      {stem && (
        <SidePanel open={panel}>
          <QualityPanel quality={quality} stem={stem} windows={shownWindows} onGoodF1={setGoodF1} />
        </SidePanel>
      )}
    </section>
  );
}

/** One video: crop and trace, then play, seek bar and clock. Remounted per video. */
function ReviewVideo({ setName, stem, windows }: { setName: string; stem: string; windows: Windows | null }) {
  const [overview, setOverview] = useState<Trace | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const [playing, setPlaying] = useState(false);
  const clock = useRef<HTMLSpanElement>(null);

  useEffect(() => {
    let live = true;
    getTrace(setName, stem, { px: OVERVIEW_PX })
      .then((t) => live && setOverview(t))
      .catch((e) => live && setFailed(e instanceof ApiError ? e.detail : "Could not read the trace"));
    return () => {
      live = false;
    };
  }, [setName, stem]);

  const model = useMemo(() => (overview ? new TraceModel(overview.duration, overview.inhales, 10) : null), [overview]);

  // The clock follows the playhead without re-rendering.
  useEffect(() => {
    if (!model) return;
    let last = "";
    const tick = () => {
      const text = `${formatTime(model.playhead)} / ${formatTime(model.duration)}`;
      if (text !== last && clock.current) clock.current.textContent = last = text;
    };
    tick();
    return model.subscribe((c) => c === "playhead" && tick());
  }, [model]);

  // Play: the playhead advances in real time and the view pages along with it.
  useEffect(() => {
    if (!model || !playing) return;
    if (model.playhead >= model.duration - 0.01) model.setPlayhead(0, true);
    else model.setPlayhead(model.playhead, true);
    let raf = 0;
    let last = performance.now();
    const step = (now: number) => {
      const t = model.playhead + (now - last) / 1000;
      last = now;
      if (t >= model.duration) {
        model.setPlayhead(model.duration, true);
        setPlaying(false);
        return;
      }
      model.setPlayhead(t, true);
      raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [model, playing]);

  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      if (e.key !== " " || e.ctrlKey || e.metaKey || e.altKey || isTyping(e)) return;
      const t = e.target;
      if (t instanceof HTMLElement && t.closest("button")) t.blur(); // Space must not also press the focused button
      e.preventDefault();
      setPlaying((p) => !p);
    };
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, []);

  if (failed) {
    return <div className="chrome grid place-items-center text-poor">{failed}</div>;
  }
  if (!overview || !model) return <div className="bg-bg" />;

  return (
    <div className="grid min-h-0 grid-rows-[minmax(0,1fr)_58px]">
      <div className="grid min-h-0 grid-cols-[auto_minmax(0,1fr)]">
        <CropView model={model} setName={setName} stem={stem} />
        <div className="relative min-h-0 min-w-0">
          <TraceView model={model} setName={setName} stem={stem} overview={overview} windows={windows} />
        </div>
      </div>
      <div className="chrome grid grid-cols-[auto_minmax(0,1fr)_auto] items-center gap-3 border-t border-line px-3">
        <Button
          size="icon"
          aria-label={playing ? "Pause" : "Play"}
          title={playing ? "Pause (Space)" : "Play (Space)"}
          onClick={() => setPlaying((p) => !p)}
        >
          {playing ? <Pause size={14} /> : <Play size={14} />}
        </Button>
        <SeekBar model={model} overview={overview} windows={windows} />
        <span ref={clock} className="mono text-dim" />
      </div>
    </div>
  );
}

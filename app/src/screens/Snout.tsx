import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { confirm } from "@/components/ConfirmDialog";
import { PredictAdvanced } from "@/components/PredictAdvanced";
import { SidePanel } from "@/components/shell/SidePanel";
import { VideoSettings } from "@/components/VideoSettings";
import { Bar, BarTitle } from "@/components/shell/Bar";
import { Button } from "@/components/ui/button";
import { Tooltip } from "@/components/ui/tooltip";
import { ApiError, autoBoxes, frameUrl, getSet, placeBox, predict, type PredictOptions, removeBox } from "@/lib/api";
import { runJob } from "@/lib/jobs";
import { clearFocus, focusIndex } from "@/lib/measureNav";
import { formatBytes } from "@/lib/paths";
import { advancedOptions, thresholdOk, usePredictSettings } from "@/lib/predictSettings";
import { refreshProject, summarise } from "@/lib/project";
import type { JobStarted, MeasureSet, VideoRow } from "@/lib/types";
import { cn, isTyping } from "@/lib/utils";
import { useApp } from "@/store";

type Want = { cx: number; cy: number } | "remove";

function dotTitle(v: VideoRow) {
  return v.by === "auto" ? "Placed automatically, please check" : v.placed ? "Placed by you" : "To place";
}

/**
 * Ask to predict (with the Advanced settings that are set), answering the server's `409`s
 * with the user's choice, then follow the job.
 */
export async function startPrediction(name: string): Promise<JobStarted | null> {
  let opts: PredictOptions = advancedOptions(usePredictSettings.getState());
  for (let asked = 0; ; asked++) {
    try {
      return await predict(name, opts);
    } catch (e) {
      if (!(e instanceof ApiError && e.status === 409) || asked > 3) throw e;
      if (e.reason === "predictions_exist") {
        const answer = await confirm({
          title: "This set already has predictions",
          confirmLabel: "Predict all again",
          alternativeLabel: "Only the new ones",
        });
        if (!answer) return null;
        opts = { ...opts, restart: answer === "confirm" };
      } else if (e.reason === "cache_space") {
        const need = formatBytes(Number(e.body.need_bytes));
        const free = formatBytes(Number(e.body.free_bytes));
        const answer = await confirm({
          title: `Keeping frames needs ${need}; ${free} free. Continue?`,
          confirmLabel: "Continue",
        });
        if (answer !== "confirm") return null;
        opts = { ...opts, confirm_cache: true };
      } else throw e;
    }
  }
}

/** Place the snout crop on each video of the set, then predict. */
export function Snout() {
  const setName = useApp((s) => s.setName);
  const [set, setSet] = useState<MeasureSet | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const [index, setIndex] = useState(0);
  const [busy, setBusy] = useState<null | "auto" | "predict">(null);
  const [stage, setStage] = useState({ w: 0, h: 0 });
  const [panel, setPanel] = useState(false);
  const stageRef = useRef<HTMLDivElement>(null);
  const stripRef = useRef<HTMLDivElement>(null);
  const alive = useRef(true);
  useEffect(() => {
    alive.current = true; // again after StrictMode's trial unmount
    return () => {
      alive.current = false;
    };
  }, []);

  // Saving: one request per video at a time; the latest wish wins; the last row the
  // server confirmed is what a failed request falls back to.
  const pending = useRef(new Map<string, Want>());
  const inflight = useRef(new Set<string>());
  const confirmed = useRef(new Map<string, VideoRow>());

  const replaceRow = useCallback((row: VideoRow) => {
    setSet((s) => (s ? { ...s, videos: s.videos.map((v) => (v.key === row.key ? row : v)) } : s));
  }, []);

  const adopt = useCallback((next: MeasureSet) => {
    confirmed.current = new Map(next.videos.map((v) => [v.key, v]));
    setSet(next);
  }, []);

  useEffect(() => {
    if (!setName) return;
    let live = true;
    setFailed(null);
    getSet(setName)
      .then((s) => {
        if (!live) return;
        adopt(s);
        const asked = focusIndex(s.videos);
        clearFocus();
        const first = s.videos.findIndex((v) => !v.placed);
        setIndex(asked >= 0 ? asked : first < 0 ? 0 : first);
      })
      .catch((e) => live && setFailed(e instanceof ApiError ? e.detail : "Could not read the set"));
    return () => {
      live = false;
    };
  }, [setName, adopt]);

  // The rail and the status bar follow the counts.
  const placed = set?.videos.filter((v) => v.placed).length ?? 0;
  const total = set?.videos.length ?? 0;
  useEffect(() => {
    if (!set) return;
    useApp.getState().patchSet(summarise(set));
  }, [set]);
  useEffect(() => {
    if (!set) return;
    useApp.getState().setHints([`${placed} of ${total} placed`, "Click to place, arrows to nudge, N for the next video"]);
  }, [set, placed, total]);

  useLayoutEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const measure = () => setStage({ w: el.clientWidth, h: el.clientHeight });
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [setName, failed]);

  useEffect(() => {
    stripRef.current?.querySelector(`[data-index="${index}"]`)?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [index]);

  const send = useCallback(
    (key: string) => {
      const want = pending.current.get(key);
      if (want === undefined || !setName) return;
      pending.current.delete(key);
      inflight.current.add(key);
      const req = want === "remove" ? removeBox(setName, key) : placeBox(setName, key, want.cx, want.cy);
      req
        .then((row) => {
          confirmed.current.set(key, row);
          if (!pending.current.has(key)) replaceRow(row);
        })
        .catch((e) => {
          const back = confirmed.current.get(key);
          if (!pending.current.has(key) && back) replaceRow(back);
          useApp.getState().setNotice(e instanceof ApiError ? e.detail : "Could not save the crop");
        })
        .finally(() => {
          inflight.current.delete(key);
          if (pending.current.has(key)) send(key);
        });
    },
    [setName, replaceRow],
  );

  const queue = useCallback(
    (key: string, want: Want) => {
      pending.current.set(key, want);
      if (!inflight.current.has(key)) send(key);
    },
    [send],
  );

  const row = set?.videos[index] ?? null;

  const placeAt = (cx: number, cy: number) => {
    if (!set || !row) return;
    const s = set.box_size;
    const [W, H] = row.frame ?? set.frame;
    const x = Math.round(Math.min(Math.max(cx - s / 2, 0), Math.max(0, W - s)));
    const y = Math.round(Math.min(Math.max(cy - s / 2, 0), Math.max(0, H - s)));
    replaceRow({ ...row, placed: true, by: "user", score: null, box: [x, y, s, s] });
    queue(row.key, { cx: x + s / 2, cy: y + s / 2 });
  };

  const nudge = (dx: number, dy: number) => {
    if (!row?.box) return;
    const [x, y, w, h] = row.box;
    placeAt(x + w / 2 + dx, y + h / 2 + dy);
  };

  const remove = () => {
    if (!row?.placed) return;
    replaceRow({ ...row, placed: false, by: null, score: null, box: null });
    queue(row.key, "remove");
  };

  const canAuto = placed > 0 && placed < total;
  const settingsOk = usePredictSettings((s) => thresholdOk(s.threshold));

  const auto = async () => {
    if (!setName || !canAuto || busy) return;
    setBusy("auto");
    try {
      adopt(await autoBoxes(setName));
    } catch (e) {
      useApp.getState().setNotice(e instanceof ApiError ? e.detail : "Could not place the rest");
    } finally {
      if (alive.current) setBusy(null);
    }
  };

  const runPredict = async () => {
    if (!setName || busy) return;
    setBusy("predict");
    try {
      const started = await startPrediction(setName);
      if (!started) return;
      const job = await runJob(started.job);
      await refreshProject();
      if (job.state === "done") useApp.getState().go("review");
      else if (alive.current) adopt(await getSet(setName));
    } catch (e) {
      useApp.getState().setNotice(e instanceof ApiError ? e.detail : "Could not start the prediction");
    } finally {
      if (alive.current) setBusy(null);
    }
  };

  // Keys: arrows nudge (Shift: 10 px), N/P next and previous, R remove, A auto.
  const keys = useRef<(e: KeyboardEvent) => void>(() => undefined);
  keys.current = (e: KeyboardEvent) => {
    if (e.ctrlKey || e.metaKey || e.altKey || isTyping(e) || !set) return;
    const step = e.shiftKey ? 10 : 1;
    const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
    if (k === "ArrowLeft") nudge(-step, 0);
    else if (k === "ArrowRight") nudge(step, 0);
    else if (k === "ArrowUp") nudge(0, -step);
    else if (k === "ArrowDown") nudge(0, step);
    else if (k === "n") setIndex((i) => Math.min(total - 1, i + 1));
    else if (k === "p") setIndex((i) => Math.max(0, i - 1));
    else if (k === "r") remove();
    else if (k === "a") void auto();
    else return;
    e.preventDefault();
  };
  useEffect(() => {
    const on = (e: KeyboardEvent) => keys.current(e);
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, []);

  if (!setName || failed) {
    return (
      <section className="grid h-full grid-rows-[42px_minmax(0,1fr)]">
        <Bar>
          <BarTitle>Click the snout</BarTitle>
        </Bar>
        <div className="chrome grid place-items-center content-center gap-3 text-dim">
          <span className={failed ? "text-poor" : undefined}>{failed ?? "No videos chosen yet"}</span>
          <Button onClick={() => useApp.getState().go("videos")}>Choose videos</Button>
        </div>
      </section>
    );
  }

  const [W, H] = row?.frame ?? set?.frame ?? [4, 3];
  const scale = Math.max(0, Math.min((stage.w - 20) / W, (stage.h - 20) / H));
  const thumbW = Math.round((42 * W) / H);

  const primary =
    placed < total ? (
      <Button variant="primary" disabled={!canAuto || !!busy} onClick={() => void auto()} title="Place the rest for me (A)">
        Place the rest for me
      </Button>
    ) : (
      <Button variant="primary" disabled={!set || !!busy || !settingsOk} onClick={() => void runPredict()}>
        {busy === "predict" ? "Predicting…" : "Predict breathing"}
      </Button>
    );

  return (
    <section className="grid h-full grid-rows-[42px_minmax(0,1fr)_62px]">
      <Bar>
        <BarTitle>Click the snout</BarTitle>
        <span className="truncate text-dim" title={row?.video}>
          {row?.stem}
        </span>
        {row?.by === "auto" && <span className="whitespace-nowrap text-[11.5px] text-warn">Placed automatically</span>}
        <span className="flex-1" />
        <Button
          variant="ghost"
          aria-pressed={panel}
          disabled={!row}
          title="The video's input scale and frame rate"
          data-tour="snout-settings"
          onClick={() => setPanel((p) => !p)}
        >
          Settings
        </Button>
        {set && placed === total && <PredictAdvanced />}
        <Tooltip
          content={placed === 0 && set ? "Place one first" : !settingsOk && placed === total ? "Advanced: the onset threshold is between 0 and 1" : null}
          side="bottom"
        >
          <span tabIndex={(placed === 0 && set) || !settingsOk ? 0 : undefined} data-tour="snout-primary">
            {primary}
          </span>
        </Tooltip>
      </Bar>
      <div ref={stageRef} data-tour="snout-frame" className="relative grid min-h-0 place-items-center overflow-hidden bg-stage">
        {set && row && (
          <div
            role="img"
            aria-label={`Frame of ${row.stem}: click the snout`}
            className="relative cursor-crosshair overflow-hidden rounded-[4px] bg-raise"
            style={{ width: W * scale, height: H * scale }}
            onClick={(e) => {
              const r = e.currentTarget.getBoundingClientRect();
              if (r.width <= 0 || r.height <= 0) return;
              placeAt(((e.clientX - r.left) / r.width) * W, ((e.clientY - r.top) / r.height) * H);
            }}
          >
            <img
              key={row.key}
              src={frameUrl(set.name, row.key)}
              alt=""
              draggable={false}
              className="pointer-events-none block h-full w-full select-none"
            />
            {row.box && (
              <div
                data-testid="crop"
                className={cn(
                  "pointer-events-none absolute border-2",
                  row.by === "auto" ? "border-warn" : "border-accent",
                )}
                style={{
                  left: `${(row.box[0] / W) * 100}%`,
                  top: `${(row.box[1] / H) * 100}%`,
                  width: `${(row.box[2] / W) * 100}%`,
                  height: `${(row.box[3] / H) * 100}%`,
                  boxShadow: "0 0 0 4000px rgba(0,0,0,.35)",
                }}
              />
            )}
          </div>
        )}
      </div>
      <div
        ref={stripRef}
        role="listbox"
        aria-label="Videos"
        data-tour="snout-strip"
        className="chrome flex min-w-0 items-center gap-2 overflow-x-auto overflow-y-hidden border-t border-line px-3 [scrollbar-width:thin]"
      >
        {set?.videos.map((v, i) => (
          <button
            key={v.key}
            type="button"
            role="option"
            aria-selected={i === index}
            aria-label={`${v.stem}: ${dotTitle(v)}`}
            title={`${v.stem}: ${dotTitle(v)}`}
            data-index={i}
            data-state={v.by === "auto" ? "auto" : v.placed ? "placed" : "todo"}
            onClick={() => setIndex(i)}
            className={cn(
              "relative h-[42px] flex-none overflow-hidden rounded-[4px] border-2 border-transparent bg-raise p-0",
              i === index && "border-accent",
            )}
            style={{ width: thumbW }}
          >
            <img src={frameUrl(set.name, v.key)} alt="" loading="lazy" draggable={false} className="block h-full w-full" />
            <i
              className={cn(
                "absolute top-[3px] right-[3px] h-2 w-2 rounded-full border-[1.5px] border-bg",
                v.by === "auto" ? "bg-warn" : v.placed ? "bg-good" : "bg-faint",
              )}
            />
          </button>
        ))}
      </div>
      {set && row && (
        <SidePanel open={panel}>
          <VideoSettings set={set} row={row} onChanged={adopt} />
        </SidePanel>
      )}
    </section>
  );
}

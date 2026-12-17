import { useEffect, useRef, useState } from "react";
import { CheckpointPicker } from "@/components/CheckpointPicker";
import { confirm } from "@/components/ConfirmDialog";
import { FolderView, MAX_ROWS } from "@/components/FileBrowser";
import { Name } from "@/components/Name";
import { Bar, BarTitle } from "@/components/shell/Bar";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Tooltip } from "@/components/ui/tooltip";
import { ApiError, createSet, type CreateSet } from "@/lib/api";
import { formatCount, uniqueSetName } from "@/lib/format";
import { runJob } from "@/lib/jobs";
import { endNewSet, useMeasureNav } from "@/lib/measureNav";
import { baseName } from "@/lib/paths";
import { refreshProject } from "@/lib/project";
import { ASK_ABOVE, DEFAULT_GLOB, DEFAULT_TIMESTAMPS, rateOk as fpsOk, usePreview } from "@/lib/usePreview";
import { cn } from "@/lib/utils";
import { currentSet, useApp } from "@/store";
import { SetVideos } from "./SetVideos";

const FOLDER_KEY = "zephyr.videos:";
export const CHECKPOINT_KEY = "zephyr.checkpoint:";
const GLOB_KEY = "zephyr.glob:";
const TIMES_KEY = "zephyr.timestamps:";
/** The inline folder view lists folders and videos only; the panel sums up the rest. */
export const LISTED = ["dir", "video"] as const;
/** Above this many videos, making the set is asked first. */

export function stored(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

export function store(key: string, value: string) {
  try {
    localStorage.setItem(key, value);
  } catch {
    // Without storage the screen just starts from the defaults next time.
  }
}

/**
 * The Videos step: the current set's videos, or (for a project without a set, or after
 * "New set of videos…") the folder of videos and the network to make a set of.
 */
export function Videos() {
  const newSet = useMeasureNav((s) => s.newSet);
  const summary = useApp(currentSet);
  if (!newSet && summary && summary.videos > 0) return <SetVideos key={summary.name} setName={summary.name} />;
  return <ChooseVideos canCancel={!!summary && summary.videos > 0} />;
}

/** Choose the folder of videos and the network, then make a set of them. */
function ChooseVideos({ canCancel }: { canCancel: boolean }) {
  const project = useApp((s) => s.project);
  const root = project?.root ?? "";
  const [start] = useState(() => stored(FOLDER_KEY + root) ?? undefined);
  const preview = usePreview(stored(GLOB_KEY + root) ?? DEFAULT_GLOB, stored(TIMES_KEY + root) ?? DEFAULT_TIMESTAMPS);
  const { folder, showFolder, glob, setGlob, pattern, times, setTimes, timesPattern, pending, videos } = preview;
  const [fps, setFps] = useState("");
  const [checkpoint, setCheckpoint] = useState<string | null>(
    () => stored(CHECKPOINT_KEY + root) ?? project?.checkpoints[0]?.path ?? null,
  );
  const [busy, setBusy] = useState(false);
  const alive = useRef(true);
  useEffect(() => {
    alive.current = true; // again after StrictMode's trial unmount
    return () => {
      alive.current = false;
    };
  }, []);

  const missing = videos?.filter((v) => !v.has_timestamps).length ?? 0;
  const rate = Number(fps);
  const rateOk = missing === 0 || fpsOk(fps);
  const why = pending
    ? "Reading the folder"
    : !videos?.length
    ? "Choose a folder with videos"
    : !rateOk
      ? "Give the frames per second"
      : !checkpoint
        ? "Choose a network"
        : null;

  const chooseCheckpoint = (path: string) => {
    setCheckpoint(path);
    store(CHECKPOINT_KEY + root, path);
  };

  const use = async () => {
    if (!project || !folder || !videos || !checkpoint || why) return;
    const app = useApp.getState();
    const name = uniqueSetName(baseName(folder), project.sets.map((s) => s.name));
    const body: CreateSet = {
      name,
      folder,
      checkpoint,
      ...(pattern !== DEFAULT_GLOB ? { glob: pattern } : {}),
      ...(timesPattern !== DEFAULT_TIMESTAMPS ? { timestamps: timesPattern } : {}),
      ...(missing > 0 ? { frame_rate: rate } : {}),
    };
    if (videos.length > ASK_ABOVE) {
      const answer = await confirm({ title: `Use all ${formatCount(videos.length)} videos?`, confirmLabel: "Use all" });
      if (answer !== "confirm") return;
    }
    store(FOLDER_KEY + root, folder);
    store(GLOB_KEY + root, pattern);
    store(TIMES_KEY + root, timesPattern);
    setBusy(true);
    app.setNotice(null);
    try {
      let started;
      try {
        started = await createSet(body);
      } catch (e) {
        if (!(e instanceof ApiError && e.status === 409 && e.reason === "set_exists")) throw e;
        const answer = await confirm({
          title: `Replace the set ${name}?`,
          detail: "Its crops are replaced. Predictions already made are kept.",
          confirmLabel: "Replace",
          danger: true,
        });
        if (answer !== "confirm") return;
        started = await createSet({ ...body, replace: true });
      }
      const job = await runJob(started.job);
      if (job.state !== "done") return; // the status bar and the log show why
      await refreshProject();
      const now = useApp.getState();
      now.setSetName(name);
      now.go("snout");
    } catch (e) {
      useApp.getState().setNotice(e instanceof ApiError ? e.detail : "Could not make the set");
    } finally {
      if (alive.current) setBusy(false);
    }
  };

  const n = videos?.length ?? 0;
  const primary = (
    <Button variant="primary" disabled={!!why || busy} onClick={() => void use()}>
      {busy ? "Reading videos…" : n === 1 ? "Use this video" : n > 0 ? `Use these ${formatCount(n)} videos` : "Use these videos"}
    </Button>
  );

  return (
    <section className="grid h-full grid-rows-[42px_minmax(0,1fr)]">
      <Bar>
        <BarTitle>Choose your videos</BarTitle>
        <span className="flex-1" />
        {canCancel && !busy && (
          <Button variant="ghost" onClick={endNewSet} title="Back to the videos of this set">
            Cancel
          </Button>
        )}
        <Tooltip content={busy ? null : why} side="bottom">
          <span tabIndex={why && !busy ? 0 : undefined} data-tour="videos-use">
            {primary}
          </span>
        </Tooltip>
      </Bar>
      <div className="grid min-h-0 grid-cols-[minmax(0,1fr)_272px] gap-3 p-3">
        <FolderView mode="folder" kinds={LISTED} start={start} onFolder={showFolder} autoFocus tour="videos-folder" />
        <aside aria-label="Found" data-tour="videos-found" className="chrome flex min-h-0 flex-col gap-3 rounded-md border border-line bg-panel p-3">
          <div className="grid gap-0.5">
            {preview.error ? (
              <span className="text-poor">{preview.error}</span>
            ) : videos === null ? (
              <span className="text-faint">…</span>
            ) : n === 0 ? (
              <span className="text-[15px] text-dim">{pattern === DEFAULT_GLOB ? "No videos here" : "No videos match"}</span>
            ) : (
              <span className="text-[20px] leading-tight font-semibold">
                <span className="mono">{formatCount(n)}</span> {n === 1 ? "video" : "videos"}
              </span>
            )}
            {missing > 0 && (
              <Tooltip content="Their frame times are unknown: give the rate they were recorded at" side="left">
                <span className="w-fit text-warn">
                  <span className="mono">{missing}</span> without a timestamps file
                </span>
              </Tooltip>
            )}
          </div>
          <div className="grid grid-cols-[minmax(0,1fr)_minmax(0,1.15fr)] gap-2">
            <label className="grid gap-1">
              <Tooltip content="Which files of the folder are videos: * matches anything" side="left">
                <span className="w-fit text-dim">Files</span>
              </Tooltip>
              <Input
                className="mono"
                aria-label="Files"
                spellCheck={false}
                value={glob}
                placeholder={DEFAULT_GLOB}
                onChange={(e) => setGlob(e.target.value)}
              />
            </label>
            <label className="grid gap-1">
              <Tooltip content="Each video's timestamps file beside it: {stem} is the video's name" side="left">
                <span className="w-fit text-dim">Timestamps</span>
              </Tooltip>
              <Input
                className="mono"
                aria-label="Timestamps"
                spellCheck={false}
                value={times}
                placeholder={DEFAULT_TIMESTAMPS}
                onChange={(e) => setTimes(e.target.value)}
              />
            </label>
          </div>
          {missing > 0 && (
            <label className="grid gap-1">
              <span className="text-dim">Frames per second</span>
              <Input
                className="mono w-[110px]"
                inputMode="decimal"
                required
                aria-required
                aria-invalid={fps.trim() !== "" && !rateOk}
                value={fps}
                placeholder="e.g. 60"
                onChange={(e) => setFps(e.target.value)}
              />
            </label>
          )}
          <label className="grid gap-1" data-tour="videos-network">
            <span className="text-dim">Network</span>
            <CheckpointPicker
              checkpoints={project?.checkpoints ?? []}
              value={checkpoint}
              onChange={chooseCheckpoint}
              start={project?.root}
            />
          </label>
          {n > 0 && (
            <ul aria-label="Videos" className="m-0 min-h-0 flex-1 list-none overflow-y-auto border-t border-line p-0 pt-2">
              {videos!.slice(0, MAX_ROWS).map((v) => (
                <li key={v.path} className="flex h-[22px] items-center gap-2 text-dim" title={v.path}>
                  <i
                    className={cn(
                      "inline-block h-[6px] w-[6px] flex-none rounded-full",
                      v.has_timestamps ? "bg-faint" : "bg-warn",
                    )}
                    title={v.has_timestamps ? undefined : "No timestamps file"}
                  />
                  <Name text={v.name} />
                </li>
              ))}
              {n > MAX_ROWS && (
                <li className="flex h-[22px] items-center text-faint">
                  and <span className="mono mx-1">{formatCount(n - MAX_ROWS)}</span> more
                </li>
              )}
            </ul>
          )}
        </aside>
      </div>
    </section>
  );
}

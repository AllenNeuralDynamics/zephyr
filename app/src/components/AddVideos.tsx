import { useState } from "react";
import { addVideos, ApiError } from "@/lib/api";
import { confirm } from "./ConfirmDialog";
import { formatCount } from "@/lib/format";
import { ASK_ABOVE, DEFAULT_GLOB, rateOk, usePreview } from "@/lib/usePreview";
import type { MeasureSet } from "@/lib/types";
import { cn } from "@/lib/utils";
import { FolderView, MAX_ROWS } from "./FileBrowser";
import { Name } from "./Name";
import { Button } from "./ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogTitle } from "./ui/dialog";
import { Input } from "./ui/input";
import { Tooltip } from "./ui/tooltip";

const LISTED = ["dir", "video"] as const;

export type AddVideosDialogProps = {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  set: MeasureSet;
  /** Where the folder view starts. */
  start?: string;
  /** The server started the job adding them (`POST .../videos`); the folder they came from. */
  onStarted: (job: Awaited<ReturnType<typeof addVideos>>["job"], folder: string) => void;
};

/**
 * Add videos to a set: a folder on the server, its Files pattern, and the frame rate
 * when a video has no timestamps file (as when the set was made). Videos already in the
 * set are left out.
 */
export function AddVideosDialog({ open, onOpenChange, set, start, onStarted }: AddVideosDialogProps) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="h-[min(540px,calc(100%-48px))] w-[min(800px,calc(100%-32px))] grid-rows-[auto_minmax(0,1fr)_auto]">
        {open && <AddVideosBody set={set} start={start} onCancel={() => onOpenChange(false)} onStarted={onStarted} />}
      </DialogContent>
    </Dialog>
  );
}

function AddVideosBody({
  set,
  start,
  onCancel,
  onStarted,
}: {
  set: MeasureSet;
  start?: string;
  onCancel: () => void;
  onStarted: AddVideosDialogProps["onStarted"];
}) {
  const preview = usePreview(DEFAULT_GLOB);
  const [fps, setFps] = useState("");
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const known = new Set(set.videos.map((v) => v.video));
  const fresh = preview.videos?.filter((v) => !known.has(v.path)) ?? null;
  const already = (preview.videos?.length ?? 0) - (fresh?.length ?? 0);
  const missing = fresh?.filter((v) => !v.has_timestamps).length ?? 0;
  const fpsGood = missing === 0 || rateOk(fps);
  const n = fresh?.length ?? 0;
  const why = preview.pending
    ? "Reading the folder"
    : !preview.videos?.length
      ? "Choose a folder with videos"
      : n === 0
        ? "These videos are all in the set"
        : !fpsGood
          ? "Give the frames per second"
          : null;

  const add = async () => {
    if (why || !fresh || !preview.folder) return;
    if (n > ASK_ABOVE && (await confirm({ title: `Add all ${formatCount(n)} videos?`, confirmLabel: "Add all" })) !== "confirm") return;
    setBusy(true);
    setProblem(null);
    try {
      const started = await addVideos(set.name, {
        paths: fresh.map((v) => v.path),
        ...(missing > 0 ? { frame_rate: Number(fps) } : {}),
      });
      onStarted(started.job, preview.folder);
    } catch (e) {
      setProblem(e instanceof ApiError ? e.detail : "Could not add the videos");
      setBusy(false);
    }
  };

  return (
    <>
      <DialogTitle>Add videos to {set.name}</DialogTitle>
      <DialogDescription className="sr-only">Choose a folder of videos on the server</DialogDescription>
      <div className="grid min-h-0 grid-cols-[minmax(0,1fr)_240px] gap-3">
        <FolderView mode="folder" kinds={LISTED} start={start} onFolder={preview.showFolder} autoFocus />
        <aside aria-label="Found" className="chrome flex min-h-0 flex-col gap-3">
          <div className="grid gap-0.5">
            {preview.error ? (
              <span className="text-poor">{preview.error}</span>
            ) : preview.videos === null ? (
              <span className="text-faint">…</span>
            ) : preview.videos.length === 0 ? (
              <span className="text-[15px] text-dim">
                {preview.pattern === DEFAULT_GLOB ? "No videos here" : "No videos match"}
              </span>
            ) : (
              <span className="text-[18px] leading-tight font-semibold">
                <span className="mono">{formatCount(n)}</span> new {n === 1 ? "video" : "videos"}
              </span>
            )}
            {already > 0 && (
              <span className="text-dim">
                <span className="mono">{formatCount(already)}</span> already in the set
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
          <label className="grid gap-1">
            <Tooltip content="Which files of the folder are videos: * matches anything" side="left">
              <span className="w-fit text-dim">Files</span>
            </Tooltip>
            <Input
              className="mono"
              aria-label="Files"
              spellCheck={false}
              value={preview.glob}
              placeholder={DEFAULT_GLOB}
              onChange={(e) => preview.setGlob(e.target.value)}
            />
          </label>
          {missing > 0 && (
            <label className="grid gap-1">
              <span className="text-dim">Frames per second</span>
              <Input
                className="mono w-[110px]"
                inputMode="decimal"
                required
                aria-required
                aria-invalid={fps.trim() !== "" && !fpsGood}
                value={fps}
                placeholder="e.g. 60"
                onChange={(e) => setFps(e.target.value)}
              />
            </label>
          )}
          {n > 0 && (
            <ul aria-label="New videos" className="m-0 min-h-0 flex-1 list-none overflow-y-auto border-t border-line p-0 pt-2">
              {fresh!.slice(0, MAX_ROWS).map((v) => (
                <li key={v.path} className="flex h-[22px] items-center gap-2 text-dim" title={v.path}>
                  <i
                    className={cn(
                      "inline-block h-[6px] w-[6px] flex-none rounded-full",
                      v.has_timestamps ? "bg-faint" : "bg-warn",
                    )}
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
      <DialogFooter>
        {problem && <span className="mr-auto min-w-0 truncate text-poor">{problem}</span>}
        <Button variant="ghost" onClick={onCancel}>
          Cancel
        </Button>
        <Tooltip content={busy ? null : why} side="top">
          <span tabIndex={why && !busy ? 0 : undefined}>
            <Button variant="primary" disabled={!!why || busy} onClick={() => void add()}>
              {n === 1 ? "Add this video" : n > 0 ? `Add ${formatCount(n)} videos` : "Add videos"}
            </Button>
          </span>
        </Tooltip>
      </DialogFooter>
    </>
  );
}

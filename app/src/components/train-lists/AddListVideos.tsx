import { useEffect, useState } from "react";
import { confirm } from "@/components/ConfirmDialog";
import { FolderView, MAX_ROWS } from "@/components/FileBrowser";
import { Name } from "@/components/Name";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Tooltip } from "@/components/ui/tooltip";
import { ApiError } from "@/lib/api";
import { addListVideos, readTrainList } from "@/lib/api/lists";
import { distinctKeep, formatCount } from "@/lib/format";
import type { BoxSet, Job } from "@/lib/types";
import { ASK_ABOVE, DEFAULT_GLOB, rateOk } from "@/lib/usePreview";
import { deriveOf } from "./naming";
import { SensorMark } from "./SensorMark";
import { type NamingText, useTrainPreview } from "./useTrainPreview";

const LISTED = ["dir", "video"] as const;

export type AddListVideosProps = {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  set: BoxSet;
  start?: string;
  /** The server started reading the added videos' frames; the folder they came from. */
  onStarted: (job: Job, folder: string) => void;
};

/**
 * Add videos to a Train list: a folder on the server and its Files pattern, each video
 * named by the list's own `[derive]` (its session, timestamps and breathing file shown),
 * and the frame rate when one has no timestamps file. Videos already listed are left out.
 */
export function AddListVideos({ open, onOpenChange, set, start, onStarted }: AddListVideosProps) {
  const [naming, setNaming] = useState<NamingText | null>(null);
  useEffect(() => {
    if (!open) return;
    let live = true;
    setNaming(null);
    readTrainList(set.name)
      .then((t) => {
        const d = deriveOf(t.text);
        if (live) setNaming({ pattern: d.pattern ?? "", timestamps: d.timestamps ?? "", thermistor: d.thermistor ?? "" });
      })
      .catch(() => live && setNaming({ pattern: "", timestamps: "", thermistor: "" }));
    return () => {
      live = false;
    };
  }, [open, set.name]);
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="h-[min(540px,calc(100%-48px))] w-[min(820px,calc(100%-32px))] grid-rows-[auto_minmax(0,1fr)_auto]">
        {open && naming && <Body set={set} start={start} naming={naming} onCancel={() => onOpenChange(false)} onStarted={onStarted} />}
      </DialogContent>
    </Dialog>
  );
}

function Body({
  set,
  start,
  naming,
  onCancel,
  onStarted,
}: {
  set: BoxSet;
  start?: string;
  naming: NamingText;
  onCancel: () => void;
  onStarted: AddListVideosProps["onStarted"];
}) {
  const p = useTrainPreview(naming);
  const [fps, setFps] = useState("");
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const known = new Set(set.videos.flatMap((v) => v.parts.map((x) => x.video)));
  const fresh = p.preview?.videos.filter((v) => !known.has(v.path)) ?? null;
  const keep = distinctKeep((fresh ?? []).slice(0, MAX_ROWS).map((v) => v.name));
  const already = (p.preview?.videos.length ?? 0) - (fresh?.length ?? 0);
  const unmatched = fresh?.filter((v) => v.group === null).length ?? 0;
  // A name the pattern misses has no files to look for: counted as not matching only.
  const lacking = fresh?.filter((v) => v.group !== null && !v.has_timestamps).length ?? 0;
  const unsensed = fresh?.filter((v) => v.group !== null && !v.has_sensor).length ?? 0;
  const n = fresh?.length ?? 0;
  const why = p.pending
    ? "Reading the folder"
    : !p.preview?.videos.length
      ? "Choose a folder with videos"
      : n === 0
        ? "These videos are all in the list"
        : unmatched
          ? "Some names do not match the list's pattern"
          : lacking && !rateOk(fps)
            ? "Give the frames per second"
            : null;

  const add = async () => {
    if (why || !fresh || !p.folder) return;
    if (n > ASK_ABOVE && (await confirm({ title: `Add all ${formatCount(n)} videos?`, confirmLabel: "Add all" })) !== "confirm") return;
    setBusy(true);
    setProblem(null);
    try {
      const started = await addListVideos(set.name, { paths: fresh.map((v) => v.path), ...(lacking ? { frame_rate: Number(fps) } : {}) });
      onStarted(started.job, p.folder);
    } catch (e) {
      setProblem(e instanceof ApiError ? e.detail : "Could not add the videos");
      setBusy(false);
    }
  };

  return (
    <>
      <DialogTitle>Add videos to {set.name}</DialogTitle>
      <DialogDescription className="sr-only">Choose a folder of videos on the server</DialogDescription>
      <div className="grid min-h-0 grid-cols-[minmax(0,1fr)_260px] gap-3">
        <FolderView mode="folder" kinds={LISTED} start={start} onFolder={p.showFolder} autoFocus />
        <aside aria-label="Found" className="chrome flex min-h-0 flex-col gap-3">
          <div className="grid gap-0.5">
            {p.error ? (
              <span className="text-poor">{p.error}</span>
            ) : p.preview === null ? (
              <span className="text-faint">…</span>
            ) : p.preview.videos.length === 0 ? (
              <span className="text-[15px] text-dim">{p.pattern === DEFAULT_GLOB ? "No videos here" : "No videos match"}</span>
            ) : (
              <span className="text-[18px] leading-tight font-semibold">
                <span className="mono">{formatCount(n)}</span> new {n === 1 ? "video" : "videos"}
              </span>
            )}
            {already > 0 && (
              <span className="text-dim">
                <span className="mono">{formatCount(already)}</span> already in the list
              </span>
            )}
            {unmatched > 0 && (
              <span className="text-poor">
                <span className="mono">{unmatched}</span> not named as the list names its videos
              </span>
            )}
            {n > 0 && unsensed > 0 && (
              <span className="flex items-center gap-1.5 text-warn">
                <SensorMark sensor={false} />
                <span>
                  <span className="mono">{unsensed}</span> without a sensor file
                </span>
              </span>
            )}
            {lacking > 0 && (
              <span className="text-warn">
                <span className="mono">{lacking}</span> without a timestamps file
              </span>
            )}
          </div>
          <label className="grid gap-1">
            <Tooltip content="Which files of the folder are videos: * matches anything" side="left">
              <span className="w-fit text-dim">Files</span>
            </Tooltip>
            <Input className="mono" aria-label="Files" spellCheck={false} value={p.glob} placeholder={DEFAULT_GLOB} onChange={(e) => p.setGlob(e.target.value)} />
          </label>
          {lacking > 0 && (
            <label className="grid gap-1">
              <span className="text-dim">Frames per second</span>
              <Input
                className="mono w-[110px]"
                inputMode="decimal"
                required
                aria-invalid={fps.trim() !== "" && !rateOk(fps)}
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
                  <SensorMark sensor={v.has_sensor} />
                  <Name text={v.name} keep={keep} className="flex-1" />
                  <span className={v.group === null ? "flex-none text-[11.5px] text-poor" : "mono max-w-[38%] flex-none truncate text-[11.5px] text-faint"}>
                    {v.group ?? "no match"}
                  </span>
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
        {problem && <span className="mr-auto min-w-0 truncate text-poor" title={problem}>{problem}</span>}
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

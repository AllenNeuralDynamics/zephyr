// File, Add videos (Ctrl+Shift+A): videos of a folder on the server, ticked, added to the
// list's draft (saved with Save). The server reads each one's sensor beside it.
import { useEffect, useState } from "react";
import { listFiles } from "@/lib/api";
import type { FileEntry } from "@/lib/types";
import { addVideos } from "@/stores/labels";
import { FolderView } from "../FileBrowser";
import { Button } from "../ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogTitle } from "../ui/dialog";

const LISTED = ["dir", "video"] as const;

export function AddVideosDialog({ open, onOpenChange, start, known }: { open: boolean; onOpenChange: (o: boolean) => void; start?: string; known: string[] }) {
  const [folder, setFolder] = useState<string | null>(null);
  const [found, setFound] = useState<FileEntry[]>([]);
  const [ticked, setTicked] = useState<string[]>([]);
  const knownKey = known.join("\n");
  useEffect(() => {
    const have = new Set(knownKey.split("\n"));
    if (!folder) return;
    let live = true;
    listFiles(folder)
      .then((l) => {
        if (!live) return;
        const vids = l.entries.filter((e) => e.kind === "video" && !have.has(e.path));
        setFound(vids);
        setTicked(vids.map((v) => v.path));
      })
      .catch(() => live && setFound([]));
    return () => {
      live = false;
    };
  }, [folder, knownKey]);
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="h-[min(520px,calc(100%-48px))] w-[min(760px,calc(100%-32px))] grid-rows-[auto_minmax(0,1fr)_auto]">
        <div>
          <DialogTitle>Add videos</DialogTitle>
          <DialogDescription>Videos of a folder on the server, each with its sensor file beside it; saved with Save.</DialogDescription>
        </div>
        {open && (
          <div className="grid min-h-0 grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)] gap-3">
            <FolderView mode="folder" kinds={LISTED} start={start} onFolder={setFolder} autoFocus className="min-h-0" />
            <div className="grid min-h-0 grid-rows-[auto_minmax(0,1fr)] rounded-[4px] border border-line">
              <span className="border-b border-line px-2 py-1 text-[11px] text-faint">{found.length ? `${found.length} new video(s) here` : "No new videos in this folder"}</span>
              <div className="min-h-0 overflow-y-auto py-1">
                {found.map((v) => (
                  <label key={v.path} className="flex cursor-pointer items-center gap-2 px-2 py-[2px] text-[11.5px] text-dim">
                    <input
                      type="checkbox"
                      className="accent-[var(--accent)]"
                      checked={ticked.includes(v.path)}
                      onChange={(e) => setTicked((t) => (e.target.checked ? [...t, v.path] : t.filter((p) => p !== v.path)))}
                    />
                    <span className="mono truncate">{v.name}</span>
                  </label>
                ))}
              </div>
            </div>
          </div>
        )}
        <DialogFooter>
          <Button variant="ghost" onClick={() => onOpenChange(false)}>
            Cancel
          </Button>
          <Button
            variant="primary"
            disabled={!ticked.length}
            onClick={() => {
              onOpenChange(false);
              void addVideos(ticked);
            }}
          >
            Add {ticked.length || ""} video{ticked.length === 1 ? "" : "s"}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

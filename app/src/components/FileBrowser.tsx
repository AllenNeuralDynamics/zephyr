import { ArrowUp, Box, ChevronDown, File, FileVideo, Folder } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { errorText, listFiles } from "@/lib/api";
import { crumbs, formatBytes } from "@/lib/paths";
import type { FileEntry, Listing } from "@/lib/types";
import { cn } from "@/lib/utils";
import { Button } from "./ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogTitle } from "./ui/dialog";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "./ui/dropdown-menu";
import { Input } from "./ui/input";

type BrowseMode = "folder" | "checkpoint" | "file";
/** Which files a "file" mode browser can choose. */
export type Accept = (entry: FileEntry) => boolean;

const ICONS = { dir: Folder, video: FileVideo, checkpoint: Box, file: File } as const;

/** The most entries drawn at once; the rest are counted on one line. */
export const MAX_ROWS = 300;
/** What a "choose a folder of videos" view lists: folders and videos. */
export const VIDEO_FOLDERS = ["dir", "video"] as const;

/** A video file. */
export const ACCEPT_VIDEO: Accept = (e) => e.kind === "video";
/** A table a recording's timestamps or sensor may be in: parquet or CSV. */
export const ACCEPT_TABLE: Accept = (e) => e.kind === "file" && /\.(parquet|csv)$/i.test(e.name);

/** Entries that can be highlighted: folders, checkpoints in checkpoint mode, accepted files in file mode. */
function pickable(entry: FileEntry, mode: BrowseMode, accept?: Accept) {
  return (
    entry.kind === "dir" ||
    (mode === "checkpoint" && entry.kind === "checkpoint") ||
    (mode === "file" && !!accept?.(entry))
  );
}

type FolderViewProps = {
  mode: BrowseMode;
  /** The folder to show first; `undefined` is the server user's home. */
  start?: string;
  /** Called with the folder shown, after each successful listing. */
  onFolder?: (path: string) => void;
  /** Called with a checkpoint (checkpoint mode) or accepted file (file mode) chosen: Enter or double-click. */
  onChoose?: (path: string) => void;
  /** The files file mode can choose. */
  accept?: Accept;
  /** Called with the highlighted entry (or null). */
  onSelect?: (entry: FileEntry | null) => void;
  /** The path field's text when it names a folder that cannot be listed (folder mode). */
  onTyped?: (path: string | null) => void;
  /** Only entries of these kinds are listed; all when absent. */
  kinds?: readonly FileEntry["kind"][];
  autoFocus?: boolean;
  className?: string;
  /** Its guided-tour anchor (`data-tour`). */
  tour?: string;
};

/** Breadcrumb, path field and the entries of one server folder. Used inline and in `FileBrowser`. */
export function FolderView({
  mode,
  start,
  onFolder,
  onChoose,
  onSelect,
  onTyped,
  kinds,
  accept,
  autoFocus,
  className,
  tour,
}: FolderViewProps) {
  const [listing, setListing] = useState<Listing | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [typed, setTyped] = useState("");
  const [sel, setSel] = useState(-1);
  const listRef = useRef<HTMLDivElement>(null);
  const seq = useRef(0);
  const callbacks = useRef({ onFolder, onSelect, onTyped });
  callbacks.current = { onFolder, onSelect, onTyped };
  const kindsRef = useRef(kinds);
  kindsRef.current = kinds;

  const listed = useMemo(() => {
    const all = listing?.entries ?? [];
    return kinds ? all.filter((e) => kinds.includes(e.kind)) : all;
  }, [listing, kinds]);
  // Only the first MAX_ROWS are drawn (a folder may hold thousands of files).
  const entries = useMemo(() => listed.slice(0, MAX_ROWS), [listed]);
  const more = listed.length - entries.length;

  const go = useCallback(async (path?: string, focusName?: string) => {
    const n = ++seq.current;
    setLoading(true);
    try {
      const next = await listFiles(path);
      if (n !== seq.current) return;
      setListing(next);
      setTyped(next.path);
      setError(null);
      const k = kindsRef.current;
      const shown = (k ? next.entries.filter((e) => k.includes(e.kind)) : next.entries).slice(0, MAX_ROWS);
      const i = focusName ? shown.findIndex((e) => e.name === focusName) : -1;
      setSel(i);
      callbacks.current.onTyped?.(null);
      callbacks.current.onFolder?.(next.path);
      callbacks.current.onSelect?.(shown[i] ?? null);
    } catch (e) {
      if (n !== seq.current) return;
      setError(errorText(e, "Could not list this folder"));
      if (path) callbacks.current.onTyped?.(path);
    } finally {
      if (n === seq.current) setLoading(false);
    }
  }, []);

  useEffect(() => {
    void go(start);
  }, [go, start]);

  useEffect(() => {
    if (autoFocus && listing) listRef.current?.focus();
  }, [autoFocus, listing]);

  useEffect(() => {
    listRef.current?.querySelector(`[data-index="${sel}"]`)?.scrollIntoView({ block: "nearest" });
  }, [sel]);

  const select = (i: number) => {
    setSel(i);
    onSelect?.(entries[i] ?? null);
  };

  const up = () => {
    if (listing?.parent) {
      const name = crumbs(listing.path).at(-1)?.label;
      void go(listing.parent, name);
    }
  };

  const open = (entry: FileEntry | undefined) => {
    if (!entry) return;
    if (entry.kind === "dir") void go(entry.path);
    else if (mode === "checkpoint" && entry.kind === "checkpoint") onChoose?.(entry.path);
    else if (mode === "file" && accept?.(entry)) onChoose?.(entry.path);
  };

  const step = (from: number, by: number) => {
    let i = from;
    for (let k = 0; k < entries.length; k++) {
      i += by;
      if (i < 0 || i >= entries.length) return from;
      if (pickable(entries[i]!, mode, accept)) return i;
    }
    return from;
  };

  const onKey = (e: React.KeyboardEvent) => {
    if (e.key === "ArrowDown") select(step(sel, 1));
    else if (e.key === "ArrowUp") select(step(sel < 0 ? entries.length : sel, -1));
    else if (e.key === "Home") select(step(-1, 1));
    else if (e.key === "End") select(step(entries.length, -1));
    else if (e.key === "Enter") open(entries[sel]);
    else if (e.key === "Backspace") up();
    else return;
    e.preventDefault();
    e.stopPropagation();
  };

  return (
    <div data-tour={tour} className={cn("grid min-h-0 grid-rows-[auto_auto_minmax(0,1fr)] gap-2", className)}>
      <div className="flex min-w-0 items-center gap-1">
        <Button
          size="icon"
          variant="ghost"
          className="h-6 w-6 flex-none"
          title="Up (Backspace)"
          aria-label="Up"
          disabled={!listing?.parent}
          onClick={up}
        >
          <ArrowUp size={14} />
        </Button>
        <nav aria-label="Folder" className="flex min-w-0 items-center overflow-hidden text-dim">
          {crumbs(listing?.path ?? "").map((c, i, all) => (
            <span key={c.path} className="flex min-w-0 items-center">
              {i > 0 && all[i - 1]?.label !== "/" && <span className="text-faint">/</span>}
              {i === 0 && (listing?.roots.length ?? 0) > 1 ? (
                <DropdownMenu modal={false}>
                  <DropdownMenuTrigger asChild>
                    <button
                      type="button"
                      title="Another drive"
                      className={cn(
                        "flex items-center gap-0.5 rounded-sm px-1 py-0.5 hover:bg-raise hover:text-text",
                        all.length === 1 && "text-text",
                      )}
                    >
                      {c.label}
                      <ChevronDown size={12} className="text-faint" />
                    </button>
                  </DropdownMenuTrigger>
                  <DropdownMenuContent align="start">
                    {listing!.roots.map((root) => (
                      <DropdownMenuItem key={root} onSelect={() => void go(root)}>
                        <span className={root === c.path ? "text-accent" : undefined}>{root.replace(/\/$/, "")}</span>
                      </DropdownMenuItem>
                    ))}
                  </DropdownMenuContent>
                </DropdownMenu>
              ) : (
              <button
                type="button"
                className={cn(
                  "truncate rounded-sm px-1 py-0.5 hover:bg-raise hover:text-text",
                  i === all.length - 1 && "text-text",
                )}
                onClick={() => void go(c.path)}
              >
                {c.label}
              </button>
              )}
            </span>
          ))}
        </nav>
      </div>
      <div className="grid gap-1">
        <Input
          className="mono text-[12px]"
          value={typed}
          aria-label="Path"
          aria-invalid={!!error}
          spellCheck={false}
          onChange={(e) => setTyped(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") void go(typed.trim());
            if (e.key === "Escape" && listing) {
              setTyped(listing.path);
              setError(null);
              onTyped?.(null);
              e.stopPropagation();
            }
          }}
        />
        {error && <span className="text-[11.5px] text-poor">{error}</span>}
      </div>
      <div
        ref={listRef}
        role="listbox"
        aria-label="Entries"
        tabIndex={0}
        onKeyDown={onKey}
        aria-busy={loading}
        className="min-h-0 overflow-y-auto rounded-md border border-line bg-bg py-1 outline-none focus-visible:border-accent"
      >
        {listing && entries.length === 0 && (
          <div className="px-3 py-2 text-faint">
            {listing.entries.length === 0 || !kinds ? "Empty folder" : "No folders or videos"}
          </div>
        )}
        {entries.map((entry, i) => {
          const Icon = ICONS[entry.kind];
          const can = pickable(entry, mode, accept);
          return (
            <div
              key={entry.path}
              role="option"
              aria-selected={i === sel}
              aria-disabled={!can}
              data-index={i}
              onClick={() => can && select(i)}
              onDoubleClick={() => open(entry)}
              className={cn(
                "flex h-[26px] items-center gap-2 px-2.5",
                can ? "text-text" : "text-faint",
                i === sel && "bg-raise",
              )}
            >
              <Icon
                size={14}
                className={cn(
                  "flex-none",
                  entry.kind === "dir" ? "text-dim" : can ? "text-accent" : "",
                )}
              />
              <span className="min-w-0 flex-1 truncate">{entry.name}</span>
              {entry.size !== null && <span className="mono text-[11px] text-faint">{formatBytes(entry.size)}</span>}
            </div>
          );
        })}
        {more > 0 && (
          <div className="px-2.5 py-1 text-faint">
            and <span className="mono">{more.toLocaleString("en-US")}</span> more
          </div>
        )}
      </div>
    </div>
  );
}

type FileBrowserProps = {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  mode: BrowseMode;
  title: string;
  /** The primary button: "Open", "Use"… */
  actionLabel?: string;
  start?: string;
  /** The folder (folder mode), checkpoint file (checkpoint mode) or accepted file (file mode) chosen. */
  onChoose: (path: string) => void;
  /** The files file mode can choose. */
  accept?: Accept;
  /** What file mode chooses, for screen readers ("a video file"). */
  what?: string;
};

/** A dialog to choose a folder or a checkpoint on the server. */
export function FileBrowser({
  open,
  onOpenChange,
  mode,
  title,
  actionLabel = mode === "folder" ? "Open" : "Use",
  start,
  onChoose,
  accept,
  what = "a file",
}: FileBrowserProps) {
  const [folder, setFolder] = useState<string | null>(null);
  const [typed, setTyped] = useState<string | null>(null);
  const [entry, setEntry] = useState<FileEntry | null>(null);

  const target =
    mode === "folder"
      ? (typed ?? folder)
      : mode === "checkpoint"
        ? entry?.kind === "checkpoint"
          ? entry.path
          : null
        : entry && entry.kind !== "dir" && accept?.(entry)
          ? entry.path
          : null;

  const choose = (path: string | null) => {
    if (!path) return;
    onChoose(path);
    onOpenChange(false);
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="h-[min(460px,calc(100%-48px))] w-[min(560px,calc(100%-32px))] grid-rows-[auto_minmax(0,1fr)_auto]">
        <DialogTitle>{title}</DialogTitle>
        <DialogDescription className="sr-only">
          {mode === "folder" ? "Choose a folder on the server" : mode === "checkpoint" ? "Choose a checkpoint file on the server" : `Choose ${what} on the server`}
        </DialogDescription>
        {open && (
          <FolderView
            mode={mode}
            start={start}
            autoFocus
            onFolder={setFolder}
            onTyped={setTyped}
            onSelect={setEntry}
            onChoose={choose}
            accept={accept}
          />
        )}
        <DialogFooter>
          <span className="mono mr-auto min-w-0 truncate text-[11.5px] text-dim" title={target ?? undefined}>
            {target}
          </span>
          <Button variant="ghost" onClick={() => onOpenChange(false)}>
            Cancel
          </Button>
          <Button variant="primary" disabled={!target} onClick={() => choose(target)}>
            {actionLabel}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

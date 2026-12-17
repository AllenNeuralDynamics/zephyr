// The parts every "choose a folder of videos" panel shares: Measure's Videos step and
// Add videos, Train's New clip list and Add videos.
import type { ReactNode } from "react";
import { formatCount } from "@/lib/format";
import { DEFAULT_GLOB } from "@/lib/usePreview";
import { MAX_ROWS } from "./FileBrowser";
import { Input } from "./ui/input";
import { Tooltip } from "./ui/tooltip";

/** What the folder gave: its error, "…" while reading, none found, else *children* (the count). */
export function FoundState({
  error,
  count,
  pattern,
  children,
}: {
  error: string | null;
  /** How many videos the Files pattern found; null until read. */
  count: number | null;
  /** The Files pattern applied. */
  pattern: string;
  children: ReactNode;
}) {
  if (error) return <span className="text-poor">{error}</span>;
  if (count === null) return <span className="text-faint">…</span>;
  if (count === 0) return <span className="text-[15px] text-dim">{pattern === DEFAULT_GLOB ? "No videos here" : "No videos match"}</span>;
  return <>{children}</>;
}

/** "3 without a timestamps file", with why it matters. */
export function MissingTimestamps({ n }: { n: number }) {
  return (
    <Tooltip content="Their frame times are unknown: give the rate they were recorded at" side="left">
      <span className="w-fit text-warn">
        <span className="mono">{n}</span> without a timestamps file
      </span>
    </Tooltip>
  );
}

/** The Files pattern: which files of the folder are videos. */
export function FilesField({ value, onChange }: { value: string; onChange: (text: string) => void }) {
  return (
    <label className="grid gap-1">
      <Tooltip content="Which files of the folder are videos: * matches anything" side="left">
        <span className="w-fit text-dim">Files</span>
      </Tooltip>
      <Input
        className="mono"
        aria-label="Files"
        spellCheck={false}
        value={value}
        placeholder={DEFAULT_GLOB}
        onChange={(e) => onChange(e.target.value)}
      />
    </label>
  );
}

/** The frame rate asked for when a video has no timestamps file. */
export function FpsField({ value, onChange, ok }: { value: string; onChange: (text: string) => void; ok: boolean }) {
  return (
    <label className="grid gap-1">
      <span className="text-dim">Frames per second</span>
      <Input
        className="mono w-[110px]"
        inputMode="decimal"
        required
        aria-required
        aria-invalid={value.trim() !== "" && !ok}
        value={value}
        placeholder="e.g. 60"
        onChange={(e) => onChange(e.target.value)}
      />
    </label>
  );
}

/** The last row of a list cut at `MAX_ROWS` of *total*: "and 12 more" (nothing when not cut). */
export function MoreRows({ total }: { total: number }) {
  if (total <= MAX_ROWS) return null;
  return (
    <li className="flex h-[22px] items-center text-faint">
      and <span className="mono mx-1">{formatCount(total - MAX_ROWS)}</span> more
    </li>
  );
}

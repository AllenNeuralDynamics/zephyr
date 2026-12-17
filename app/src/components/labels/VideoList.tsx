// The Editor's video list: each video's mark (unset / include / exclude), whether a person
// reviewed it, unsaved changes (●), its detector when it has its own; in the order N / P
// walk (the table last sorted). An excluded video is struck through.
import { useEffect, useMemo, useRef } from "react";
import { Name } from "@/components/Name";
import { distinctKeep } from "@/lib/format";
import type { LabelVideo } from "@/lib/types";
import { cn } from "@/lib/utils";
import { selectionLabel } from "./logic";

export function MarkChip({ selection, className }: { selection: LabelVideo["selection"]; className?: string }) {
  return (
    <span
      className={cn(
        "inline-flex h-[16px] flex-none items-center rounded-[3px] border px-[5px] text-[10.5px] leading-none",
        selection === "include" ? "border-good/45 text-good" : selection === "exclude" ? "border-poor/45 text-poor" : "border-line text-faint",
        className,
      )}
    >
      {selectionLabel(selection)}
    </span>
  );
}

export function VideoList({
  videos,
  order,
  current,
  onOpen,
}: {
  videos: LabelVideo[];
  order: string[];
  current: string | null;
  onOpen: (key: string) => void;
}) {
  const list = useRef<HTMLDivElement>(null);
  const byKey = new Map(videos.map((v) => [v.key, v]));
  const rows = order.map((k) => byKey.get(k)).filter((v): v is LabelVideo => !!v);
  // Real names share a long start (subject, date): keep each from where they differ.
  const keep = useMemo(() => distinctKeep(videos.map((v) => v.stem)), [videos]);
  useEffect(() => {
    const rows = list.current?.querySelectorAll<HTMLElement>("[data-key]") ?? [];
    for (const row of rows) if (row.dataset.key === current) row.scrollIntoView({ block: "nearest" });
  }, [current]);
  return (
    <div ref={list} role="listbox" aria-label="Videos" data-tour="labels-videos" className="min-h-0 overflow-y-auto border-b border-line py-0.5">
      {rows.map((v) => {
        const on = v.key === current;
        const changed = v.changed;
        return (
          <div
            key={v.key}
            role="option"
            aria-selected={on}
            data-key={v.key}
            title={`${v.name}\n${v.method}${changed ? ` (${changed})` : ""}${v.custom ? ", its own detector" : ", the list's detector"}\n${v.spans.exclude} exclude, ${v.spans.include} include span(s)`}
            className={cn(
              "flex h-[24px] cursor-pointer items-center gap-1.5 px-2.5 text-dim hover:bg-raise/60",
              on && "bg-raise text-text shadow-[inset_2px_0_0_var(--accent)]",
            )}
            onClick={() => onOpen(v.key)}
          >
            <span className={cn("w-[8px] flex-none text-[9px] text-warn", !v.dirty && "invisible")} aria-label={v.dirty ? "unsaved" : undefined}>
              ●
            </span>
            <Name text={v.stem} keep={keep} className={cn("mono min-w-0 flex-1 text-[11.5px]", v.selection === "exclude" && "text-faint line-through")} />
            {v.custom && <span className="mono flex-none text-[10px] text-accent" title={`Its own detector: ${v.method}`}>{v.method.slice(0, 1)}</span>}
            <span className={cn("w-[10px] flex-none text-[11px] text-good", !v.reviewed && "invisible")} aria-label={v.reviewed ? "reviewed" : undefined}>
              ✓
            </span>
            <MarkChip selection={v.selection} />
          </div>
        );
      })}
    </div>
  );
}

// The Methods and Selection tables: one row per video, a header click sorts (descending,
// ascending, off), rows are picked with a click (Ctrl adds, Shift a run), a double-click
// opens the video in the Editor, a right-click offers the marks. Only the body scrolls.
import type { ReactNode } from "react";
import { useState } from "react";
import { cn } from "@/lib/utils";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuSeparator, DropdownMenuTrigger } from "../ui/dropdown-menu";
import { pickRows, type Sort } from "./logic";

export type Column<R> = {
  id: string;
  label: string;
  right?: boolean;
  /** Width in CSS px; with `grow`, the least it shrinks to while sharing the room left. */
  width: number;
  grow?: number;
  render: (r: R) => ReactNode;
  className?: (r: R) => string | undefined;
  title?: string;
};

export type MenuItem = { label: string; run: () => void } | "separator";

export function DataTable<R extends { key: string }>({
  label,
  columns,
  rows,
  order,
  sort,
  onSort,
  picked,
  onPicked,
  onOpen,
  menu,
  head,
}: {
  label: string;
  columns: Column<R>[];
  rows: R[];
  /** The keys in the order shown. */
  order: string[];
  sort: Sort;
  onSort: (column: string) => void;
  picked: string[];
  onPicked: (keys: string[]) => void;
  onOpen: (key: string) => void;
  menu?: MenuItem[];
  /** A first row that is not a video (the Methods table's mean). */
  head?: ReactNode[];
}) {
  const [anchor, setAnchor] = useState<string | null>(null);
  const [menuAt, setMenuAt] = useState<{ x: number; y: number } | null>(null);
  const byKey = new Map(rows.map((r) => [r.key, r]));
  const shown = order.map((k) => byKey.get(k)).filter((r): r is R => !!r);
  // Every row is its own grid: only fixed widths and shares of the same room keep them aligned.
  const template = columns.map((c) => (c.grow ? `minmax(${c.width}px,${c.grow}fr)` : `${c.width}px`)).join(" ");
  const total = columns.reduce((a, c) => a + c.width, 0);
  return (
    <div className="relative min-h-0 overflow-auto rounded-[4px] border border-line bg-panel" role="grid" aria-label={label} aria-multiselectable>
      <div style={{ minWidth: total }}>
        <div className="sticky top-0 z-10 grid border-b border-line bg-panel" style={{ gridTemplateColumns: template }} role="row">
          {columns.map((c) => (
            <button
              key={c.id}
              type="button"
              role="columnheader"
              aria-sort={sort?.column === c.id ? (sort.desc ? "descending" : "ascending") : "none"}
              title={c.title ?? "Sort: descending, ascending, off"}
              className={cn(
                "flex h-[26px] items-center gap-1 truncate px-2 text-[11px] font-normal whitespace-nowrap text-faint hover:text-text",
                c.right && "justify-end",
                sort?.column === c.id && "text-text",
              )}
              onClick={() => onSort(c.id)}
            >
              {c.label}
              {sort?.column === c.id && <span className="text-accent">{sort.desc ? "↓" : "↑"}</span>}
            </button>
          ))}
        </div>
        {head && (
          <div className="grid border-b border-line bg-raise font-medium" style={{ gridTemplateColumns: template }} role="row">
            {head.map((h, i) => (
              <span key={i} className={cn("mono h-[23px] truncate px-2 text-[11.5px] leading-[23px] text-text", columns[i]?.right && "text-right")}>
                {h}
              </span>
            ))}
          </div>
        )}
        {shown.map((r) => {
          const on = picked.includes(r.key);
          return (
            <div
              key={r.key}
              role="row"
              aria-selected={on}
              data-key={r.key}
              className={cn("grid cursor-pointer border-b border-line/60 hover:bg-raise/50", on && "bg-accent/12 hover:bg-accent/16")}
              style={{ gridTemplateColumns: template }}
              onClick={(e) => {
                onPicked(pickRows(picked, order, r.key, anchor, { ctrl: e.ctrlKey || e.metaKey, shift: e.shiftKey }));
                if (!e.shiftKey) setAnchor(r.key);
              }}
              onDoubleClick={() => onOpen(r.key)}
              onContextMenu={(e) => {
                if (!menu) return;
                e.preventDefault();
                if (!on) onPicked([r.key]);
                setMenuAt({ x: e.clientX, y: e.clientY });
              }}
            >
              {columns.map((c) => (
                <span
                  key={c.id}
                  role="gridcell"
                  className={cn("mono h-[23px] truncate px-2 text-[11.5px] leading-[23px] text-dim", c.right && "text-right", c.className?.(r))}
                >
                  {c.render(r)}
                </span>
              ))}
            </div>
          );
        })}
      </div>
      {menu && (
        <DropdownMenu open={!!menuAt} onOpenChange={(o) => !o && setMenuAt(null)} modal={false}>
          <DropdownMenuTrigger asChild>
            <span className="fixed h-0 w-0" style={{ left: menuAt?.x ?? 0, top: menuAt?.y ?? 0 }} />
          </DropdownMenuTrigger>
          <DropdownMenuContent align="start">
            {menu.map((m, i) =>
              m === "separator" ? (
                <DropdownMenuSeparator key={i} />
              ) : (
                <DropdownMenuItem key={m.label} onSelect={m.run}>
                  {m.label}
                </DropdownMenuItem>
              ),
            )}
          </DropdownMenuContent>
        </DropdownMenu>
      )}
    </div>
  );
}

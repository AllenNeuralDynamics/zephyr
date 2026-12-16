// A run's scores per test group or per clip, sortable by any column (scores only: what
// to make of them is the user's call).
import { ArrowDown, ArrowUp } from "lucide-react";
import { useMemo, useState } from "react";
import { Name } from "@/components/Name";
import { distinctKeep, formatValue } from "@/lib/format";
import type { RunScores } from "@/lib/types";
import { cn } from "@/lib/utils";

export type ScoreRow = { key: string; text: Record<string, string | number | null>; values: Record<string, number | null> };
type Column = { id: string; label: string; numeric: boolean; text?: boolean };

/** Rows sorted by *column* (text or value), missing values last either way. */
export function sortRows(rows: ScoreRow[], column: string, descending: boolean, text: boolean): ScoreRow[] {
  const value = (r: ScoreRow) => (text ? r.text[column] : r.values[column]);
  return [...rows].sort((a, b) => {
    const x = value(a);
    const y = value(b);
    if (x === null || x === undefined) return y === null || y === undefined ? 0 : 1;
    if (y === null || y === undefined) return -1;
    const c = typeof x === "number" && typeof y === "number" ? x - y : String(x).localeCompare(String(y), "en", { numeric: true });
    return descending ? -c : c;
  });
}

export function ScoreTable({
  scores,
  by,
  selected,
  onSelect,
}: {
  scores: RunScores;
  by: "groups" | "clips";
  selected?: string | null;
  onSelect?: (key: string) => void;
}) {
  const [sort, setSort] = useState<{ column: string; descending: boolean } | null>(null);
  const columns: Column[] = [
    ...(by === "groups"
      ? [
          { id: "group", label: "group", numeric: false, text: true },
          { id: "recordings", label: "recordings", numeric: true, text: true },
        ]
      : [
          { id: "group", label: "group", numeric: false, text: true },
          { id: "clip", label: "clip", numeric: false, text: true },
        ]),
    ...scores.measures.map((m) => ({ id: m.name, label: m.label, numeric: true })),
  ];
  const rows = useMemo<ScoreRow[]>(
    () =>
      by === "groups"
        ? scores.groups.map((g) => ({ key: g.name, text: { group: g.name, recordings: g.recordings }, values: g.summary }))
        : scores.clips.map((c, i) => ({ key: c.clip_id ?? `#${i}`, text: { group: c.group, clip: c.clip_id }, values: c.values })),
    [scores, by],
  );
  // Clip ids share a long start (a folder, a subject, a date): cut each from where they differ.
  const clipKeep = useMemo(() => distinctKeep(scores.clips.map((c) => c.clip_id ?? "")), [scores]);
  const shown = sort ? sortRows(rows, sort.column, sort.descending, !!columns.find((c) => c.id === sort.column)?.text) : rows;
  const template = `${by === "groups" ? "minmax(150px,2fr) 84px" : "minmax(130px,1.4fr) minmax(150px,2fr)"} repeat(${scores.measures.length}, minmax(72px, 1fr))`;

  return (
    <div className="grid h-full min-h-0 grid-rows-[auto_minmax(0,1fr)] overflow-hidden rounded-md border border-line">
      <div role="row" className="grid border-b border-line bg-panel text-[11.5px] text-dim" style={{ gridTemplateColumns: template }}>
        {columns.map((c) => {
          const on = sort?.column === c.id;
          return (
            <button
              key={c.id}
              type="button"
              role="columnheader"
              aria-sort={on ? (sort!.descending ? "descending" : "ascending") : "none"}
              onClick={() =>
                setSort((s) =>
                  s?.column === c.id ? { column: c.id, descending: !s.descending } : { column: c.id, descending: c.numeric && !c.text },
                )
              }
              className={cn(
                "flex min-w-0 items-center gap-1 px-2 py-1 hover:text-text",
                c.numeric && "justify-end",
                on && "text-text",
              )}
            >
              <span className="truncate">{c.label}</span>
              {on && (sort!.descending ? <ArrowDown size={11} /> : <ArrowUp size={11} />)}
            </button>
          );
        })}
      </div>
      <div role="table" aria-label={by === "groups" ? "Scores by test group" : "Scores by clip"} className="min-h-0 overflow-y-auto">
        {shown.map((r) => (
          <div
            key={r.key}
            role="row"
            aria-selected={onSelect ? r.key === selected : undefined}
            onClick={onSelect ? () => onSelect(r.key) : undefined}
            className={cn(
              "grid border-b border-line/60 text-[12px] last:border-b-0",
              onSelect && "cursor-pointer hover:bg-raise/60",
              r.key === selected && "bg-raise",
            )}
            style={{ gridTemplateColumns: template }}
          >
            {columns.map((c) => (
              <span
                key={c.id}
                role="cell"
                className={cn("min-w-0 truncate px-2 py-[3px]", c.numeric ? "mono text-right" : c.id === "clip" ? "mono" : "mono text-dim")}
                title={c.text ? String(r.text[c.id] ?? "") : undefined}
              >
                {c.id === "clip" && r.text.clip ? (
                  <Name text={String(r.text.clip)} keep={clipKeep} />
                ) : c.text ? (
                  (r.text[c.id] ?? "")
                ) : (
                  formatValue(r.values[c.id] ?? null)
                )}
              </span>
            ))}
          </div>
        ))}
      </div>
    </div>
  );
}

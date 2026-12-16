// The Editor's Spans tab: the video's exclude spans, then its include spans, each in start
// order. Click one to look at it, double-click its start or end to type it, pick several
// (Ctrl, Shift) and delete them; add a span over the middle of the view.
import { useState } from "react";
import type { Spans } from "@/lib/types";
import { cn } from "@/lib/utils";
import { Button } from "../ui/button";
import { COLOURS } from "./LabelTracks";
import { parseSeconds, pickRows } from "./logic";

type Kind = "exclude" | "include";
export type SpanRow = { id: string; kind: Kind; index: number; start: number; end: number };

export function spanRows(spans: Spans | undefined): SpanRow[] {
  if (!spans) return [];
  return (["exclude", "include"] as const).flatMap((kind) =>
    spans[kind].map(([start, end], index) => ({ id: `${kind}:${index}`, kind, index, start, end })),
  );
}

function Edit({ value, onDone }: { value: number; onDone: (v: number | null) => void }) {
  const [text, setText] = useState(value.toFixed(3));
  return (
    <input
      autoFocus
      aria-label="Seconds"
      className="mono h-[18px] w-full min-w-0 rounded-[3px] border border-accent bg-bg px-1 text-right text-[11px] text-text outline-none"
      value={text}
      onChange={(e) => setText(e.target.value)}
      onFocus={(e) => e.currentTarget.select()}
      onBlur={() => onDone(parseSeconds(text))}
      onKeyDown={(e) => {
        if (e.key === "Enter") onDone(parseSeconds(text));
        else if (e.key === "Escape") onDone(null);
        else return;
        e.preventDefault();
        e.stopPropagation();
      }}
    />
  );
}

export function SpanTable({
  spans,
  onLook,
  onMove,
  onDelete,
  onAdd,
}: {
  spans: Spans | undefined;
  onLook: (t: number) => void;
  onMove: (kind: Kind, index: number, start: number, end: number) => void;
  onDelete: (rows: { kind: Kind; index: number }[]) => void;
  onAdd: (kind: Kind) => void;
}) {
  const rows = spanRows(spans);
  const [picked, setPicked] = useState<string[]>([]);
  const [anchor, setAnchor] = useState<string | null>(null);
  const [editing, setEditing] = useState<{ id: string; side: 0 | 1 } | null>(null);
  const order = rows.map((r) => r.id);
  const live = picked.filter((id) => order.includes(id));
  const commit = (r: SpanRow, side: 0 | 1, v: number | null) => {
    setEditing(null);
    if (v === null || v === (side ? r.end : r.start)) return;
    onMove(r.kind, r.index, side ? r.start : v, side ? v : r.end);
  };
  return (
    <div className="grid min-h-0 grid-rows-[auto_minmax(0,1fr)_auto]">
      <div className="mono grid grid-cols-[1fr_1fr_1fr_58px] gap-x-2 border-b border-line px-2.5 py-[3px] text-[10.5px] text-faint">
        <span className="text-right">start (s)</span>
        <span className="text-right">end (s)</span>
        <span className="text-right">length (s)</span>
        <span>kind</span>
      </div>
      <div
        role="grid"
        aria-label="Spans"
        tabIndex={0}
        data-own-keys=""
        className="min-h-0 overflow-y-auto outline-none"
        onKeyDown={(e) => {
          if ((e.key === "Delete" || e.key === "Backspace") && live.length && !editing) {
            e.preventDefault();
            e.stopPropagation();
            onDelete(rows.filter((r) => live.includes(r.id)));
            setPicked([]);
          }
        }}
      >
        {rows.map((r) => {
          const on = live.includes(r.id);
          return (
            <div
              key={r.id}
              role="row"
              aria-selected={on}
              className={cn("mono grid h-[21px] cursor-pointer grid-cols-[1fr_1fr_1fr_58px] items-center gap-x-2 px-2.5 text-[11px] text-dim hover:bg-raise/60", on && "bg-raise text-text")}
              onClick={(e) => {
                setPicked(pickRows(live, order, r.id, anchor, { ctrl: e.ctrlKey || e.metaKey, shift: e.shiftKey }));
                if (!e.shiftKey) setAnchor(r.id);
                onLook((r.start + r.end) / 2);
              }}
            >
              {([0, 1] as const).map((side) =>
                editing?.id === r.id && editing.side === side ? (
                  <Edit key={side} value={side ? r.end : r.start} onDone={(v) => commit(r, side, v)} />
                ) : (
                  <span
                    key={side}
                    className="text-right"
                    title={`Double-click to type the ${side ? "end" : "start"}`}
                    onDoubleClick={(e) => {
                      e.stopPropagation();
                      setEditing({ id: r.id, side });
                    }}
                  >
                    {(side ? r.end : r.start).toFixed(3)}
                  </span>
                ),
              )}
              <span className="text-right">{(r.end - r.start).toFixed(3)}</span>
              <span style={{ color: COLOURS[r.kind] }}>{r.kind}</span>
            </div>
          );
        })}
        {!rows.length && <p className="m-0 px-2.5 py-2 text-[11.5px] text-faint">No spans: X on the traces starts and ends one</p>}
      </div>
      <div className="grid gap-1 border-t border-line px-2 py-1.5">
        <div className="grid grid-cols-3 gap-1">
          <Button size="sm" className="px-1" aria-label="Add exclude span" title="An exclude span over the middle of the view; then type its start and end" onClick={() => onAdd("exclude")}>
            + Exclude
          </Button>
          <Button size="sm" className="px-1" aria-label="Add include span" title="An include span (a good stretch) over the middle of the view" onClick={() => onAdd("include")}>
            + Include
          </Button>
          <Button
            size="sm"
            className="px-1"
            disabled={!live.length}
            aria-label="Delete selected spans"
            title="Delete the spans picked (Delete)"
            onClick={() => {
              onDelete(rows.filter((r) => live.includes(r.id)));
              setPicked([]);
            }}
          >
            Delete
          </Button>
        </div>
        <span className="text-[10.5px] text-faint">double-click a start or end to type it</span>
      </div>
    </div>
  );
}

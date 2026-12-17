// The Selection tab: the quick path through a whole list.
// Auto gives every video the default detector; the suggestions score every video in
// rolling windows and suggest a mark and spans, shown with their scores beside the
// video's own mark; they change nothing until applied, and never a reviewed video.
import { ChevronDown, ChevronRight } from "lucide-react";
import { useRef, useState } from "react";
import { Name } from "@/components/Name";
import { distinctKeep } from "@/lib/format";
import type { Labels, Suggestions } from "@/lib/types";
import { cn, leaveField } from "@/lib/utils";
import {
  applySuggestions,
  auto,
  clearSpans,
  mark,
  openInEditor,
  review,
  runSuggestions,
  save,
  useLabels,
} from "@/stores/labels";
import { Button } from "../ui/button";
import { type Column, DataTable } from "./DataTable";
import { field } from "./DetectorCard";
import { cell, nextSort, type Sort, sortKeys, videos as videosText } from "./logic";
import { Bar, markMenu } from "./MethodsTab";
import { MarkChip } from "./VideoList";

type Suggestion = Suggestions["rows"][number];
type Row = { key: string; name: string; selection: Labels["videos"][number]["selection"]; reviewed: boolean; s: Suggestion | null };

export function SelectionTab({ labels, suggestions }: { labels: Labels; suggestions: Suggestions | null }) {
  const picked = useLabels((s) => s.selectionPicked);
  const thresholds = useLabels((s) => s.thresholds);
  const busy = useLabels((s) => s.busy);
  const [open, setOpen] = useState(false);
  // Each threshold's text when it was focused: what Escape puts back.
  const before = useRef<Record<string, string>>({});
  const [sort, setSort] = useState<Sort>(null);
  const byKey = new Map(suggestions?.rows.map((r) => [r.key, r]) ?? []);
  const rows: Row[] = labels.videos.map((v) => ({ key: v.key, name: v.name, selection: v.selection, reviewed: v.reviewed, s: byKey.get(v.key) ?? null }));
  const value = (r: Row, column: string) => {
    switch (column) {
      case "video":
        return r.name.toLowerCase();
      case "current":
        return ["null", "include", "exclude"].indexOf(r.selection ?? "null");
      case "reviewed":
        return r.reviewed ? 1 : 0;
      case "suggested":
        return r.s?.suggested ?? null;
      case "accepted_s":
        return r.s?.accepted_s ?? null;
      default:
        return (r.s?.[column as keyof Suggestion] as number | string | null | undefined) ?? null;
    }
  };
  const order = sortKeys(rows, sort, value);
  const keys = () => useLabels.getState().selectionPicked;
  const differs = (r: Row) => !!r.s && !r.reviewed && r.s.suggested !== (r.selection ?? "");
  const num = (id: keyof Suggestion, label: string, digits: number, scale = 1): Column<Row> => ({
    id,
    label,
    right: true,
    width: Math.max(62, Math.round(label.length * 6.6 + 22)),
    render: (r) => {
      const v = r.s?.[id];
      return typeof v === "number" ? cell(v / scale, digits) : "";
    },
  });
  const keep = distinctKeep(labels.videos.map((v) => v.name));
  const columns: Column<Row>[] = [
    { id: "video", label: "video", width: 220, grow: 1.6, render: (r) => <Name text={r.name} keep={keep} className="w-full" />, className: (r) => (r.selection === "exclude" ? "line-through text-faint" : "text-text") },
    { id: "current", label: "current", width: 84, render: (r) => <MarkChip selection={r.selection} /> },
    { id: "reviewed", label: "reviewed", width: 70, render: (r) => (r.reviewed ? "✓" : ""), className: () => "text-good text-center" },
    {
      id: "suggested",
      label: "suggested",
      width: 84,
      title: "The suggested mark (bold: not the video's mark, and the video not reviewed). Sort",
      render: (r) => (r.s ? r.s.suggested : ""),
      className: (r) => cn(r.s?.suggested === "include" ? "text-good" : "text-poor", differs(r) && "font-semibold"),
    },
    num("snr_db", "SNR (dB)", 2),
    num("consistency_z", "consistency z", 2),
    num("good_frac", "good time", 2),
    num("artifacts", "artifacts", 0),
    num("accepted_s", "accepted (min)", 2, 60),
    num("include_spans", "include spans", 0),
    { id: "reason", label: "reason", width: 200, grow: 2, render: (r) => r.s?.reason ?? "", className: () => "font-sans" },
  ];
  const gate = suggestions
    ? `${suggestions.snr_threshold === null ? "no dead-sensor mode" : `SNR gate ${suggestions.snr_threshold.toFixed(1)} dB`} · suggested include ${suggestions.include}, exclude ${suggestions.exclude}`
    : busy
      ? ""
      : "no suggestions yet";

  return (
    <div className="grid h-full min-h-0 grid-rows-[auto_auto_auto_minmax(0,1fr)_auto] gap-2 p-3">
      <Bar>
        <Button
          variant="primary"
          title={`${labels.default_detector.method} for every video, as the list's [events]; marks, spans and reviews are kept. Save writes it`}
          disabled={!!busy}
          onClick={() => void auto()}
        >
          Auto: the default detector for all
        </Button>
        <Button title="Score every video in rolling windows with the thresholds" disabled={!!busy} onClick={() => void runSuggestions()}>
          Run suggestions again
        </Button>
        <Button title="Write the suggested mark and spans into every video not reviewed; Save keeps them" disabled={!!busy || !suggestions} onClick={() => void applySuggestions()}>
          Apply suggestions to unreviewed videos
        </Button>
        <Button title="Write the marks, spans and detectors into the clip list (Ctrl+S)" onClick={() => void save()}>
          Save
        </Button>
        <Button variant="ghost" aria-expanded={open} onClick={() => setOpen(!open)}>
          {open ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
          Thresholds
        </Button>
        <span className="flex-1" />
        <span className="mono text-[11px] text-dim">{gate}</span>
      </Bar>
      {open ? (
        <div className="grid grid-cols-[repeat(auto-fill,minmax(190px,1fr))] gap-x-4 gap-y-1.5 rounded-[4px] border border-line bg-panel px-3 py-2">
          {labels.thresholds.map((t) => {
            const text = thresholds[t.name] ?? "";
            const bad = text.trim() !== "" && !Number.isFinite(Number(text));
            return (
              <label key={t.name} className="flex items-center justify-between gap-2 text-[11.5px] text-dim">
                {t.label}
                <input
                  aria-label={t.label}
                  aria-invalid={bad}
                  inputMode="decimal"
                  placeholder={String(t.default)}
                  className={cn(field, "w-[70px] flex-none")}
                  value={text}
                  onChange={(e) => useLabels.setState((s) => ({ thresholds: { ...s.thresholds, [t.name]: e.target.value } }))}
                  onFocus={() => (before.current[t.name] = text)}
                  onKeyDown={(e) =>
                    leaveField(e, {
                      commit: () => void runSuggestions(),
                      revert: () => useLabels.setState((s) => ({ thresholds: { ...s.thresholds, [t.name]: before.current[t.name] ?? text } })),
                    })
                  }
                />
              </label>
            );
          })}
        </div>
      ) : (
        <span className="text-[11px] text-faint">
          1. Auto sets the default detector for every video. 2. Check the suggestions below (bold: not the video's mark) and apply them. 3. Double-click a video to look at it in the
          Editor. 4. Save.
        </span>
      )}
      <Bar>
        <span className="mr-1 text-[11.5px] text-dim">Selected videos:</span>
        <Button size="sm" onClick={() => void mark(picked, "include")}>
          Include
        </Button>
        <Button size="sm" onClick={() => void mark(picked, "exclude")}>
          Exclude
        </Button>
        <Button size="sm" onClick={() => void mark(picked, null)}>
          Unset
        </Button>
        <Button size="sm" onClick={() => void review(picked, true)}>
          Reviewed
        </Button>
        <Button size="sm" onClick={() => void review(picked, false)}>
          Not reviewed
        </Button>
        <Button size="sm" onClick={() => void clearSpans("picked")}>
          Clear spans of selected
        </Button>
        <Button size="sm" onClick={() => void clearSpans("unreviewed")}>
          Clear spans of all unreviewed
        </Button>
        <span className="flex-1" />
        <span className="text-[11px] text-faint">{picked.length ? `${videosText(picked.length)} picked` : "no videos picked"}</span>
      </Bar>
      <DataTable
        label="Suggestions"
        columns={columns}
        rows={rows}
        order={order}
        sort={sort}
        onSort={(c) => {
          const next = nextSort(sort, c);
          setSort(next);
          useLabels.setState({ sorted: next ? sortKeys(rows, next, value) : null });
        }}
        picked={picked}
        onPicked={(k) => useLabels.setState({ selectionPicked: k })}
        onOpen={openInEditor}
        menu={markMenu(keys)}
      />
      <span className="truncate text-[10.5px] text-faint">
        suggestions score every video in rolling windows: good runs at least the min span long become include spans, bad windows exclude spans · reviewed videos are never changed ·
        double-click a video to view it
      </span>
    </div>
  );
}

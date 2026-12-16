// The Methods tab: a detector for the picked videos or for all, and one row per video
// with its mark, detector, parameters and numbers, their mean over the videos in use on
// top (the Qt page's Methods tab).
import { useState } from "react";
import { Name } from "@/components/Name";
import { distinctKeep } from "@/lib/format";
import type { LabelMetrics, LabelVideo, Labels } from "@/lib/types";
import {
  applyMany,
  clearSpans,
  mark,
  openInEditor,
  removeVideos,
  review,
  useLabels,
} from "@/stores/labels";
import { Button } from "../ui/button";
import { type Card, cardDetector, DetectorCard, pickMethod } from "./DetectorCard";
import { type Column, DataTable, type MenuItem } from "./DataTable";
import { cell, FLAGGED_METRICS, METRIC_COLUMNS, nextSort, type Sort, sortKeys, videos as videosText } from "./logic";
import { MarkChip } from "./VideoList";

type Row = LabelVideo & { m: Record<string, number | null> | null };

export const markMenu = (keys: () => string[]): MenuItem[] => [
  { label: "Include selected videos", run: () => void mark(keys(), "include") },
  { label: "Exclude selected videos", run: () => void mark(keys(), "exclude") },
  { label: "Unset the mark of selected videos", run: () => void mark(keys(), null) },
  "separator",
  { label: "Mark selected videos reviewed", run: () => void review(keys(), true) },
  { label: "Mark selected videos not reviewed", run: () => void review(keys(), false) },
];

export function Bar({ children }: { children: React.ReactNode }) {
  return <div className="flex min-w-0 flex-wrap items-center gap-1.5">{children}</div>;
}

export function MethodsTab({ labels, metrics }: { labels: Labels; metrics: LabelMetrics | null }) {
  const picked = useLabels((s) => s.methodsPicked);
  const analysis = useLabels((s) => s.analysis);
  const [sort, setSort] = useState<Sort>(null);
  const stored = useLabels((s) => s.methodsCard);
  const card: Card =
    stored ??
    (analysis
      ? pickMethod(labels.detectors, analysis.detector.method, analysis.detector)
      : pickMethod(labels.detectors, labels.default_detector.method, labels.default_detector));
  const setCard = (c: Card) => useLabels.setState({ methodsCard: c });
  const detector = cardDetector(labels.detectors, card);
  const byKey = new Map(metrics?.rows.map((r) => [r.key, r]) ?? []);
  const rows: Row[] = labels.videos.map((v) => ({ ...v, m: (byKey.get(v.key) as Record<string, number | null> | undefined) ?? null }));
  const value = (r: Row, column: string) => {
    if (column === "selection") return `${["null", "include", "exclude"].indexOf(r.selection ?? "null")}${r.reviewed ? 1 : 0}`;
    if (column === "video") return r.name.toLowerCase();
    if (column === "method") return r.method;
    if (column === "parameters") return r.changed;
    return r.m?.[column] ?? null;
  };
  const order = sortKeys(rows, sort, value);
  const keys = () => useLabels.getState().methodsPicked;

  const keep = distinctKeep(labels.videos.map((v) => v.name));
  const columns: Column<Row>[] = [
    {
      id: "selection",
      label: "selection",
      width: 92,
      render: (r) => (
        <span className="flex items-center gap-1">
          <MarkChip selection={r.selection} />
          {r.reviewed && <span className="text-good">✓</span>}
        </span>
      ),
    },
    {
      id: "video",
      label: "video",
      width: 220,
      grow: 1.6,
      render: (r) => (
        <>
          <span className="flex w-full min-w-0">
            {r.dirty && <span className="flex-none text-warn">●&nbsp;</span>}
            <Name text={r.name} keep={keep} />
          </span>
        </>
      ),
      className: (r) => (r.selection === "exclude" ? "line-through text-faint" : "text-text"),
    },
    { id: "method", label: "method", width: 150, grow: 1, render: (r) => r.method, className: (r) => (r.custom ? "text-accent" : "text-faint"), title: "Accent: its own detector; grey: the list's. Sort" },
    { id: "parameters", label: "parameters", width: 130, grow: 1, render: (r) => r.changed },
    ...METRIC_COLUMNS.map(
      (c): Column<Row> => ({
        id: c.name,
        label: c.label,
        right: true,
        width: Math.max(62, Math.round(c.label.length * 6.6 + 22)),
        render: (r) => cell(r.m?.[c.name], c.digits),
        className: (r) => (FLAGGED_METRICS.has(c.name) && (r.m?.[c.name] ?? 0) > 0 ? "text-poor" : undefined),
      }),
    ),
  ];
  const head = metrics
    ? [
        "",
        `mean of ${metrics.used} videos${metrics.excluded ? ` (${metrics.excluded} excluded)` : ""}`,
        "",
        "",
        ...METRIC_COLUMNS.map((c) => cell(metrics.mean[c.name], c.digits === 0 ? 1 : c.digits)),
      ]
    : ["", "computing…", "", "", ...METRIC_COLUMNS.map(() => "")];

  return (
    <div className="grid h-full min-h-0 grid-rows-[auto_auto_minmax(0,1fr)_auto] gap-2 p-3">
      <div className="rounded-[4px] border border-line bg-panel px-3 py-2">
        <DetectorCard schemas={labels.detectors} card={card} onCard={setCard} horizontal>
          <Button
            disabled={!detector || !picked.length}
            title="Give the picked videos this detector (Ctrl+Alt+Enter)"
            onClick={() => detector && void applyMany(detector, { keys: picked })}
          >
            Apply to selected
          </Button>
          <Button variant="primary" disabled={!detector} title="Give every video in use this detector (Ctrl+Shift+Enter)" onClick={() => detector && void applyMany(detector, { all: true })}>
            Apply to all
          </Button>
        </DetectorCard>
      </div>
      <Bar>
        <span className="mr-1 text-[11.5px] text-dim">Mark selected videos:</span>
        <Button size="sm" onClick={() => void mark(picked, "include")}>
          Include
        </Button>
        <Button size="sm" onClick={() => void mark(picked, "exclude")}>
          Exclude
        </Button>
        <Button size="sm" onClick={() => void mark(picked, null)}>
          Unset
        </Button>
        <span className="w-3" />
        <Button size="sm" onClick={() => void review(picked, true)}>
          Reviewed
        </Button>
        <Button size="sm" onClick={() => void review(picked, false)}>
          Not reviewed
        </Button>
        <span className="w-3" />
        <Button size="sm" variant="ghost" title="Clear every span of the picked videos" onClick={() => void clearSpans("picked")}>
          Clear spans
        </Button>
        <Button size="sm" variant="ghost" title="Remove the picked videos from the list (Del)" onClick={() => void removeVideos()}>
          Remove
        </Button>
        <span className="flex-1" />
        <span className="text-[11px] text-faint">
          {picked.length ? `${videosText(picked.length)} picked` : "no videos picked"}
          {metrics ? ` · ${metrics.took_s.toFixed(1)} s` : ""}
        </span>
      </Bar>
      <DataTable
        label="Videos and their detectors"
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
        onPicked={(k) => useLabels.setState({ methodsPicked: k })}
        onOpen={openInEditor}
        menu={markMenu(keys)}
        head={head}
      />
      <span className="truncate text-[10.5px] text-faint">
        top row: mean over the videos in use · accent method: its own setting, grey: the list's · click a header to sort (descending, ascending, off) · double-click a video to view it · right-click for marks
      </span>
    </div>
  );
}

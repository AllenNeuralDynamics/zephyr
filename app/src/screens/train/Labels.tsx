// The Train path's Labels step (app/PLAN.md, "The screens"): option B of
// design/labels-options.html, the label editor with everything visible. Its parts are
// in components/labels/, its state and requests in stores/labels.ts. One fixed window:
// only the lists and tables scroll.
import { useEffect, useRef, useState } from "react";
import { AddVideosDialog } from "@/components/labels/AddVideosDialog";
import { Editor } from "@/components/labels/Editor";
import { labelKey } from "@/components/labels/keys";
import { MethodsTab } from "@/components/labels/MethodsTab";
import { SelectionTab } from "@/components/labels/SelectionTab";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { useApp } from "@/store";
import { discard, type LabelsTab, loadLabels, save, setTab, statusText, useLabels } from "@/stores/labels";
import { useLists } from "@/stores/lists";

const TABS: { id: LabelsTab; label: string; key: string }[] = [
  { id: "editor", label: "Editor", key: "1" },
  { id: "methods", label: "Methods", key: "2" },
  { id: "selection", label: "Selection", key: "3" },
];

const HINTS = "Wheel: zoom · Shift+wheel: pan · drag: pan · Shift+drag: zoom to a range · X: exclude span start/end · I: include span · Shift+X or right-click: delete span · N/P: video";

function Work() {
  const busy = useLabels((s) => s.busy);
  const work = useLabels((s) => s.work);
  if (!busy) return null;
  const frac = work && work.total ? work.done / work.total : null;
  return (
    <span className="flex min-w-0 items-center gap-2 text-[11.5px] text-dim" role="status" aria-label="Working">
      <span className="relative h-[4px] w-[90px] flex-none overflow-hidden rounded-full bg-raise">
        <span
          className={cn("absolute inset-y-0 left-0 rounded-full bg-accent", frac === null && "w-1/3 animate-pulse")}
          style={frac === null ? undefined : { width: `${Math.round(frac * 100)}%` }}
        />
      </span>
      <span className="truncate">
        {work?.text ?? busy}…{work && work.total ? ` ${work.done} of ${work.total}` : ""}
      </span>
    </span>
  );
}

export function Labels() {
  const listName = useLists((s) => s.listName);
  const labels = useLabels((s) => s.labels);
  const failed = useLabels((s) => s.failed);
  const name = useLabels((s) => s.name);
  const tab = useLabels((s) => s.tab);
  const message = useLabels((s) => s.message);
  const metrics = useLabels((s) => s.metrics);
  const suggestions = useLabels((s) => s.suggestions);
  const status = useLabels((s) => statusText(s));
  const root = useApp((s) => s.project?.root);
  const [adding, setAdding] = useState(false);

  useEffect(() => {
    if (listName) void loadLabels(listName);
  }, [listName]);

  useEffect(() => {
    useApp.getState().setHints(status ? [status, HINTS] : [HINTS]);
  }, [status]);

  const keys = useRef<(e: KeyboardEvent) => void>(() => undefined);
  keys.current = (e) => {
    if (labelKey(e, { addVideos: () => setAdding(true) })) e.preventDefault();
  };
  useEffect(() => {
    const on = (e: KeyboardEvent) => keys.current(e);
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, []);

  if (!listName) return <Empty text="Choose a clip list in the menu bar" />;
  if (failed && name === listName)
    return (
      <Empty
        text={failed.reason === "no_sensor" ? "This list has no video with a sensor file: nothing to label" : failed.detail}
        poor={failed.reason !== "no_sensor"}
      />
    );
  if (!labels || name !== listName) return <Empty text="Reading the labels…" />;

  return (
    <section className="grid h-full min-h-0 grid-rows-[34px_minmax(0,1fr)]" aria-label="Labels">
      <header className="chrome flex min-w-0 items-center gap-2 border-b border-line bg-panel pr-2 pl-1.5">
        <div role="tablist" aria-label="Labels tabs" data-tour="labels-tabs" className="flex h-full items-end gap-0.5 self-stretch pt-1">
          {TABS.map((t) => (
            <button
              key={t.id}
              type="button"
              role="tab"
              aria-selected={tab === t.id}
              title={`${t.label} (Ctrl+${t.key} or Alt+${t.key})`}
              className={cn(
                "-mb-px h-[29px] rounded-t-[5px] border border-transparent px-3 text-[12.5px] text-dim hover:text-text",
                tab === t.id && "border-line border-b-bg bg-bg text-text",
              )}
              onClick={() => setTab(t.id)}
            >
              {t.label}
            </button>
          ))}
        </div>
        <span className="mono ml-2 min-w-0 truncate text-[11.5px] text-dim" title={labels.path}>
          {labels.name}.toml
        </span>
        {labels.modified ? (
          <span className="flex-none text-[11.5px] text-warn" title="Changes not yet written into the clip list">
            ● unsaved
            {labels.pending_events ? " (new [events])" : ""}
            {labels.added ? ` · ${labels.added} added` : ""}
            {labels.removed ? ` · ${labels.removed} removed` : ""}
          </span>
        ) : (
          <span className="flex-none text-[11.5px] text-faint">saved</span>
        )}
        <span className="min-w-0 flex-1 truncate text-right text-[11.5px] text-faint" aria-live="polite">
          {message}
        </span>
        <Work />
        <Button size="sm" variant="ghost" title="Add videos to the list (Ctrl+Shift+A)" onClick={() => setAdding(true)}>
          Add videos
        </Button>
        <Button size="sm" variant="ghost" disabled={!labels.modified} title="Drop the unsaved changes: the list as saved" onClick={() => void discard()}>
          Revert
        </Button>
        <Button size="sm" variant="primary" className="px-3" data-tour="labels-save" title="Write the marks, spans and detectors into the clip list (Ctrl+S)" onClick={() => void save()}>
          Save
        </Button>
      </header>
      <div className="min-h-0 min-w-0">
        {tab === "editor" && <Editor labels={labels} />}
        {tab === "methods" && <MethodsTab labels={labels} metrics={metrics} />}
        {tab === "selection" && <SelectionTab labels={labels} suggestions={suggestions} />}
      </div>
      <AddVideosDialog open={adding} onOpenChange={setAdding} start={root} known={labels.videos.map((v) => v.video ?? "")} />
    </section>
  );
}

function Empty({ text, poor = false }: { text: string; poor?: boolean }) {
  return (
    <section className="chrome grid h-full place-items-center">
      <p className={cn("m-0", poor ? "text-poor" : "text-dim")}>{text}</p>
    </section>
  );
}

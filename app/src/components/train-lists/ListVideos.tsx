import { LayoutGrid, List as ListIcon, RotateCw, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { confirm } from "@/components/ConfirmDialog";
import { type EditorSource, ListEditor, trainListSource } from "@/components/ListEditor";
import { Name } from "@/components/Name";
import { Bar, BarTitle } from "@/components/shell/Bar";
import { SidePanel } from "@/components/shell/SidePanel";
import { Button } from "@/components/ui/button";
import { Tooltip } from "@/components/ui/tooltip";
import { ApiError } from "@/lib/api";
import { checkList, prepareFrames, removeListVideos } from "@/lib/api/lists";
import { formatCount } from "@/lib/format";
import { runJob } from "@/lib/jobs";
import { refreshProject } from "@/lib/project";
import { clearSelection, type Mods, select, selectAll, selectedIn, setView, useSelection } from "@/lib/selection";
import type { BoxSet, Job, TrainVideoRow } from "@/lib/types";
import { cn, isTyping } from "@/lib/utils";
import { useApp } from "@/store";
import { openOnSnout, selectionKey, setCheck, useLists } from "@/stores/lists";
import { AddListVideos } from "./AddListVideos";
import { parseCheck, readJobLog, type RowCheck, rowCheck } from "./checks";
import { TrainVideoGrid, TrainVideoTable } from "./ListViews";
import { SensorMark } from "./SensorMark";
import { refreshSoon, useBoxSet } from "./useBoxSet";

const FOLDER_KEY = "zephyr.train-videos:";

/** "12 videos, 10 with a sensor, 4 sessions" (recordings in use; excluded ones said apart). */
function listLine(set: BoxSet): string {
  const used = set.videos.filter((v) => !v.excluded);
  const sensed = used.filter((v) => v.sensor).length;
  const sessions = new Set(used.map((v) => v.group)).size;
  const excluded = set.videos.length - used.length;
  const n = used.length;
  return (
    `${formatCount(n)} ${n === 1 ? "video" : "videos"}, ${formatCount(sensed)} with a sensor, ${formatCount(sessions)} ${sessions === 1 ? "session" : "sessions"}` +
    (excluded ? `, ${formatCount(excluded)} excluded` : "")
  );
}

/** Run Check files on a list and keep each clip's result; true when it ran to the end. */
async function runCheck(name: string): Promise<boolean> {
  const started = await checkList(name);
  return keepCheck(name, started.job);
}

/** Wait for a Check files job and keep each clip's result; true when it ran to the end. */
async function keepCheck(name: string, started: Job): Promise<boolean> {
  const job = await runJob(started);
  if (job.state !== "done") return false; // a list that does not load: the log opens
  const parsed = parseCheck(await readJobLog(job.id));
  setCheck(name, { ...parsed, at: Date.now() });
  return true;
}

/** The open Train list's videos: thumbnails or a list, add, remove, check, edit as text. */
export function ListVideos({ name }: { name: string }) {
  const root = useApp((s) => s.project?.root ?? "");
  const { set, failed, reload, adopt } = useBoxSet(name);
  const editing = useLists((s) => s.editing);
  const result = useLists((s) => s.checks[name]);
  const [adding, setAdding] = useState(false);
  const [busy, setBusy] = useState<null | "add" | "check" | "prepare">(null);
  const [panel, setPanel] = useState(false);
  const alive = useRef(true);
  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
    };
  }, []);

  const key = selectionKey(name);
  const order = useMemo(() => set?.videos.map((v) => v.key) ?? [], [set]);
  const selection = useSelection();
  const chosen = useMemo(() => selectedIn(selection, key, order), [selection, key, order]);
  const picked = useMemo(() => new Set(chosen), [chosen]);
  const pick = useCallback((k: string, mods: Mods) => select(key, order, k, mods), [key, order]);
  const all = chosen.length > 0 && chosen.length === order.length;

  const checks = useMemo(() => new Map<string, RowCheck | null>(set?.videos.map((v) => [v.key, rowCheck(result, v)]) ?? []), [set, result]);
  const refused = useMemo(() => set?.videos.filter((v) => (checks.get(v.key)?.files.length ?? 0) > 0) ?? [], [set, checks]);
  const unchecked = set?.videos.filter((v) => !v.excluded && !checks.get(v.key)).length ?? 0;

  useEffect(() => {
    if (!set || editing) return;
    useApp.getState().setHints([listLine(set), "Click to select (Shift, Ctrl: more), double-click to open on Snout, Delete to remove"]);
  }, [set, editing]);

  const removeKeys = async (keys: string[], stems: string[]) => {
    const n = keys.length;
    const answer = await confirm({
      title: n === 1 ? `Take ${stems[0]} out of this list?` : `Take ${formatCount(n)} videos out of this list?`,
      detail: "Only the list changes: the video files, their sensor files and their frames stay where they are.",
      confirmLabel: n === 1 ? "Remove 1 video" : `Remove ${formatCount(n)} videos`,
      danger: true,
    });
    if (answer !== "confirm") return;
    try {
      adopt(await removeListVideos(name, keys));
      clearSelection();
      refreshSoon(0);
    } catch (e) {
      useApp.getState().setNotice(e instanceof ApiError ? e.detail : "Could not remove the videos");
    }
  };
  const removeOne = (v: TrainVideoRow) => void removeKeys([v.key], [v.stem]);
  const removeChosen = () => {
    if (!chosen.length || all || !set) return;
    const stems = set.videos.filter((v) => picked.has(v.key)).map((v) => v.stem);
    void removeKeys(chosen, stems);
  };

  const onAdded = async (job: Job, folder: string) => {
    setAdding(false);
    setBusy("add");
    try {
      localStorage.setItem(FOLDER_KEY + root, folder);
    } catch {
      // The dialog then starts at home next time.
    }
    try {
      await runJob(job);
      await reload();
      await refreshProject();
    } finally {
      if (alive.current) setBusy(null);
    }
  };

  const check = async () => {
    if (busy) return;
    setBusy("check");
    try {
      if (await runCheck(name)) {
        const now = useLists.getState().checks[name];
        if (now && set && set.videos.some((v) => (rowCheck(now, v)?.files.length ?? 0) > 0)) setPanel(true);
      }
    } catch (e) {
      useApp.getState().setNotice(e instanceof ApiError ? e.detail : "Could not check the files");
    } finally {
      if (alive.current) setBusy(null);
    }
  };

  const prepare = async () => {
    setBusy("prepare");
    try {
      const job = await runJob((await prepareFrames(name)).job);
      if (job.state === "done") await reload();
    } catch (e) {
      useApp.getState().setNotice(e instanceof ApiError ? e.detail : "Could not read the frames");
    } finally {
      if (alive.current) setBusy(null);
    }
  };

  // Keys: Ctrl+A selects every video, Escape clears, Delete removes the selected.
  const keys = useRef<(e: KeyboardEvent) => void>(() => undefined);
  keys.current = (e) => {
    if (editing || adding || isTyping(e) || !set) return;
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "a") selectAll(key, order);
    else if (e.key === "Escape" && chosen.length) clearSelection();
    else if ((e.key === "Delete" || e.key === "Backspace") && chosen.length) removeChosen();
    else return;
    e.preventDefault();
  };
  useEffect(() => {
    const on = (e: KeyboardEvent) => keys.current(e);
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, []);

  if (editing) {
    const base = trainListSource(name, {
      onSaved: async () => {
        await reload();
        await refreshProject();
      },
      onClose: () => useLists.setState({ editing: false }),
      closeTitle: "Back to the videos",
    });
    // The editor runs the job and opens its log; its result is also kept per video.
    const source: EditorSource = {
      ...base,
      check: async () => {
        const started = await checkList(name);
        void keepCheck(name, started.job).catch(() => undefined);
        return started;
      },
    };
    return <ListEditor source={source} />;
  }

  let start: string | undefined;
  try {
    start = localStorage.getItem(FOLDER_KEY + root) ?? undefined;
  } catch {
    start = undefined;
  }
  const toEdit = () => useLists.setState({ editing: true });

  return (
    <section className="grid h-full grid-rows-[42px_minmax(0,1fr)]">
      <Bar>
        <BarTitle>Videos in this list</BarTitle>
        {set &&
          (chosen.length ? (
            <span className="min-w-0 truncate text-dim">
              <span className="mono text-text">{formatCount(chosen.length)}</span> selected
            </span>
          ) : (
            <span className="min-w-0 truncate text-dim" title={listLine(set)}>
              {listLine(set)}
            </span>
          ))}
        {result && refused.length > 0 && (
          <Button size="sm" variant="ghost" className="text-poor hover:text-poor" aria-pressed={panel} onClick={() => setPanel((p) => !p)} title="What Check files would refuse, and why">
            {refused.length} refused
          </Button>
        )}
        {result && refused.length === 0 && unchecked === 0 && (
          <span className="text-[11.5px] whitespace-nowrap text-good" title={result.summary ?? undefined}>
            files ok
          </span>
        )}
        {result && refused.length === 0 && unchecked > 0 && (
          // Videos added since the last check: its "ok" does not speak for them.
          <span className="text-[11.5px] whitespace-nowrap text-dim" title="Videos added since the last Check files">
            {unchecked} not checked
          </span>
        )}
        <span className="flex-1" />
        {chosen.length > 0 && (
          <Tooltip content={all ? "A list keeps one video at least" : null} side="bottom">
            <span tabIndex={all ? 0 : undefined}>
              <Button variant="danger" disabled={all} onClick={removeChosen} title="Take them out of the list (Delete)">
                {chosen.length === 1 ? "Remove 1 video" : `Remove ${formatCount(chosen.length)} videos`}
              </Button>
            </span>
          </Tooltip>
        )}
        <div role="radiogroup" aria-label="Show videos as" className="flex">
          {(
            [
              ["grid", "Thumbnails", LayoutGrid],
              ["list", "List", ListIcon],
            ] as const
          ).map(([id, label, Icon]) => (
            <Button
              key={id}
              size="icon"
              variant="ghost"
              role="radio"
              aria-checked={selection.view === id}
              aria-label={label}
              title={label}
              className={cn(selection.view === id && "text-accent")}
              onClick={() => setView(id)}
            >
              <Icon size={15} />
            </Button>
          ))}
        </div>
        <Button size="icon" variant="ghost" aria-label="Reload" title="Read the list again, as saved on the server" onClick={() => void reload()}>
          <RotateCw size={14} />
        </Button>
        <Button variant="ghost" onClick={toEdit} title="The list as text" data-tour="train-list-edit">
          Edit as text
        </Button>
        <Button data-tour="train-list-check" disabled={!set || !!busy} onClick={() => void check()} title="Read every file the list names and say what training would refuse (clips check)">
          {busy === "check" ? "Checking…" : "Check files"}
        </Button>
        <Button disabled={!set || !!busy} onClick={() => setAdding(true)}>
          {busy === "add" ? "Adding videos…" : "Add videos"}
        </Button>
        <Button variant="primary" disabled={!set || set.total === 0} title="Place the snout crops" onClick={() => useApp.getState().go("train-snout")}>
          Continue
        </Button>
      </Bar>
      {failed ? (
        <div className="chrome grid place-items-center content-center gap-3 p-6 text-center">
          {failed.reason === "not_prepared" ? (
            <>
              <span className="text-dim">The videos' frames are not read yet</span>
              <Button variant="primary" disabled={!!busy} onClick={() => void prepare()}>
                {busy === "prepare" ? "Reading frames…" : "Read the frames"}
              </Button>
            </>
          ) : (
            <>
              <pre className="mono m-0 max-w-[640px] text-[11.5px] whitespace-pre-wrap text-poor">{failed.detail}</pre>
              <Button onClick={toEdit}>Edit as text</Button>
            </>
          )}
        </div>
      ) : set ? (
        selection.view === "list" ? (
          <TrainVideoTable set={set} checks={checks} selected={picked} onPick={pick} onOpen={(v) => openOnSnout(v.key)} />
        ) : (
          <TrainVideoGrid set={set} checks={checks} selected={picked} onPick={pick} onOpen={(v) => openOnSnout(v.key)} onRemove={removeOne} />
        )
      ) : (
        <div />
      )}
      {set && <AddListVideos open={adding} onOpenChange={setAdding} set={set} start={start} onStarted={(job, folder) => void onAdded(job, folder)} />}
      {set && result && (
        <SidePanel open={panel}>
          <CheckPanel set={set} checks={checks} summary={result.summary} onClose={() => setPanel(false)} onPick={(k) => select(key, order, k)} />
        </SidePanel>
      )}
    </section>
  );
}

/** Check files' result: what training would refuse, video by video, and why. */
function CheckPanel({
  set,
  checks,
  summary,
  onClose,
  onPick,
}: {
  set: BoxSet;
  checks: Map<string, RowCheck | null>;
  summary: string | null;
  onClose: () => void;
  onPick: (key: string) => void;
}) {
  const refused = set.videos.filter((v) => (checks.get(v.key)?.files.length ?? 0) > 0);
  const unchecked = set.videos.filter((v) => !v.excluded && !checks.get(v.key)).length;
  return (
    <div className="grid gap-3">
      <div className="flex items-start gap-2">
        <div className="grid flex-1 gap-0.5">
          <h3 className="m-0 text-[12.5px] font-semibold">Check files</h3>
          <span className="text-[11.5px] text-dim">
            {refused.length ? `${refused.length} would be refused` : "Nothing would be refused"}
            {summary ? ` · ${summary}` : ""}
          </span>
          {unchecked > 0 && <span className="text-[11.5px] text-faint">{unchecked} added since: check again</span>}
        </div>
        <Button size="icon" variant="ghost" aria-label="Close" className="h-[22px] w-[22px]" onClick={onClose}>
          <X size={13} />
        </Button>
      </div>
      <ul aria-label="Refused" className="m-0 grid list-none gap-2.5 p-0">
        {refused.map((v) => (
          <li key={v.key}>
            <button
              type="button"
              className="grid w-full cursor-pointer gap-1 border-0 bg-transparent p-0 text-left text-text"
              onClick={() => onPick(v.key)}
              title={v.video}
            >
              <span className="flex min-w-0 items-center gap-1.5">
                <SensorMark sensor={v.sensor} />
                <Name text={v.stem} keep={14} className="flex-1" />
              </span>
              {checks.get(v.key)!.files.map((p, i) => (
                <span key={i} className="pl-[18px] text-[11.5px] leading-snug break-words text-poor">
                  {p}
                </span>
              ))}
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}

import { lazy, Suspense, useCallback, useEffect, useRef, useState } from "react";
import { confirm, type ConfirmOptions } from "@/components/ConfirmDialog";
import { Bar, BarTitle } from "@/components/shell/Bar";
import { Button } from "@/components/ui/button";
import { Tooltip } from "@/components/ui/tooltip";
import { ApiError, checkFiles, readList, saveList } from "@/lib/api";
import { checkList, readTrainList, saveTrainList } from "@/lib/api/lists";
import { runJob } from "@/lib/jobs";
import { closeListEditor, isDirty, setDraft, useListEditor } from "@/lib/listDraft";
import { errorLine } from "@/lib/tomlError";
import type { Job, JobStarted, ListSaved } from "@/lib/types";
import { useApp } from "@/store";

/** CodeMirror and its TOML mode, fetched the first time a list is edited. */
const TomlEditor = lazy(() => import("./TomlEditor"));

/** "2 predicted videos changed: a, b. Predict them again to match." */
export function outdatedNotice(stems: string[]): string | null {
  if (!stems.length) return null;
  const shown = stems.length > 3 ? `${stems.slice(0, 3).join(", ")} and ${stems.length - 3} more` : stems.join(", ");
  const one = stems.length === 1;
  return `${stems.length} predicted ${one ? "video" : "videos"} changed: ${shown}. Predict ${one ? "it" : "them"} again to match.`;
}

/** A file's text and the version a save names. */
export type EditorText = { text: string; version: string };
/** What a save answers: the text and version saved, and anything else the route gives. */
export type EditorSaved = EditorText & { outdated?: string[]; job?: Job | null };
export type EditorSave = { text: string; version: string; overwrite?: boolean; replace?: boolean };

/**
 * What the text editor edits: a set's list, a Train clip list, an experiment. It loads,
 * saves, and names the `409` reasons it answers (the file changed on disk since read;
 * optionally, an existing file replaced only when the user says so).
 */
export type EditorSource = {
  /** The draft's key in `useListEditor` (a set's list: the set's name). */
  key: string;
  /** The bar's title: "Edit the list". */
  title: string;
  /** The file, as the bar shows it: "predictions/2024-06/videos.toml". */
  shown: string;
  /** "list", "experiment": in the asks. */
  what: string;
  read: () => Promise<EditorText>;
  save: (body: EditorSave) => Promise<EditorSaved>;
  /** The `409` reason of a file changed on disk since it was read: asks Overwrite / Load that one. */
  changed: string;
  /** The `409` reason asking before an existing file is replaced, and the question; repeated with `replace`. */
  replace?: { reason: string; ask: (e: ApiError) => ConfirmOptions };
  /** "Check files" (a job, its output in the log); absent: no button. */
  check?: () => Promise<JobStarted>;
  /** The file on the server changed (saved here). */
  onSaved?: (saved: EditorSaved) => void | Promise<void>;
  /** Close the editor (asked about unsaved text first; the draft is dropped). */
  onClose: () => void;
  /** Close's tooltip: where it goes back to. */
  closeTitle?: string;
  /** One short line in the bar, in warn: "2 runs trained from it". */
  note?: string | null;
};

/** A set's clip list (`predictions/<name>/videos.toml`), as the Measure path edits it. */
export function setListSource(setName: string, onSaved: (saved: ListSaved) => void | Promise<void>): EditorSource {
  return {
    key: setName,
    title: "Edit the list",
    shown: `predictions/${setName}/videos.toml`,
    what: "list",
    read: () => readList(setName),
    save: (body) => saveList(setName, { text: body.text, version: body.version, ...(body.overwrite ? { overwrite: true } : {}) }),
    changed: "list_changed",
    check: () => checkFiles(setName),
    onSaved: (saved) => onSaved(saved as ListSaved),
    onClose: () => closeListEditor(setName),
    closeTitle: "Back to the videos",
  };
}

/** A Train clip list (`<project>/<name>.toml`); *onClose* goes back to where it was opened. */
export function trainListSource(
  name: string,
  { onSaved, onClose, closeTitle }: { onSaved?: (saved: ListSaved) => void | Promise<void>; onClose: () => void; closeTitle?: string },
): EditorSource {
  return {
    key: `train-list:${name}`,
    title: "Edit the list",
    shown: `${name}.toml`,
    what: "list",
    read: () => readTrainList(name),
    save: (body) => saveTrainList(name, { text: body.text, version: body.version, ...(body.overwrite ? { overwrite: true } : {}) }),
    changed: "list_changed",
    check: () => checkList(name),
    onSaved: onSaved && ((saved) => onSaved(saved as ListSaved)),
    onClose,
    closeTitle,
  };
}

export type ListEditorProps =
  | {
      setName: string;
      /** The list on the server changed (saved here): read the set again. */
      onSaved: (saved: ListSaved) => void | Promise<void>;
    }
  | { source: EditorSource };

/**
 * A file as text, with TOML highlighting: Save (refused with the loader's message when
 * it does not load, its line marked), Reload, Close, and Check files when the source has
 * it. A set's list by default (`setName`), or any `source`.
 */
export function ListEditor(props: ListEditorProps) {
  const setName = "setName" in props ? props.setName : null;
  const onSetSaved = "setName" in props ? props.onSaved : null;
  const latestSaved = useRef(onSetSaved);
  latestSaved.current = onSetSaved;
  const given = "source" in props ? props.source : null;
  const source: EditorSource =
    given ?? setListSource(setName!, (saved) => latestSaved.current?.(saved));
  const key = source.key;
  const src = useRef(source);
  src.current = source;

  const draft = useListEditor((s) => s.drafts[key]);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<null | "load" | "save" | "check">(null);
  const alive = useRef(true);
  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
    };
  }, []);
  const dirty = isDirty(draft);

  const load = useCallback(async () => {
    setBusy("load");
    try {
      const got = await src.current.read();
      setDraft(key, { text: got.text, base: got.text, version: got.version });
      if (alive.current) setError(null);
    } catch (e) {
      if (alive.current) setError(e instanceof ApiError ? e.detail : `Could not read the ${src.current.what}`);
    } finally {
      if (alive.current) setBusy(null);
    }
  }, [key]);

  useEffect(() => {
    if (!useListEditor.getState().drafts[key]) void load();
  }, [key, load]);

  useEffect(() => {
    useApp.getState().setHints([dirty ? "Not saved" : "Saved", "Ctrl+S to save"]);
  }, [dirty]);

  const discard = async (title: string) =>
    !dirty ||
    (await confirm({ title, detail: `Your changes to the ${source.what} are lost.`, confirmLabel: "Discard", danger: true })) ===
      "confirm";

  const save = async (asked: { overwrite?: boolean; replace?: boolean } = {}): Promise<void> => {
    const now = useListEditor.getState().drafts[key];
    if (!now || busy) return;
    const s = src.current;
    setBusy("save");
    let saved: EditorSaved;
    try {
      saved = await s.save({ text: now.text, version: now.version, ...asked });
    } catch (e) {
      if (alive.current) setBusy(null);
      if (e instanceof ApiError && e.status === 409 && e.reason === s.changed) {
        const answer = await confirm({
          title: `The ${s.what} changed on disk`,
          detail: "It was saved elsewhere since you opened it.",
          confirmLabel: "Overwrite it",
          alternativeLabel: "Load that one",
          danger: true,
        });
        if (answer === "confirm") return save({ ...asked, overwrite: true });
        if (answer === "alternative") return load();
        return;
      }
      if (e instanceof ApiError && e.status === 409 && s.replace && e.reason === s.replace.reason) {
        if ((await confirm(s.replace.ask(e))) === "confirm") return save({ ...asked, replace: true });
        return;
      }
      if (alive.current) setError(e instanceof ApiError ? e.detail : `Could not save the ${s.what}`);
      return;
    }
    // Keep typing made while it saved: only what was sent becomes the base.
    const after = useListEditor.getState().drafts[key];
    setDraft(key, { text: after?.text ?? saved.text, base: saved.text, version: saved.version });
    if (alive.current) {
      setError(null);
      setBusy(null);
    }
    const notice = outdatedNotice(saved.outdated ?? []);
    if (saved.job) await runJob(saved.job);
    await s.onSaved?.(saved);
    useApp.getState().setNotice(notice);
  };

  const reload = async () => {
    if (await discard("Discard your changes and reload?")) await load();
  };

  const close = async () => {
    if (!(await discard("Discard your changes?"))) return;
    setDraft(key, null);
    src.current.onClose();
  };

  const check = async () => {
    const run = src.current.check;
    if (!run) return;
    setBusy("check");
    try {
      const started = await run();
      useApp.getState().showJobLog(started.job.id);
      await runJob(started.job);
    } catch (e) {
      useApp.getState().setNotice(e instanceof ApiError ? e.detail : "Could not check the files");
    } finally {
      if (alive.current) setBusy(null);
    }
  };

  return (
    <section className="grid h-full grid-rows-[42px_minmax(0,1fr)]">
      <Bar>
        <BarTitle>{source.title}</BarTitle>
        <span className="mono min-w-0 truncate text-[11.5px] text-dim" title={source.shown}>
          {source.shown}
        </span>
        {dirty && <span className="text-[11.5px] whitespace-nowrap text-warn">not saved</span>}
        {source.note && <span className="text-[11.5px] whitespace-nowrap text-warn">{source.note}</span>}
        <span className="flex-1" />
        {source.check && (
          <Tooltip content={dirty ? "Save first: it reads the saved list" : "Read every file the list names (clips check)"} side="bottom">
            <span tabIndex={dirty ? 0 : undefined}>
              <Button disabled={dirty || !!busy || !draft} onClick={() => void check()}>
                {busy === "check" ? "Checking…" : "Check files"}
              </Button>
            </span>
          </Tooltip>
        )}
        <Button disabled={!!busy} onClick={() => void reload()} title={`Read the ${source.what} from the server again`}>
          Reload
        </Button>
        <Button variant="primary" disabled={!dirty || !!busy} onClick={() => void save()} title="Save (Ctrl+S)">
          {busy === "save" ? "Saving…" : "Save"}
        </Button>
        <Button variant="ghost" disabled={busy === "save"} onClick={() => void close()} title={source.closeTitle}>
          Close
        </Button>
      </Bar>
      <div className="grid min-h-0 grid-rows-[minmax(0,1fr)_auto] gap-2 p-3">
        <Suspense fallback={<div className="min-h-0 rounded-md border border-line bg-bg" aria-busy="true" />}>
          <TomlEditor
            label={`The ${source.what} as text`}
            disabled={!draft}
            value={draft?.text ?? ""}
            onChange={(text) => {
              const now = useListEditor.getState().drafts[key];
              if (now) setDraft(key, { ...now, text });
            }}
            onSave={() => {
              if (isDirty(useListEditor.getState().drafts[key])) void save();
            }}
            errorLine={errorLine(error)}
          />
        </Suspense>
        {error && (
          <pre
            role="alert"
            className="mono m-0 max-h-[30vh] overflow-auto rounded-md border border-poor bg-panel p-2 text-[11.5px] whitespace-pre-wrap text-poor"
          >
            {error}
          </pre>
        )}
      </div>
    </section>
  );
}

import { lazy, Suspense, useCallback, useEffect, useRef, useState } from "react";
import { confirm } from "@/components/ConfirmDialog";
import { Bar, BarTitle } from "@/components/shell/Bar";
import { Button } from "@/components/ui/button";
import { Tooltip } from "@/components/ui/tooltip";
import { ApiError, checkFiles, readList, saveList } from "@/lib/api";
import { runJob } from "@/lib/jobs";
import { closeListEditor, isDirty, setDraft, useListEditor } from "@/lib/listDraft";
import { errorLine } from "@/lib/tomlError";
import type { ListSaved } from "@/lib/types";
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

export type ListEditorProps = {
  setName: string;
  /** The list on the server changed (saved here): read the set again. */
  onSaved: (saved: ListSaved) => void | Promise<void>;
};

/**
 * The set's clip list (`predictions/<name>/videos.toml`) as text: Save (refused with the
 * loader's message when it does not load), Reload, and Check files on the saved list.
 */
export function ListEditor({ setName, onSaved }: ListEditorProps) {
  const draft = useListEditor((s) => s.drafts[setName]);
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
  const shown = `predictions/${setName}/videos.toml`;

  const load = useCallback(async () => {
    setBusy("load");
    try {
      const got = await readList(setName);
      setDraft(setName, { text: got.text, base: got.text, version: got.version });
      if (alive.current) setError(null);
    } catch (e) {
      if (alive.current) setError(e instanceof ApiError ? e.detail : "Could not read the list");
    } finally {
      if (alive.current) setBusy(null);
    }
  }, [setName]);

  useEffect(() => {
    if (!useListEditor.getState().drafts[setName]) void load();
  }, [setName, load]);

  useEffect(() => {
    useApp.getState().setHints([dirty ? "Not saved" : "Saved", "Ctrl+S to save"]);
  }, [dirty]);

  const discard = async (title: string) =>
    !dirty ||
    (await confirm({ title, detail: "Your changes to the list are lost.", confirmLabel: "Discard", danger: true })) === "confirm";

  const save = async (overwrite = false): Promise<void> => {
    const now = useListEditor.getState().drafts[setName];
    if (!now || busy) return;
    setBusy("save");
    let saved: ListSaved;
    try {
      saved = await saveList(setName, { text: now.text, version: now.version, ...(overwrite ? { overwrite } : {}) });
    } catch (e) {
      if (alive.current) setBusy(null);
      if (e instanceof ApiError && e.status === 409 && e.reason === "list_changed") {
        const answer = await confirm({
          title: "The list changed on disk",
          detail: "It was saved elsewhere since you opened it.",
          confirmLabel: "Overwrite it",
          alternativeLabel: "Load that one",
          danger: true,
        });
        if (answer === "confirm") return save(true);
        if (answer === "alternative") return load();
        return;
      }
      if (alive.current) setError(e instanceof ApiError ? e.detail : "Could not save the list");
      return;
    }
    // Keep typing made while it saved: only what was sent becomes the base.
    const after = useListEditor.getState().drafts[setName];
    setDraft(setName, { text: after?.text ?? saved.text, base: saved.text, version: saved.version });
    if (alive.current) {
      setError(null);
      setBusy(null);
    }
    const notice = outdatedNotice(saved.outdated);
    if (saved.job) await runJob(saved.job);
    await onSaved(saved);
    useApp.getState().setNotice(notice);
  };

  const reload = async () => {
    if (await discard("Discard your changes and reload?")) await load();
  };

  const close = async () => {
    if (await discard("Discard your changes?")) closeListEditor(setName);
  };

  const check = async () => {
    setBusy("check");
    try {
      const started = await checkFiles(setName);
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
        <BarTitle>Edit the list</BarTitle>
        <span className="mono min-w-0 truncate text-[11.5px] text-dim" title={shown}>
          {shown}
        </span>
        {dirty && <span className="text-[11.5px] whitespace-nowrap text-warn">not saved</span>}
        <span className="flex-1" />
        <Tooltip content={dirty ? "Save first: it reads the saved list" : "Read every file the list names (clips check)"} side="bottom">
          <span tabIndex={dirty ? 0 : undefined}>
            <Button disabled={dirty || !!busy || !draft} onClick={() => void check()}>
              {busy === "check" ? "Checking…" : "Check files"}
            </Button>
          </span>
        </Tooltip>
        <Button disabled={!!busy} onClick={() => void reload()} title="Read the list from the server again">
          Reload
        </Button>
        <Button variant="primary" disabled={!dirty || !!busy} onClick={() => void save()} title="Save (Ctrl+S)">
          {busy === "save" ? "Saving…" : "Save"}
        </Button>
        <Button variant="ghost" disabled={busy === "save"} onClick={() => void close()} title="Back to the videos">
          Close
        </Button>
      </Bar>
      <div className="grid min-h-0 grid-rows-[minmax(0,1fr)_auto] gap-2 p-3">
        <Suspense fallback={<div className="min-h-0 rounded-md border border-line bg-bg" aria-busy="true" />}>
          <TomlEditor
            label="The list as text"
            disabled={!draft}
            value={draft?.text ?? ""}
            onChange={(text) => {
              const now = useListEditor.getState().drafts[setName];
              if (now) setDraft(setName, { ...now, text });
            }}
            onSave={() => {
              if (isDirty(useListEditor.getState().drafts[setName])) void save();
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

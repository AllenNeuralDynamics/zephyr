// The Train path's clip lists (the Videos and Snout steps): which list is open, and
// whether Videos makes a new one. Owned by the Videos/Snout screens (components/train-lists/);
// add their state here, not to store.ts.
import { create } from "zustand";
import type { CheckResult } from "@/components/train-lists/checks";
import { isDirty, useListEditor } from "@/lib/listDraft";
import type { ListSummary, ProjectInfo } from "@/lib/types";
import { useApp } from "@/store";

const LIST_KEY = "zephyr.list:";

/** The list last used in this project (kept in localStorage), else the project's last list. */
export function rememberedList(project: ProjectInfo | null): string | null {
  if (!project) return null;
  let kept: string | null = null;
  try {
    kept = localStorage.getItem(LIST_KEY + project.root);
  } catch {
    kept = null;
  }
  if (kept && project.lists.some((l) => l.name === kept)) return kept;
  return project.lists.at(-1)?.name ?? null;
}

export type ListsState = {
  /** The open clip list (`ListSummary.name`), remembered per project. */
  listName: string | null;
  /** Videos shows the first-time flow (a new list) instead of the open list's videos. */
  newList: boolean;
  /** Videos shows the open list as text (its draft is `listDraft`'s, keyed `train-list:<name>`, as `trainListSource`). */
  editing: boolean;
  /** The last "Check files" of each list, by name (for this page's life). */
  checks: Record<string, CheckResult>;
  /** Lists whose crop size and frame the user agreed to change (asked once a visit to Snout). */
  resizeAgreed: Record<string, boolean>;
  /** The recording Snout opens on (a video opened from Videos), taken once read. */
  focus: string | null;
};

export const useLists = create<ListsState>()(() => ({
  listName: null,
  newList: false,
  editing: false,
  checks: {},
  resizeAgreed: {},
  focus: null,
}));

/** The selection store's key for a Train list's videos (apart from every set's). */
export const selectionKey = (name: string) => `list:${name}`;

/** Open a recording of the open list on Snout. */
export function openOnSnout(key: string): void {
  useLists.setState({ focus: key });
  useApp.getState().go("train-snout");
}

/** The key of a Train list's draft in the list editor's store (apart from a set's). */
export const draftKey = (name: string) => `train-list:${name}`;

export function setCheck(name: string, result: CheckResult | null): void {
  useLists.setState((s) => {
    const checks = { ...s.checks };
    if (result) checks[name] = result;
    else delete checks[name];
    return { checks };
  });
}

/** Open *name* (remembered for this project). */
export function setListName(name: string | null): void {
  const project = useApp.getState().project;
  if (project && name) {
    try {
      localStorage.setItem(LIST_KEY + project.root, name);
    } catch {
      // Storage may be unavailable (private window); the default is the last list.
    }
  }
  useLists.setState({ listName: name });
}

/** The open list's summary, as the project lists it. */
export function currentList(project: ProjectInfo | null, listName: string | null): ListSummary | null {
  if (!project || !listName) return null;
  return project.lists.find((l) => l.name === listName) ?? null;
}

/** Leave the first-time flow (the list was made, or the user went back to the list). */
export function endNewList(): void {
  if (useLists.getState().newList) useLists.setState({ newList: false });
}

// Another project opens the list remembered for it; leaving Videos ends the first-time flow.
useApp.subscribe((s, prev) => {
  const root = s.project?.root ?? null;
  if (root !== (prev.project?.root ?? null))
    useLists.setState({ listName: rememberedList(s.project), newList: false, editing: false, checks: {}, resizeAgreed: {} });
  else if (s.project !== prev.project) {
    const { listName } = useLists.getState();
    if (listName && !s.project?.lists.some((l) => l.name === listName)) useLists.setState({ listName: rememberedList(s.project) });
    else if (!listName && s.project?.lists.length) useLists.setState({ listName: rememberedList(s.project) });
  }
  if (s.screen !== prev.screen && s.screen !== "train-videos") endNewList();
  // Leaving Videos closes the list editor unless its text is unsaved (shown again on return).
  if (s.screen !== prev.screen && prev.screen === "train-videos") {
    const { editing, listName } = useLists.getState();
    if (editing && !(listName && isDirty(useListEditor.getState().drafts[draftKey(listName)]))) useLists.setState({ editing: false });
  }
  // A visit to Snout asks again before the first change of size or frame.
  if (s.screen !== prev.screen && prev.screen === "train-snout") useLists.setState({ resizeAgreed: {} });
});

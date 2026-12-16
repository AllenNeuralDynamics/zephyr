// The clip-list editor's state: whether the Videos step shows it, and each set's draft.
// Drafts live in memory only, so leaving the step (or choosing another set) never loses
// unsaved text: coming back shows it again. Closing the page with one asks first.
import { create } from "zustand";
import { useApp } from "@/store";
import { endNewSet } from "./measureNav";

export type Draft = {
  /** What the textarea holds. */
  text: string;
  /** The text as last read from or saved to the server. */
  base: string;
  /** The file's version `base` came from, named again when saving. */
  version: string;
};

type ListEditor = {
  /** The Videos step shows the current set's list as text instead of its videos. */
  open: boolean;
  /** By set name. */
  drafts: Record<string, Draft>;
};

export const useListEditor = create<ListEditor>()(() => ({ open: false, drafts: {} }));

export const isDirty = (d: Draft | undefined | null): boolean => !!d && d.text !== d.base;

export function anyDirty(): boolean {
  return Object.values(useListEditor.getState().drafts).some(isDirty);
}

export function setDraft(set: string, draft: Draft | null): void {
  useListEditor.setState((s) => {
    const drafts = { ...s.drafts };
    if (draft) drafts[set] = draft;
    else delete drafts[set];
    return { drafts };
  });
}

/** "Edit as text": the Videos step of the current set, its list in the editor. */
export function openListEditor(): void {
  endNewSet();
  useListEditor.setState({ open: true });
  const app = useApp.getState();
  if (app.screen !== "videos") app.go("videos");
}

/** Close the editor (the caller asked about unsaved text first) and drop the set's draft. */
export function closeListEditor(set: string | null): void {
  if (set) setDraft(set, null);
  useListEditor.setState({ open: false });
}

// Leaving the Videos step closes an editor with nothing unsaved; one with unsaved text
// stays open, and shows it again on return.
useApp.subscribe((s, prev) => {
  if (s.screen === prev.screen || s.screen === "videos") return;
  const { open, drafts } = useListEditor.getState();
  if (!open) return;
  const dirty = Object.entries(drafts).filter(([, d]) => isDirty(d));
  useListEditor.setState({ open: dirty.length > 0, drafts: Object.fromEntries(dirty) });
});

if (typeof window !== "undefined") {
  window.addEventListener("beforeunload", (e) => {
    if (!anyDirty()) return;
    e.preventDefault();
    e.returnValue = ""; // older browsers need it set to ask
  });
}

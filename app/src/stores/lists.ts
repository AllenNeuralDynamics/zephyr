// The Train path's clip lists (the Videos and Snout steps): which list is open, and
// whether Videos makes a new one. Owned by the Videos/Snout screens (components/train-lists/);
// add their state here, not to store.ts.
import { create } from "zustand";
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
};

export const useLists = create<ListsState>()(() => ({ listName: null, newList: false }));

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
  if (root !== (prev.project?.root ?? null)) useLists.setState({ listName: rememberedList(s.project), newList: false });
  else if (s.project !== prev.project) {
    const { listName } = useLists.getState();
    if (listName && !s.project?.lists.some((l) => l.name === listName)) useLists.setState({ listName: rememberedList(s.project) });
    else if (!listName && s.project?.lists.length) useLists.setState({ listName: rememberedList(s.project) });
  }
  if (s.screen !== prev.screen && s.screen !== "train-videos") endNewList();
});

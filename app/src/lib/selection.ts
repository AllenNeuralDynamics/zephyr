// Which videos of a set are selected (the Videos step, and the Snout step's settings),
// and how the Videos step shows them. In memory for the session only.
import { useCallback, useEffect, useMemo, useRef } from "react";
import { create } from "zustand";
import { isTyping } from "./utils";

type VideosView = "grid" | "list";

type Selection = {
  /** The set the keys belong to; another set's selection is empty. */
  set: string | null;
  keys: string[];
  /** Where a Shift-click range starts. */
  anchor: string | null;
  view: VideosView;
};

export const useSelection = create<Selection>()(() => ({ set: null, keys: [], anchor: null, view: "grid" }));

export type Mods = { shift?: boolean; toggle?: boolean };

/**
 * The selection after a click on *key* among *order*: alone; added or taken off with
 * Ctrl/Cmd (*toggle*); with Shift, the range from the anchor (added to the rest with
 * Ctrl/Cmd too). Pure, for tests.
 */
export function nextSelection(
  keys: readonly string[],
  anchor: string | null,
  order: readonly string[],
  key: string,
  mods: Mods = {},
): { keys: string[]; anchor: string | null } {
  if (mods.shift && anchor !== null && order.includes(anchor)) {
    const a = order.indexOf(anchor);
    const b = order.indexOf(key);
    const range = order.slice(Math.min(a, b), Math.max(a, b) + 1);
    const base = mods.toggle ? keys.filter((k) => !range.includes(k)) : [];
    return { keys: [...base, ...range], anchor };
  }
  if (mods.toggle) {
    return keys.includes(key) ? { keys: keys.filter((k) => k !== key), anchor: key } : { keys: [...keys, key], anchor: key };
  }
  return { keys: [key], anchor: key };
}

/** The selected keys of *set* that are still among *order* (a removed video drops out). */
export function selectedIn(s: Pick<Selection, "set" | "keys">, set: string, order: readonly string[]): string[] {
  if (s.set !== set) return [];
  const present = new Set(order);
  return s.keys.filter((k) => present.has(k));
}

export function select(set: string, order: readonly string[], key: string, mods: Mods = {}): void {
  const s = useSelection.getState();
  const keys = s.set === set ? s.keys : [];
  useSelection.setState({ set, ...nextSelection(keys, s.set === set ? s.anchor : null, order, key, mods) });
}

export function selectAll(set: string, order: readonly string[]): void {
  useSelection.setState({ set, keys: [...order], anchor: order[0] ?? null });
}

export function clearSelection(): void {
  useSelection.setState({ keys: [], anchor: null });
}

export function setView(view: VideosView): void {
  useSelection.setState({ view });
}

/**
 * A Videos step's selection of *order* (the keys of the set or list *set*): the view, the
 * selected keys in order and as a set, the click handler, and whether all are selected.
 */
export function useVideoSelection(set: string, order: readonly string[]) {
  const selection = useSelection();
  const chosen = useMemo(() => selectedIn(selection, set, order), [selection, set, order]);
  const picked = useMemo(() => new Set(chosen), [chosen]);
  const pick = useCallback((key: string, mods: Mods) => select(set, order, key, mods), [set, order]);
  return { view: selection.view, chosen, picked, pick, all: chosen.length > 0 && chosen.length === order.length };
}

/**
 * A Videos step's keys: Ctrl+A selects every video, Escape clears, Delete (or Backspace)
 * removes the selected; none while *off* (an editor or dialog open) or typing.
 */
export function useSelectionKeys(now: { off: boolean; set: string; order: readonly string[]; chosen: number; remove: () => void }) {
  const latest = useRef(now);
  latest.current = now;
  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      const h = latest.current;
      if (h.off || isTyping(e)) return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "a") selectAll(h.set, h.order);
      else if (e.key === "Escape" && h.chosen) clearSelection();
      else if ((e.key === "Delete" || e.key === "Backspace") && h.chosen) h.remove();
      else return;
      e.preventDefault();
    };
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, []);
}

// Which videos of a set are selected (the Videos step, and the Snout step's settings),
// and how the Videos step shows them. In memory for the session only.
import { create } from "zustand";

export type VideosView = "grid" | "list";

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

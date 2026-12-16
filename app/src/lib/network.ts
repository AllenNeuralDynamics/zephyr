import { create } from "zustand";
import { uniqueSetName } from "./format";

/** A set's name: its folder under `predictions/` (`measure.NAME` on the server). */
export const SET_NAME = /^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,62}[A-Za-z0-9])?$/;
const DEVICES = /^(con|prn|aux|nul|com[1-9]|lpt[1-9])$/i;

/** Why *name* cannot be a new set's, or null. */
export function setNameProblem(name: string, taken: readonly string[]): string | null {
  if (!SET_NAME.test(name)) return "Letters, digits, '.', '_' or '-', starting and ending with a letter or digit";
  if (DEVICES.test(name.split(".")[0]!)) return "A name Windows keeps for a device";
  if (taken.includes(name)) return "A set of this name exists";
  return null;
}

/** A network's short name: the file's, or its run folder's for `best.pt` / `last.pt`. */
export function networkName(path: string): string {
  const parts = path.replace(/\\/g, "/").split("/").filter(Boolean);
  const file = parts.pop() ?? path;
  const stem = file.replace(/\.pt$/i, "");
  return (stem === "best" || stem === "last") && parts.length ? parts[parts.length - 1]! : stem;
}

/**
 * The name proposed for a copy of *set* for *checkpoint*: `<set>-<network>` (the
 * project's run label when it has one, else the file's name), made unique.
 */
export function copyName(set: string, checkpoint: string, taken: readonly string[], label?: string): string {
  return uniqueSetName(`${set}-${label ?? networkName(checkpoint)}`, taken);
}

/** Which of the shell's two network dialogs is open. */
export const useNetworkDialog = create<{
  open: null | "change" | "new-project";
  /** The network Change network opens with (Results' "Use this network"), or none. */
  checkpoint?: string | null;
}>()(() => ({ open: null, checkpoint: null }));
export const openChangeNetwork = () => useNetworkDialog.setState({ open: "change", checkpoint: null });
/** Change network with *checkpoint* already chosen (the user still names and makes the set). */
export const changeNetworkTo = (checkpoint: string) => useNetworkDialog.setState({ open: "change", checkpoint });
export const closeNetworkDialog = () => useNetworkDialog.setState({ open: null, checkpoint: null });

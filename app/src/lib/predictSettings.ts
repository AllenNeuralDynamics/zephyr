// The predict step's advanced settings: in memory only (never stored, never sent to a
// file), so a reload of the page starts from the command's defaults again.
import { create } from "zustand";
import type { PredictOptions } from "./api";

export type Device = "" | "cpu" | "cuda";

export type PredictSettings = {
  /** `--head-threshold` as typed; empty: the network's own. */
  threshold: string;
  /** `--device`; empty: the command's default (the GPU when the server has one). */
  device: Device;
};

export const DEFAULT_SETTINGS: PredictSettings = { threshold: "", device: "" };

export const usePredictSettings = create<PredictSettings>()(() => ({ ...DEFAULT_SETTINGS }));

/** Whether the threshold text is empty or a number inside (0, 1), as the server takes. */
export function thresholdOk(text: string): boolean {
  if (text.trim() === "") return true;
  const t = Number(text);
  return Number.isFinite(t) && t > 0 && t < 1;
}

/** The predict request's fields for *s*: only those set, so unset is today's command line. */
export function advancedOptions(s: PredictSettings): Pick<PredictOptions, "head_threshold" | "device"> {
  const out: Pick<PredictOptions, "head_threshold" | "device"> = {};
  if (s.threshold.trim() !== "" && thresholdOk(s.threshold)) out.head_threshold = Number(s.threshold);
  if (s.device) out.device = s.device;
  return out;
}

export const isChanged = (s: PredictSettings) => s.threshold.trim() !== "" || s.device !== "";

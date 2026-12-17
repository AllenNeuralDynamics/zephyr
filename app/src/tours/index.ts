// The guided tours, one per screen (app/README.md, "Tours"). The text is in start.ts,
// measure.ts and train.ts; the keyboard-shortcuts sheet's lines in shortcuts.ts.
import type { Screen } from "@/store";
import { measureTours } from "./measure";
import { startTours } from "./start";
import { trainTours } from "./train";
import type { TourStop } from "./types";

export type { Shortcut, ShortcutGroup, TourStop } from "./types";

export const TOURS: Record<Screen, TourStop[]> = { ...startTours, ...measureTours, ...trainTours };

/** The name a screen goes by in the tours and the shortcuts sheet. */
export const SCREEN_NAMES: Record<Screen, string> = {
  welcome: "Start",
  videos: "Videos",
  snout: "Snout",
  review: "Breathing",
  "train-videos": "Videos",
  "train-snout": "Snout",
  labels: "Labels",
  split: "Split",
  run: "Train",
  results: "Results",
};

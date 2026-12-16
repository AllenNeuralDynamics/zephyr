// Navigation between the Measure screens that the app store does not carry: whether the
// Videos step makes a new set (rather than showing the current one's videos), and which
// video Snout or Breathing opens on.
import { create } from "zustand";
import { type Step, useApp } from "@/store";

type MeasureNav = {
  /** Videos shows the first-time flow (a new set) instead of the current set's videos. */
  newSet: boolean;
  /** The key of the video the next Snout or Breathing screen opens on, once. */
  focus: string | null;
};

export const useMeasureNav = create<MeasureNav>()(() => ({ newSet: false, focus: null }));

/** "New set of videos…": the Videos step's first-time flow, whatever set is current. */
export function startNewSet(): void {
  useMeasureNav.setState({ newSet: true });
  useApp.getState().go("videos");
}

// Leaving the Videos step ends the first-time flow: coming back shows the set's videos.
useApp.subscribe((s, prev) => {
  if (s.screen !== prev.screen && s.screen !== "videos") endNewSet();
});

/** Leave the first-time flow (the set was made, or the user went back to the set). */
export function endNewSet(): void {
  if (useMeasureNav.getState().newSet) useMeasureNav.setState({ newSet: false });
}

/** Open one video of the current set on a step. */
export function openVideo(key: string, step: Step): void {
  useMeasureNav.setState({ focus: key });
  useApp.getState().go(step);
}

/**
 * The index of the video to open on among `videos`, or -1. Call `clearFocus` once the
 * screen used it (not before: StrictMode runs effects twice).
 */
export function focusIndex(videos: readonly { key: string }[]): number {
  const { focus } = useMeasureNav.getState();
  return focus === null ? -1 : videos.findIndex((v) => v.key === focus);
}

export function clearFocus(): void {
  if (useMeasureNav.getState().focus !== null) useMeasureNav.setState({ focus: null });
}

// The guided tours' state: what the server keeps (`TourSettings`, in the user's config
// file: the browser's storage changes with the port), the tour shown, the first-launch
// offer and the keyboard-shortcuts sheet.
import { create } from "zustand";
import { getTourSettings, putTourSettings } from "@/lib/api";
import type { TourSettings } from "@/lib/types";
import type { Screen } from "@/store";

export const FIRST_LAUNCH: TourSettings = { offered: false, auto: true, seen: [] };

type TourState = {
  /** Null until read (and when the server cannot say: then nothing starts by itself). */
  settings: TourSettings | null;
  /** The screen whose tour is shown. */
  active: Screen | null;
  /** The first-launch offer is shown. */
  offer: boolean;
  /** The keyboard-shortcuts sheet is open. */
  shortcuts: boolean;
};

export const useTour = create<TourState>()(() => ({ settings: null, active: null, offer: false, shortcuts: false }));

/** Read the server's settings; a first launch shows the offer. */
export async function loadTours(): Promise<void> {
  try {
    const settings = await getTourSettings();
    useTour.setState({ settings, offer: !settings.offered });
  } catch {
    // An older server, or none: the tours stay one click away in Help.
  }
}

function keep(settings: TourSettings) {
  useTour.setState({ settings });
  void putTourSettings(settings).catch(() => undefined);
}

/** Whether *screen*'s tour starts by itself on this visit. */
export function startsByItself(settings: TourSettings | null, screen: Screen): boolean {
  return !!settings && settings.offered && settings.auto && !settings.seen.includes(screen);
}

export function startTour(screen: Screen) {
  useTour.setState({ active: screen, offer: false, shortcuts: false });
}

/** The tour ended (finished or skipped): it does not start by itself again. */
export function endTour() {
  const { active, settings } = useTour.getState();
  useTour.setState({ active: null });
  if (!active) return;
  const now = settings ?? { ...FIRST_LAUNCH, offered: true };
  if (!now.seen.includes(active)) keep({ ...now, seen: [...now.seen, active] });
}

/** The tour closed without being seen (nothing of it on screen, or the screen changed). */
export function dropTour() {
  useTour.setState({ active: null });
}

/** "Take the tour": every screen's tour starts on its first visit, this one now. */
export function acceptOffer(screen: Screen) {
  keep({ ...(useTour.getState().settings ?? FIRST_LAUNCH), offered: true, auto: true });
  startTour(screen);
}

/** "Skip": no tour starts by itself; Help still has them. */
export function declineOffer() {
  keep({ ...(useTour.getState().settings ?? FIRST_LAUNCH), offered: true, auto: false });
  useTour.setState({ offer: false });
}

/** Help > Restart all tours: every tour unseen and starting by itself again, this screen's now. */
export function restartTours(screen: Screen) {
  keep({ offered: true, auto: true, seen: [] });
  startTour(screen);
}

export function showShortcuts(open: boolean) {
  useTour.setState({ shortcuts: open });
}

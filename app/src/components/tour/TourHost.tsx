// The tours in the shell: the first-launch offer, a screen's tour on its first visit
// (once the offer was taken), the tour asked for from Help, and the shortcuts sheet.
import { useEffect } from "react";
import { useShallow } from "zustand/react/shallow";
import { useApp } from "@/store";
import {
  acceptOffer,
  declineOffer,
  dropTour,
  endTour,
  loadTours,
  showShortcuts,
  startTour,
  startsByItself,
  useTour,
} from "@/stores/tour";
import { TOURS } from "@/tours";
import { Button } from "../ui/button";
import { ShortcutsSheet } from "./ShortcutsSheet";
import { shownStops, Tour } from "./Tour";

/** How often a screen is looked at for its tour's elements, the least wait, and when to give up. */
const POLL_MS = 300;
const SETTLE_MS = 600;
const GIVE_UP_MS = 15000;

/** "Take a quick tour?": a card in the corner the first time the app opens, never a takeover. */
export function TourOffer({ onTake, onSkip }: { onTake: () => void; onSkip: () => void }) {
  return (
    <div
      role="region"
      aria-label="Take a quick tour?"
      className="chrome fixed right-4 bottom-10 z-[60] w-[300px] rounded-lg border border-[#343a41] bg-raise px-3.5 py-3 shadow-[0_12px_32px_rgba(0,0,0,0.5)]"
    >
      <h4 className="m-0 mb-1 text-[13px] font-semibold">Take a quick tour?</h4>
      <p className="m-0 mb-2.5 text-[12.5px] text-[#C3C9CF]">
        A one-minute tour of where things are. You can replay it any time from Help.
      </p>
      <div className="flex justify-end gap-1.5">
        <Button variant="ghost" onClick={onSkip}>
          Skip
        </Button>
        <Button variant="primary" onClick={onTake}>
          Take the tour
        </Button>
      </div>
    </div>
  );
}

export function TourHost() {
  const screen = useApp((s) => s.screen);
  const boot = useApp((s) => s.boot);
  const { settings, active, offer, shortcuts } = useTour(
    useShallow((s) => ({ settings: s.settings, active: s.active, offer: s.offer, shortcuts: s.shortcuts })),
  );

  useEffect(() => {
    if (boot === "ready" && !useTour.getState().settings) void loadTours();
  }, [boot]);

  // Another screen while a tour is shown (a job finishing moves on): that tour stops, unseen.
  useEffect(() => {
    const { active: now } = useTour.getState();
    if (now && now !== screen) dropTour();
  }, [screen]);

  // A screen's first visit: its tour, once its elements have settled (and no dialog is open).
  useEffect(() => {
    if (active || offer || !startsByItself(settings, screen)) return;
    const stops = TOURS[screen];
    const began = Date.now();
    let before = -1;
    const timer = window.setInterval(() => {
      const waited = Date.now() - began;
      if (waited > GIVE_UP_MS) return window.clearInterval(timer);
      if (document.querySelector("[role=dialog]")) return;
      const n = shownStops(stops).length;
      if (n > 0 && waited >= SETTLE_MS && (n === before || n === stops.length)) {
        window.clearInterval(timer);
        startTour(screen);
      }
      before = n;
    }, POLL_MS);
    return () => window.clearInterval(timer);
  }, [screen, settings, active, offer]);

  return (
    <>
      {active && (
        <Tour key={active} stops={TOURS[active]} onClose={(end) => (end === "empty" ? dropTour() : endTour())} />
      )}
      {offer && !active && <TourOffer onTake={() => acceptOffer(screen)} onSkip={declineOffer} />}
      <ShortcutsSheetHost open={shortcuts} />
    </>
  );
}

function ShortcutsSheetHost({ open }: { open: boolean }) {
  const screen = useApp((s) => s.screen);
  return <ShortcutsSheet open={open} onOpenChange={showShortcuts} screen={screen} onTour={() => startTour(screen)} />;
}

// The keyboard-shortcuts sheet (`?`, Help > Keyboard shortcuts): the screen's keys,
// then those that work everywhere (tours/shortcuts.ts).
import type { Screen } from "@/store";
import { SCREEN_NAMES, type Shortcut, type ShortcutGroup } from "@/tours";
import { EVERYWHERE, SHORTCUTS } from "@/tours/shortcuts";
import { Button } from "../ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "../ui/dialog";

/** "Ctrl+Shift+A" as its keys; "+" is a key of its own. */
export const chordKeys = (chord: string) => (chord === "+" ? ["+"] : chord.split("+"));

function Keys({ s }: { s: Shortcut }) {
  return (
    <span className="flex flex-none items-center gap-1 text-[11px] text-dim">
      {s.keys?.map((chord, i) => (
        <span key={chord} className="flex items-center gap-[3px]">
          {i > 0 && <span className="text-faint">/</span>}
          {chordKeys(chord).map((k, j) => (
            <kbd
              key={j}
              className="mono rounded-[3px] border border-b-2 border-line bg-bg px-[5px] text-[11px] leading-[16px] text-text"
            >
              {k}
            </kbd>
          ))}
        </span>
      ))}
      {s.mouse && <span>{s.keys?.length ? ` ${s.mouse}` : s.mouse}</span>}
    </span>
  );
}

function Group({ group }: { group: ShortcutGroup }) {
  return (
    <section className="mb-2 break-inside-avoid">
      <h5 className="m-0 mt-1 mb-0.5 text-[11px] font-medium text-dim">{group.title}</h5>
      {group.shortcuts.map((s) => (
        <div key={s.does} className="flex items-center justify-between gap-3 border-b border-[#262a2f] py-[3px] text-[#C3C9CF]">
          <span className="min-w-0">{s.does}</span>
          <Keys s={s} />
        </div>
      ))}
    </section>
  );
}

export function ShortcutsSheet({
  open,
  onOpenChange,
  screen,
  onTour,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  screen: Screen;
  /** Help > Tour of this screen, from the sheet's foot. */
  onTour: () => void;
}) {
  const groups = [...SHORTCUTS[screen], EVERYWHERE];
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="w-[min(620px,calc(100%-32px))] gap-2 bg-raise">
        <div className="flex items-baseline gap-2.5 pr-6">
          <DialogTitle>{SCREEN_NAMES[screen]}: keys</DialogTitle>
          <DialogDescription className="text-[11.5px] text-faint">press ? on any screen</DialogDescription>
        </div>
        <div className="min-h-0 columns-2 gap-7 overflow-y-auto">
          {groups.map((g) => (
            <Group key={g.title} group={g} />
          ))}
        </div>
        <div className="flex items-center text-[11px] text-faint">
          <Button variant="link" className="text-[11px]" onClick={onTour}>
            Tour of this screen
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}

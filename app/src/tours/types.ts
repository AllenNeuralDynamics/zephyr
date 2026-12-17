import type { Screen } from "@/store";

/**
 * One stop of a guided tour: the element carrying `data-tour={anchor}` is lit, and a
 * popover beside it says what the user can do there (a title, one to three sentences).
 * A stop whose anchor is not on screen (an empty project, the other mode of a screen)
 * is skipped.
 */
export type TourStop = { anchor: string; title: string; body: string };

/** Tours by screen (one per screen). */
export type Tours = Partial<Record<Screen, TourStop[]>>;

/** One line of the keyboard-shortcuts sheet: what it does and its keys (each a chord like "Ctrl+S"), or a mouse gesture. */
export type Shortcut = { does: string; keys?: string[]; mouse?: string };
export type ShortcutGroup = { title: string; shortcuts: Shortcut[] };

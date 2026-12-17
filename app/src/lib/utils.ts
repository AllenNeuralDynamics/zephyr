import { type ClassValue, clsx } from "clsx";
import { twMerge } from "tailwind-merge";
import type { KeyboardEvent as ReactKeyboardEvent } from "react";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

/**
 * The way out of a field, as anywhere: Enter commits, Escape reverts, and both blur it,
 * handing the screen's keys back (they never jump out of a field being typed in).
 * Modified Enter (Ctrl+Enter: apply) is left to the screen. True when it was one of them.
 */
export function leaveField(
  e: ReactKeyboardEvent<HTMLInputElement | HTMLSelectElement>,
  { commit, revert }: { commit?: () => void; revert?: () => void } = {},
): boolean {
  if (e.key === "Enter" && !(e.ctrlKey || e.metaKey || e.altKey || e.shiftKey)) commit?.();
  else if (e.key === "Escape") revert?.();
  else return false;
  e.preventDefault();
  e.currentTarget.blur();
  return true;
}

/** Blur the focused field (its blur commits, as when tabbing away): a press on the trace or overview. */
export function blurField(): void {
  const active = document.activeElement;
  if (active instanceof HTMLElement && active.matches("input, textarea, select")) active.blur();
}

/** True when a key press belongs to a text field or an open dialog, not to the screen's keys. */
export function isTyping(e: KeyboardEvent): boolean {
  const t = e.target;
  return t instanceof Element && !!(t.closest("input, textarea, select, [contenteditable=true]") || t.closest("[role=dialog]"));
}

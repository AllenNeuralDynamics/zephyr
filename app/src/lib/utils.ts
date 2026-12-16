import { type ClassValue, clsx } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

/** True when a key press belongs to a text field or an open dialog, not to the screen's keys. */
export function isTyping(e: KeyboardEvent): boolean {
  const t = e.target;
  return t instanceof Element && !!(t.closest("input, textarea, select, [contenteditable=true]") || t.closest("[role=dialog]"));
}

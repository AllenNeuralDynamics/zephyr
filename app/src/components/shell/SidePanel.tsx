import { createContext, useContext } from "react";
import { createPortal } from "react-dom";

export const SidePanelSlot = createContext<HTMLElement | null>(null);

/**
 * The shell's right-hand panel (268px). A screen renders `<SidePanel open={…}>` anywhere
 * in its tree; the panel shows only while open. Its body scrolls; the window does not.
 */
export function SidePanel({ open, children }: { open: boolean; children: React.ReactNode }) {
  const slot = useContext(SidePanelSlot);
  if (!open || !slot) return null;
  return createPortal(children, slot);
}

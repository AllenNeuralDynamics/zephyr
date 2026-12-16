import { useEffect, useState } from "react";
import { create } from "zustand";
import { Button } from "./ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogTitle } from "./ui/dialog";

export type ConfirmChoice = "confirm" | "alternative" | null;

export type ConfirmOptions = {
  title: string;
  /** One short line under the title, if any. */
  detail?: string;
  confirmLabel: string;
  /** A second way forward, e.g. "Only the new ones" beside "Predict all again". */
  alternativeLabel?: string;
  cancelLabel?: string;
  danger?: boolean;
};

export type ConfirmDialogProps = ConfirmOptions & {
  open: boolean;
  onChoose: (choice: ConfirmChoice) => void;
};

/** A question with one primary answer, an optional second answer, and Cancel. */
export function ConfirmDialog({
  open,
  title,
  detail,
  confirmLabel,
  alternativeLabel,
  cancelLabel = "Cancel",
  danger = false,
  onChoose,
}: ConfirmDialogProps) {
  return (
    <Dialog open={open} onOpenChange={(o) => !o && onChoose(null)}>
      <DialogContent closeButton={false}>
        <DialogTitle>{title}</DialogTitle>
        <DialogDescription className={detail ? undefined : "sr-only"}>{detail ?? title}</DialogDescription>
        <DialogFooter className="mt-1">
          <Button variant="ghost" onClick={() => onChoose(null)}>
            {cancelLabel}
          </Button>
          {alternativeLabel && <Button onClick={() => onChoose("alternative")}>{alternativeLabel}</Button>}
          <Button variant={danger ? "danger" : "primary"} autoFocus onClick={() => onChoose("confirm")}>
            {confirmLabel}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

type Pending = ConfirmOptions & { resolve: (choice: ConfirmChoice) => void };
const useConfirmQueue = create<{ pending: Pending | null }>()(() => ({ pending: null }));

/**
 * Ask a question from anywhere (e.g. after a `409`) and wait for the answer.
 * Needs `<ConfirmHost />` mounted once (the shell does it).
 */
export function confirm(options: ConfirmOptions): Promise<ConfirmChoice> {
  return new Promise((resolve) => {
    useConfirmQueue.getState().pending?.resolve(null);
    useConfirmQueue.setState({ pending: { ...options, resolve } });
  });
}

export function ConfirmHost() {
  const pending = useConfirmQueue((s) => s.pending);
  const [shown, setShown] = useState<Pending | null>(pending);
  useEffect(() => {
    if (pending) setShown(pending);
  }, [pending]);
  if (!shown) return null;
  return (
    <ConfirmDialog
      {...shown}
      open={!!pending}
      onChoose={(choice) => {
        useConfirmQueue.setState({ pending: null });
        shown.resolve(choice);
      }}
    />
  );
}

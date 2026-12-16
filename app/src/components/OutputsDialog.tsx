import { Check, Copy } from "lucide-react";
import { useEffect, useState } from "react";
import { ApiError, getOutputs } from "@/lib/api";
import { formatStamp, splitOutputs } from "@/lib/outputs";
import { formatBytes } from "@/lib/paths";
import type { OutputFile, Outputs } from "@/lib/types";
import { cn } from "@/lib/utils";
import { Name } from "./Name";
import { Button } from "./ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "./ui/dialog";

export type OutputsDialogProps = {
  setName: string;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  /** Download the set's predictions and reports (the Export zip), when there are any. */
  onDownload?: () => void;
};

/**
 * "See output folder": the files zephyr wrote into the set's folder on the server,
 * predictions first, with their size and time, and the folder's path to copy. Read-only.
 */
export function OutputsDialog({ setName, open, onOpenChange, onDownload }: OutputsDialogProps) {
  const [got, setGot] = useState<{ name: string; outputs: Outputs } | { name: string; error: string } | null>(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (!open) return;
    let live = true;
    setGot(null);
    setCopied(false);
    getOutputs(setName)
      .then((outputs) => live && setGot({ name: setName, outputs }))
      .catch((e) => live && setGot({ name: setName, error: e instanceof ApiError ? e.detail : "Could not read the folder" }));
    return () => {
      live = false;
    };
  }, [open, setName]);

  const current = got && got.name === setName ? got : null;
  const outputs = current && "outputs" in current ? current.outputs : null;
  const { predictions, others } = splitOutputs(outputs?.files ?? []);

  const copy = async () => {
    if (!outputs) return;
    try {
      await navigator.clipboard.writeText(outputs.folder);
      setCopied(true);
    } catch {
      // No clipboard (an insecure page): the path field stays selectable.
      document.querySelector<HTMLInputElement>('input[aria-label="Output folder path"]')?.select();
    }
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="h-[min(560px,calc(100%-48px))] w-[min(760px,calc(100%-32px))] grid-rows-[auto_auto_minmax(0,1fr)_auto]">
        <DialogTitle>Output folder</DialogTitle>
        <DialogDescription className="sr-only">The files zephyr wrote for the set {setName}, on the server</DialogDescription>
        <div className="flex min-w-0 items-center gap-2">
          <input
            readOnly
            aria-label="Output folder path"
            value={outputs?.folder ?? ""}
            title={outputs?.folder}
            onFocus={(e) => e.currentTarget.select()}
            className="mono h-[28px] min-w-0 flex-1 rounded-md border border-line bg-bg px-2 text-[11.5px] text-text outline-none focus:border-accent"
          />
          <Button onClick={() => void copy()} disabled={!outputs} title="Copy the folder's path">
            {copied ? <Check size={13} /> : <Copy size={13} />}
            {copied ? "Copied" : "Copy"}
          </Button>
        </div>
        <div className="min-h-0 overflow-y-auto rounded-md border border-line bg-bg" role="table" aria-label="Output files">
          {!current ? (
            <p className="m-0 p-3 text-dim">Reading the folder…</p>
          ) : "error" in current ? (
            <p role="alert" className="m-0 p-3 text-poor">
              {current.error}
            </p>
          ) : (
            <>
              <Head />
              {predictions.length === 0 ? (
                <p className="m-0 px-3 py-2.5 text-dim">Nothing predicted yet: place the crops on Snout, then Predict breathing.</p>
              ) : (
                <Group label="Predictions" files={predictions} />
              )}
              {others.length > 0 && <Group label="Other files" files={others} />}
            </>
          )}
        </div>
        <div className="flex items-center gap-2 text-dim">
          {outputs && (
            <span className="mono text-[11.5px]">
              {outputs.files.length} {outputs.files.length === 1 ? "file" : "files"},{" "}
              {formatBytes(outputs.files.reduce((n, f) => n + f.size, 0))}
            </span>
          )}
          <span className="flex-1" />
          {onDownload && predictions.length > 0 && (
            <Button onClick={onDownload} title="The predictions and reports of the set's videos, zipped (as Export)">
              Download zip
            </Button>
          )}
        </div>
      </DialogContent>
    </Dialog>
  );
}

const COLS = "grid grid-cols-[minmax(0,1fr)_minmax(0,190px)_72px_118px] items-center gap-3 px-3";

function Head() {
  return (
    <div role="row" className={cn(COLS, "sticky top-0 z-[1] h-[26px] border-b border-line bg-panel text-[11px] text-faint")}>
      <span role="columnheader">Name</span>
      <span role="columnheader">Video</span>
      <span role="columnheader" className="text-right">
        Size
      </span>
      <span role="columnheader">Modified</span>
    </div>
  );
}

function Group({ label, files }: { label: string; files: OutputFile[] }) {
  return (
    <div role="rowgroup" aria-label={label}>
      <div className="px-3 pt-2 pb-1 text-[11px] text-faint">{label}</div>
      {files.map((f) => (
        <Row key={f.name} file={f} />
      ))}
    </div>
  );
}

function Row({ file }: { file: OutputFile }) {
  const gone = file.listed === false;
  return (
    <div role="row" className={cn(COLS, "h-[24px] hover:bg-raise/60")} title={gone ? `${file.name}: its video is no longer in the set; the file is kept` : file.name}>
      <span role="cell" className="mono min-w-0 text-[11.5px]">
        <Name text={file.name} keep={22} className={gone ? "text-dim" : undefined} />
      </span>
      <span role="cell" className="flex min-w-0 items-center gap-1.5 text-[11.5px]">
        {file.stem ? <Name text={file.stem} keep={10} className="text-dim" /> : <span className="text-faint">–</span>}
        {gone && <span className="flex-none text-warn">not in the set</span>}
      </span>
      <span role="cell" className="mono text-right text-[11.5px] text-dim">
        {formatBytes(file.size)}
      </span>
      <span role="cell" className="mono text-[11.5px] text-dim" title={file.modified}>
        {formatStamp(file.modified)}
      </span>
    </div>
  );
}

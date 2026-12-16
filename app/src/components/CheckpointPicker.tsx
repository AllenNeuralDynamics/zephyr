import { Box, ChevronDown } from "lucide-react";
import { useState } from "react";
import { checkpointLabel } from "@/lib/paths";
import { FileBrowser } from "./FileBrowser";
import { Button } from "./ui/button";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuSeparator, DropdownMenuTrigger } from "./ui/dropdown-menu";

export type CheckpointPickerProps = {
  /** The project's checkpoints (`ProjectInfo.checkpoints`). */
  checkpoints: { path: string; label: string }[];
  value: string | null;
  onChange: (path: string) => void;
  /** Where "Choose a file…" starts browsing. */
  start?: string;
};

/** The network to predict with: one of the project's checkpoints, or a `.pt` file on the server. */
export function CheckpointPicker({ checkpoints, value, onChange, start }: CheckpointPickerProps) {
  const [browse, setBrowse] = useState(false);
  const known = checkpoints.find((c) => c.path === value);
  const label = known?.label ?? (value ? checkpointLabel(value) : "Choose a network");

  return (
    <>
      <DropdownMenu modal={false}>
        <DropdownMenuTrigger asChild>
          <Button className="w-full min-w-0 justify-start" title={value ?? undefined} aria-label="Network">
            <Box size={14} className={value ? "text-accent" : "text-faint"} />
            <span className={value ? "min-w-0 flex-1 truncate text-left" : "min-w-0 flex-1 truncate text-left text-dim"}>
              {label}
            </span>
            <ChevronDown size={14} className="text-dim" />
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent className="w-[var(--radix-dropdown-menu-trigger-width)]">
          {checkpoints.map((c) => (
            <DropdownMenuItem key={c.path} onSelect={() => onChange(c.path)} title={c.path}>
              <span className={c.path === value ? "text-accent" : undefined}>{c.label}</span>
            </DropdownMenuItem>
          ))}
          {checkpoints.length > 0 && <DropdownMenuSeparator />}
          <DropdownMenuItem onSelect={() => setBrowse(true)}>Choose a file…</DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
      <FileBrowser
        open={browse}
        onOpenChange={setBrowse}
        mode="checkpoint"
        title="Choose a network (.pt)"
        start={value ? value.slice(0, value.lastIndexOf("/")) || undefined : start}
        onChoose={onChange}
      />
    </>
  );
}

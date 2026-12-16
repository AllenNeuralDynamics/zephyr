import { useState } from "react";
import { Button } from "../ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "../ui/dialog";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "../ui/dropdown-menu";
import { useApp } from "@/store";

export function Logo({ size = 20 }: { size?: number }) {
  return (
    <svg width={size} height={(size * 14) / 20} viewBox="0 0 22 16" aria-hidden="true">
      <path
        d="M1 8c2.5 0 2.5-6 5-6s2.5 12 5 12 2.5-9 5-9 2 3 5 3"
        fill="none"
        stroke="var(--accent)"
        strokeWidth="2"
        strokeLinecap="round"
      />
    </svg>
  );
}

function Menu({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <DropdownMenu modal={false}>
      <DropdownMenuTrigger asChild>
        <Button
          variant="ghost"
          size="none"
          className="h-auto rounded-[5px] border-0 px-[9px] py-1 data-[state=open]:bg-raise data-[state=open]:text-text"
        >
          {label}
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent>{children}</DropdownMenuContent>
    </DropdownMenu>
  );
}

export type MenuBarProps = {
  /** File > Open project… */
  onOpenProject: () => void;
};

export function MenuBar({ onOpenProject }: MenuBarProps) {
  const project = useApp((s) => s.project);
  const session = useApp((s) => s.session);
  const go = useApp((s) => s.go);
  const logOpen = useApp((s) => s.logOpen);
  const setLogOpen = useApp((s) => s.setLogOpen);
  const [about, setAbout] = useState(false);

  return (
    <header className="chrome flex items-center gap-0.5 border-b border-line bg-panel px-2.5">
      <span className="mr-3 flex items-center gap-[7px] font-semibold tracking-[.01em]">
        <Logo />
        zephyr
      </span>
      <Menu label="File">
        <DropdownMenuItem onSelect={onOpenProject}>Open project…</DropdownMenuItem>
        <DropdownMenuSeparator />
        <DropdownMenuItem onSelect={() => go("welcome")}>Start page</DropdownMenuItem>
      </Menu>
      <Menu label="View">
        <DropdownMenuItem onSelect={() => setLogOpen(!logOpen)} shortcut="L">
          {logOpen ? "Hide job log" : "Job log"}
        </DropdownMenuItem>
      </Menu>
      <Menu label="Help">
        <DropdownMenuItem onSelect={() => setAbout(true)}>About zephyr</DropdownMenuItem>
      </Menu>
      <span className="ml-auto truncate text-dim" title={project?.root}>
        {project?.name}
      </span>

      <Dialog open={about} onOpenChange={setAbout}>
        <DialogContent>
          <DialogTitle className="flex items-center gap-2">
            <Logo /> zephyr
          </DialogTitle>
          <DialogDescription className="sr-only">Version and server</DialogDescription>
          {session && (
            <dl className="m-0 grid grid-cols-[90px_1fr] gap-x-3 gap-y-1">
              <dt className="text-dim">Version</dt>
              <dd className="mono m-0">{session.version}</dd>
              <dt className="text-dim">Server</dt>
              <dd className="mono m-0">{session.host}</dd>
              <dt className="text-dim">GPU</dt>
              <dd className="m-0">{session.cuda ? (session.device ?? "Yes") : "None"}</dd>
              <dt className="text-dim">ffmpeg</dt>
              <dd className={session.ffmpeg ? "m-0" : "m-0 text-poor"}>{session.ffmpeg ? "Found" : "Not found"}</dd>
            </dl>
          )}
        </DialogContent>
      </Dialog>
    </header>
  );
}

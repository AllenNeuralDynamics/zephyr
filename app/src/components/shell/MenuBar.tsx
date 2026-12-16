import { ChevronDown } from "lucide-react";
import { useState } from "react";
import { openListEditor } from "@/lib/listDraft";
import { startNewSet } from "@/lib/measureNav";
import { cn } from "@/lib/utils";
import { Button } from "../ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "../ui/dialog";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "../ui/dropdown-menu";
import { currentSet, resumeStep, useApp } from "@/store";

export function Logo({ size = 24 }: { size?: number }) {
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
          className="h-auto rounded-md border-0 px-2.5 py-1.5 text-[13.5px] data-[state=open]:bg-raise data-[state=open]:text-text"
        >
          {label}
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent>{children}</DropdownMenuContent>
    </DropdownMenu>
  );
}

/** The project's name; opens the list of its sets and "New set of videos…". */
function SetPicker() {
  const project = useApp((s) => s.project);
  const setName = useApp((s) => s.setName);
  if (!project) return null;
  const choose = (name: string) => {
    const app = useApp.getState();
    app.setSetName(name);
    app.go(resumeStep(project.sets.find((s) => s.name === name) ?? null));
  };
  return (
    <DropdownMenu modal={false}>
      <DropdownMenuTrigger asChild>
        <Button
          variant="ghost"
          size="none"
          title={project.root}
          className="h-auto max-w-[40%] min-w-0 gap-1 rounded-md border-0 px-2.5 py-1.5 text-[13.5px] data-[state=open]:bg-raise data-[state=open]:text-text"
        >
          <span className="truncate font-medium text-text">{project.name}</span>
          {setName && <span className="truncate">/ {setName}</span>}
          <ChevronDown size={13} className="flex-none" />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="min-w-[230px]">
        {[...project.sets].reverse().map((s) => (
          <DropdownMenuItem key={s.name} onSelect={() => choose(s.name)}>
            <span className="flex items-center gap-3">
              <span className={cn("min-w-0 flex-1 truncate", s.name === setName && "text-accent")}>{s.name}</span>
              <span className="mono text-[11px] text-faint">
                {s.predicted} of {s.videos} predicted
              </span>
            </span>
          </DropdownMenuItem>
        ))}
        {project.sets.length > 0 && <DropdownMenuSeparator />}
        <DropdownMenuItem onSelect={startNewSet}>New set of videos…</DropdownMenuItem>
      </DropdownMenuContent>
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
  const hasVideos = useApp((s) => (currentSet(s)?.videos ?? 0) > 0);

  return (
    <header className="chrome flex items-center gap-1 border-b border-line bg-panel px-3.5 text-[13.5px]">
      <span className="mr-4 flex items-center gap-2 text-[15px] font-semibold tracking-[.01em]">
        <Logo />
        zephyr
      </span>
      <Menu label="File">
        <DropdownMenuItem onSelect={onOpenProject}>Open project…</DropdownMenuItem>
        <DropdownMenuItem disabled={!hasVideos} onSelect={openListEditor}>
          Edit the set's list as text…
        </DropdownMenuItem>
        <DropdownMenuSeparator />
        <DropdownMenuItem onSelect={() => go("welcome")}>Start page</DropdownMenuItem>
      </Menu>
      <Menu label="View">
        <DropdownMenuItem onSelect={() => setLogOpen(!logOpen)} shortcut="L">
          {logOpen ? "Hide log" : "Log"}
        </DropdownMenuItem>
      </Menu>
      <Menu label="Help">
        <DropdownMenuItem onSelect={() => setAbout(true)}>About zephyr</DropdownMenuItem>
      </Menu>
      <span className="flex-1" />
      {project && <SetPicker />}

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

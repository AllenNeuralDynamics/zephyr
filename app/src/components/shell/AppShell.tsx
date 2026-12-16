import { useEffect, useState } from "react";
import { ApiError, getSession } from "@/lib/api";
import { loadJobs } from "@/lib/jobs";
import { openProjectFolder } from "@/lib/project";
import { Review } from "@/screens/Review";
import { Snout } from "@/screens/Snout";
import { Videos } from "@/screens/Videos";
import { Welcome } from "@/screens/Welcome";
import { useApp } from "@/store";
import { ConfirmHost } from "../ConfirmDialog";
import { FileBrowser } from "../FileBrowser";
import { JobLog } from "../JobLog";
import { TooltipProvider } from "../ui/tooltip";
import { MenuBar } from "./MenuBar";
import { SidePanelSlot } from "./SidePanel";
import { StatusBar } from "./StatusBar";
import { StepRail } from "./StepRail";

/** Load the session once; then the jobs, so a job started before this page is shown again. */
async function boot() {
  const app = useApp.getState();
  try {
    app.setSession(await getSession());
    await loadJobs().catch(() => undefined);
  } catch (e) {
    app.setBoot(e instanceof ApiError && e.status === 401 ? "token" : "offline");
  }
}

function NoToken() {
  return (
    <section className="chrome grid h-full place-items-center text-dim">
      <p className="m-0">
        Open the link <code className="mono text-text">zephyr app</code> printed
      </p>
    </section>
  );
}

function Canvas() {
  const screen = useApp((s) => s.screen);
  const boot = useApp((s) => s.boot);
  const [browse, setBrowse] = useState(false);
  if (boot === "token") return <NoToken />;
  return (
    <>
      {screen === "welcome" && <Welcome onChooseProject={() => setBrowse(true)} />}
      {screen === "videos" && <Videos />}
      {screen === "snout" && <Snout />}
      {screen === "review" && <Review />}
      <ProjectBrowser open={browse} onOpenChange={setBrowse} />
    </>
  );
}

function ProjectBrowser({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  const project = useApp((s) => s.project);
  return (
    <FileBrowser
      open={open}
      onOpenChange={onOpenChange}
      mode="folder"
      title="Choose a project folder"
      start={project?.root}
      onChoose={(path) => void openProjectFolder(path)}
    />
  );
}

/** The window: menu bar, (step rail | canvas | side panel), job log, status bar. */
export function AppShell() {
  const screen = useApp((s) => s.screen);
  const logOpen = useApp((s) => s.logOpen);
  const [slot, setSlot] = useState<HTMLElement | null>(null);
  const [openFromMenu, setOpenFromMenu] = useState(false);

  useEffect(() => {
    void boot();
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (t && (t.closest("input, textarea, select, [contenteditable=true]") || t.closest("[role=dialog]"))) return;
      if (e.key === "l" || e.key === "L") {
        const app = useApp.getState();
        app.setLogOpen(!app.logOpen);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  return (
    <TooltipProvider delayDuration={400}>
      <div className="grid h-full grid-rows-[34px_minmax(0,1fr)_auto_24px] overflow-hidden bg-bg text-text">
        <MenuBar onOpenProject={() => setOpenFromMenu(true)} />
        <div className="grid min-h-0 grid-cols-[auto_minmax(0,1fr)_auto]">
          {screen !== "welcome" ? <StepRail /> : <span />}
          <main className="relative min-h-0 min-w-0">
            <SidePanelSlot.Provider value={slot}>
              <Canvas />
            </SidePanelSlot.Provider>
          </main>
          <aside
            ref={setSlot}
            aria-label="Panel"
            className="grid w-[268px] content-start gap-2.5 overflow-auto border-l border-line bg-panel p-3 empty:hidden"
          />
        </div>
        {logOpen ? <JobLog /> : <span />}
        <StatusBar />
      </div>
      <ProjectBrowser open={openFromMenu} onOpenChange={setOpenFromMenu} />
      <ConfirmHost />
    </TooltipProvider>
  );
}

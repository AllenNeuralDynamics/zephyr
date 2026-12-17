import { useEffect, useState } from "react";
import { ApiError, getSession } from "@/lib/api";
import { loadJobs } from "@/lib/jobs";
import { followLog } from "@/lib/log";
import { openProjectFolder, startInferenceProject } from "@/lib/project";
import { enterTrain, followRunningJob } from "@/lib/trainNav";
import { isTyping } from "@/lib/utils";
import { Review } from "@/screens/Review";
import { Snout } from "@/screens/Snout";
import { Labels } from "@/screens/train/Labels";
import { Results } from "@/screens/train/Results";
import { Run } from "@/screens/train/Run";
import { Split } from "@/screens/train/Split";
import { Snout as TrainSnout } from "@/screens/train/Snout";
import { Videos as TrainVideos } from "@/screens/train/Videos";
import { Videos } from "@/screens/Videos";
import { Welcome } from "@/screens/Welcome";
import { useApp } from "@/store";
import { showShortcuts } from "@/stores/tour";
import { ConfirmHost } from "../ConfirmDialog";
import { FileBrowser } from "../FileBrowser";
import { NetworkDialogs } from "../NetworkDialogs";
import { TourHost } from "../tour/TourHost";
import { TooltipProvider } from "../ui/tooltip";
import { LogDrawer } from "./LogDrawer";
import { MenuBar } from "./MenuBar";
import { SidePanelSlot } from "./SidePanel";
import { StatusBar } from "./StatusBar";
import { StepRail } from "./StepRail";

/**
 * Load the session once; then follow the log, and list the jobs, so a job started before
 * this page is shown again.
 */
async function boot() {
  const app = useApp.getState();
  try {
    app.setSession(await getSession());
    followLog();
    await loadJobs().catch(() => undefined);
    await followRunningJob();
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
  const [browse, setBrowse] = useState<"measure" | "train" | null>(null);
  const [browseNew, setBrowseNew] = useState(false);
  if (boot === "token") return <NoToken />;
  return (
    <>
      {screen === "welcome" && (
        <Welcome onChooseProject={(intent = "measure") => setBrowse(intent)} onNewProject={() => setBrowseNew(true)} />
      )}
      {screen === "videos" && <Videos />}
      {screen === "snout" && <Snout />}
      {screen === "review" && <Review />}
      {screen === "train-videos" && <TrainVideos />}
      {screen === "train-snout" && <TrainSnout />}
      {screen === "labels" && <Labels />}
      {screen === "split" && <Split />}
      {screen === "run" && <Run />}
      {screen === "results" && <Results />}
      <ProjectBrowser
        open={browse !== null}
        onOpenChange={(open) => !open && setBrowse(null)}
        train={browse === "train"}
      />
      <FileBrowser
        open={browseNew}
        onOpenChange={setBrowseNew}
        mode="folder"
        title="Choose a folder for the new project"
        onChoose={(path) => void startInferenceProject(path)}
      />
      <NetworkDialogs />
    </>
  );
}

/** Choose a project folder; *train*: then enter the Train path (a list, then Videos). */
function ProjectBrowser({
  open,
  onOpenChange,
  train = false,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  train?: boolean;
}) {
  const project = useApp((s) => s.project);
  const choose = async (path: string) => {
    if (!train) return void (await openProjectFolder(path));
    if (await openProjectFolder(path, { navigate: false })) enterTrain();
  };
  return (
    <FileBrowser
      open={open}
      onOpenChange={onOpenChange}
      mode="folder"
      title="Choose a project folder"
      start={project?.root}
      onChoose={(path) => void choose(path)}
    />
  );
}

/** The window: menu bar, (step rail | canvas | side panel), log drawer, status bar. */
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
      if (e.ctrlKey || e.metaKey || e.altKey || isTyping(e)) return;
      if (e.key === "l" || e.key === "L") {
        const app = useApp.getState();
        app.setLogOpen(!app.logOpen);
      } else if (e.key === "?") {
        e.preventDefault();
        showShortcuts(true);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  return (
    <TooltipProvider delayDuration={400}>
      <div className="grid h-full grid-rows-[44px_minmax(0,1fr)_auto_26px] overflow-hidden bg-bg text-text">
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
        {logOpen ? <LogDrawer /> : <span />}
        <StatusBar />
      </div>
      <ProjectBrowser open={openFromMenu} onOpenChange={setOpenFromMenu} />
      <ConfirmHost />
      <TourHost />
    </TooltipProvider>
  );
}

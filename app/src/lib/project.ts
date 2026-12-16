import { useNetworkDialog } from "./network";
import { confirm } from "@/components/ConfirmDialog";
import { currentSet, rememberedSet, resumeStep, useApp } from "@/store";
import { ApiError, getSession, openProject } from "./api";
import type { MeasureSet, SetSummary } from "./types";

/** A set's counts, as the project lists them. */
export function summarise(set: MeasureSet): SetSummary {
  return {
    name: set.name,
    videos: set.videos.length,
    placed: set.videos.filter((v) => v.placed).length,
    predicted: set.videos.filter((v) => v.predicted).length,
    checkpoint: set.checkpoint,
  };
}

/** Read the project again from the server (its sets and their counts). */
export async function refreshProject(): Promise<void> {
  const session = await getSession().catch(() => null);
  if (session) useApp.getState().setSession(session);
}

/**
 * Open a project folder; when it is not a project yet, ask first, then make it one.
 * Returns false when the user said no or the server refused.
 */
export async function openProjectFolder(path: string, { navigate = true }: { navigate?: boolean } = {}): Promise<boolean> {
  const app = useApp.getState();
  try {
    let project;
    try {
      project = await openProject(path);
    } catch (e) {
      if (!(e instanceof ApiError && e.status === 409 && e.reason === "not_a_project")) throw e;
      const answer = await confirm({
        title: "Make this folder a zephyr project?",
        detail: path,
        confirmLabel: "Make project",
      });
      if (answer !== "confirm") return false;
      project = await openProject(path, true);
    }
    app.setProject(project);
    app.setSetName(rememberedSet(project));
    if (navigate) app.go(resumeStep(currentSet(useApp.getState())));
    void getSession()
      .then((s) => useApp.getState().setSession(s))
      .catch(() => undefined);
    return true;
  } catch (e) {
    app.setNotice(e instanceof ApiError ? e.detail : "Could not open the project");
    return false;
  }
}

/**
 * A new inference project: open (asking first to make it a project) the folder *path*,
 * then ask for the network, then the videos (the Videos step), which land on Snout.
 */
export async function startInferenceProject(path: string): Promise<boolean> {
  if (!(await openProjectFolder(path, { navigate: false }))) return false;
  useNetworkDialog.setState({ open: "new-project" });
  return true;
}

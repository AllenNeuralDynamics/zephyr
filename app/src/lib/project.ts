import { confirm } from "@/components/ConfirmDialog";
import { resumeStep, useApp } from "@/store";
import { ApiError, getSession, openProject } from "./api";

/**
 * Open a project folder; when it is not a project yet, ask first, then make it one.
 * Returns false when the user said no or the server refused.
 */
export async function openProjectFolder(path: string): Promise<boolean> {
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
    const last = project.sets.at(-1) ?? null;
    app.setSetName(last?.name ?? null);
    app.go(resumeStep(last));
    void getSession()
      .then((s) => useApp.getState().setSession(s))
      .catch(() => undefined);
    return true;
  } catch (e) {
    app.setNotice(e instanceof ApiError ? e.detail : "Could not open the project");
    return false;
  }
}

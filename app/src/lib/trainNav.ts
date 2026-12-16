// Navigation of the Train path and between the two paths of a project: which Train steps
// are done and open (from the project's lists and experiments and the runs the server
// lists), where each path is picked up again, and the Welcome entry.
import { currentList, endNewList, rememberedList, setListName, useLists } from "@/stores/lists";
import { loadTrain, useTrain, type TrainState } from "@/stores/train";
import { currentSet, pathOf, resumeStep, useApp, type Path, type Screen, type StepMark, type TrainStep } from "@/store";
import type { ListSummary, ProjectInfo } from "./types";

export type TrainNavState = {
  project: ProjectInfo | null;
  screen: Screen;
  listName: string | null;
} & Pick<TrainState, "experiments" | "runs">;

/** The state the Train rail is computed from, out of the three stores. */
export function trainNavState(): TrainNavState {
  const { project, screen } = useApp.getState();
  const { listName } = useLists.getState();
  const { experiments, runs } = useTrain.getState();
  return { project, screen, listName, experiments, runs };
}

/** The open list when it loads and has clips. */
function usable(state: TrainNavState): ListSummary | null {
  const list = currentList(state.project, state.listName);
  return list && !list.error && list.clips > 0 ? list : null;
}

/** The experiments written for the open list (by its path, as the server lists them). */
function ownExperiments(state: TrainNavState, list: ListSummary): number {
  return (state.experiments ?? []).filter((e) => e.lists.includes(list.path)).length;
}

/** Which Train steps are done, current and still to do. */
export function trainMarks(state: TrainNavState): Record<TrainStep, StepMark> {
  const list = usable(state);
  const runs = state.runs ?? [];
  const done: Record<TrainStep, boolean> = {
    "train-videos": !!list,
    "train-snout": !!list && list.steps.boxes.state === "done",
    labels: !!list && list.steps.labels.state === "done",
    split: !!list && ownExperiments(state, list) > 0,
    run: runs.some((r) => !r.smoke && r.trained),
    results: runs.some((r) => r.scores.length > 0),
  };
  const mark = (step: TrainStep): StepMark => (state.screen === step ? "now" : done[step] ? "done" : "todo");
  return {
    "train-videos": mark("train-videos"),
    "train-snout": mark("train-snout"),
    labels: mark("labels"),
    split: mark("split"),
    run: mark("run"),
    results: mark("results"),
  };
}

/**
 * Which Train steps open from the rail: each once its input exists. Snout: a list with
 * clips; Labels: one with a sensor; Split: crops and a sensor; Train: an experiment;
 * Results: a run.
 */
export function trainOpen(state: TrainNavState): Record<TrainStep, boolean> {
  const list = usable(state);
  const input: Record<TrainStep, boolean> = {
    "train-videos": !!state.project,
    "train-snout": !!list,
    labels: !!list && list.sensed > 0,
    split: !!list && list.boxed > 0 && list.sensed > 0,
    run: (state.project?.experiments.length ?? 0) > 0,
    results: (state.runs?.length ?? 0) > 0,
  };
  const open = (step: TrainStep) => state.screen !== step && input[step];
  return {
    "train-videos": open("train-videos"),
    "train-snout": open("train-snout"),
    labels: open("labels"),
    split: open("split"),
    run: open("run"),
    results: open("results"),
  };
}

/** Where to pick the Train path up again: the first step of the list not done. */
export function resumeTrainStep(list: ListSummary | null): TrainStep {
  if (!list || list.error || list.clips === 0) return "train-videos";
  if (list.steps.boxes.state !== "done") return "train-snout";
  if (list.sensed > 0 && list.steps.labels.state !== "done") return "labels";
  return "split";
}

/** "New clip list…": the Train Videos step's first-time flow, whatever list is open. */
export function startNewList(): void {
  useLists.setState({ newList: true });
  useApp.getState().go("train-videos");
}

/** Open a list of the project where it was left. */
export function openList(name: string): void {
  setListName(name);
  endNewList();
  const project = useApp.getState().project;
  useApp.getState().go(resumeTrainStep(currentList(project, name)));
}

/**
 * Welcome's "Train a network on my setup", with a project open: pick its list (the one
 * last used) or make one, then Videos.
 */
export function enterTrain(): void {
  const project = useApp.getState().project;
  if (!project) return;
  const name = useLists.getState().listName ?? rememberedList(project);
  if (!name || !currentList(project, name)) {
    startNewList();
    return;
  }
  setListName(name);
  useApp.getState().go("train-videos");
}

/** Switch path from the rail or the menu: pick the other path up where it was left. */
export function switchPath(path: Path): void {
  const app = useApp.getState();
  if (pathOf(app.screen) === path) return;
  if (path === "measure") {
    app.go(resumeStep(currentSet(app)));
    return;
  }
  const { listName } = useLists.getState();
  const list = currentList(app.project, listName ?? rememberedList(app.project));
  if (!list) startNewList();
  else {
    setListName(list.name);
    app.go(resumeTrainStep(list));
  }
}

// Entering the Train path, or the project changing while on it, reads the experiments and
// runs again (the rail opens Train and Results from them).
useApp.subscribe((s, prev) => {
  const onTrain = pathOf(s.screen) === "train";
  const entered = onTrain && pathOf(prev.screen) !== "train";
  if (entered || (onTrain && s.project !== prev.project)) void loadTrain();
  if (s.project?.root !== prev.project?.root) useTrain.setState({ experiments: null, runs: null, experiment: null, runId: null });
});

/** The screen that follows a job of each command when the page is opened mid-job. */
const FOLLOWS: Record<string, "run" | "results" | "measure"> = {
  run: "run",
  preprocess: "run",
  evaluate: "results",
  predict: "measure",
};

/**
 * The page opened (or reloaded) while a job of the open project runs: show the step
 * that follows it (training on Train, scoring on Results, predicting on Measure) rather
 * than Welcome. Nothing changes when no job runs or a step is shown already.
 */
export async function followRunningJob(): Promise<void> {
  const app = useApp.getState();
  if (app.screen !== "welcome" || !app.project) return;
  const job = app.jobs.find((j) => j.state === "running" || j.state === "queued");
  const where = job && FOLLOWS[job.command];
  if (!where) return;
  if (where === "measure") {
    app.go(resumeStep(currentSet(app)));
    return;
  }
  const list = currentList(app.project, useLists.getState().listName ?? rememberedList(app.project));
  if (list) setListName(list.name);
  await loadTrain().catch(() => undefined);
  const running = (useTrain.getState().runs ?? []).find((r) => r.running);
  if (running?.experiment) useTrain.setState({ experiment: running.experiment });
  if (useApp.getState().screen === "welcome") useApp.getState().go(where);
}

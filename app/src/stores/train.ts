// The Train path's Split, Train and Results steps: the project's experiments and runs as
// the server last listed them (the step rail opens Train and Results from these), and the
// ones chosen. Owned by those screens (components/train/); add their state here.
import { create } from "zustand";
import { getExperiments, getRuns } from "@/lib/api/train";
import type { ExperimentSummary, RunSummary } from "@/lib/types";

export type TrainState = {
  /** `GET /train/experiments`; null before the first answer. */
  experiments: ExperimentSummary[] | null;
  /** `GET /train/runs`, real runs first; null before the first answer. */
  runs: RunSummary[] | null;
  /** The experiment the Train step runs. */
  experiment: string | null;
  /** The run Results shows. */
  runId: string | null;
};

export const useTrain = create<TrainState>()(() => ({ experiments: null, runs: null, experiment: null, runId: null }));

/** Read the experiments and runs again (each kept as it was when its request fails). */
export async function loadTrain(): Promise<void> {
  const [experiments, runs] = await Promise.allSettled([getExperiments(), getRuns()]);
  useTrain.setState((s) => ({
    experiments: experiments.status === "fulfilled" ? experiments.value : s.experiments,
    runs: runs.status === "fulfilled" ? runs.value : s.runs,
  }));
}

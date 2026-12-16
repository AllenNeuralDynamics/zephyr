// The Train path's Split, Train and Results steps: the project's experiments and runs as
// the server last listed them (the step rail opens Train and Results from these), and the
// ones chosen. Owned by those screens (components/train/); add their state here.
import { create } from "zustand";
import { getExperiments, getRuns } from "@/lib/api/train";
import type { ExperimentSummary, RunSummary } from "@/lib/types";
import { useApp } from "@/store";

/** A side of the split: train, validation (also stops training early), test. */
export type Side = "train" | "val" | "test";

/** The Split form, kept while the user visits other steps (per list). */
export type SplitForm = {
  list: string;
  name: string;
  /** Train, validation and test percentages. */
  shares: [number, number, number];
  draw: number;
  /** Each session's side, or null (not used). */
  sides: Record<string, Side | null>;
  /** "1" or "1, 2, 3". */
  seeds: string;
  epochs: number;
  steps: number;
  /** "": zephyr run's default. */
  device: "" | "cuda" | "cpu";
  amp: "" | "bf16" | "fp16" | "off";
  /** null: zephyr run's default. */
  workers: number | null;
};

export type TrainState = {
  /** `GET /train/experiments`; null before the first answer. */
  experiments: ExperimentSummary[] | null;
  /** `GET /train/runs`, real runs first; null before the first answer. */
  runs: RunSummary[] | null;
  /** The experiment the Train step runs. */
  experiment: string | null;
  /** The run Results shows. */
  runId: string | null;
  /** Run folders opened from elsewhere on Results this session (read only). */
  extra: RunSummary[];
  /** The experiment Split shows in the text editor (null: the form). */
  editing: string | null;
  /** The Split form as left. */
  form: SplitForm | null;
  /** The run the Train step follows, chosen by the user (null: the one training, else the first). */
  pinned: string | null;
  /** Train's Advanced: validation snippets (clips × seconds) and the machine for this run only. */
  options: RunOptions;
};

export type RunOptions = { snippets: boolean; clips: number; seconds: number; device: "" | "cuda" | "cpu"; amp: "" | "bf16" | "fp16" | "off" };
export const DEFAULT_OPTIONS: RunOptions = { snippets: true, clips: 4, seconds: 20, device: "", amp: "" };

export const useTrain = create<TrainState>()(() => ({
  experiments: null,
  runs: null,
  experiment: null,
  runId: null,
  extra: [],
  editing: null,
  form: null,
  pinned: null,
  options: DEFAULT_OPTIONS,
}));

/** Read the experiments and runs again (each kept as it was when its request fails). */
export async function loadTrain(): Promise<void> {
  const [experiments, runs] = await Promise.allSettled([getExperiments(), getRuns()]);
  useTrain.setState((s) => ({
    experiments: experiments.status === "fulfilled" ? experiments.value : s.experiments,
    runs: runs.status === "fulfilled" ? runs.value : s.runs,
  }));
}

/** Put one run's newer summary in the list (or add it). */
export function patchRun(run: RunSummary): void {
  useTrain.setState((s) => {
    if (s.extra.some((r) => r.id === run.id)) return { extra: s.extra.map((r) => (r.id === run.id ? run : r)) };
    const runs = s.runs ?? [];
    return { runs: runs.some((r) => r.id === run.id) ? runs.map((r) => (r.id === run.id ? run : r)) : [...runs, run] };
  });
}

// Another project starts these screens afresh (trainNav resets the lists it reads).
useApp.subscribe((s, prev) => {
  if (s.project?.root !== prev.project?.root) useTrain.setState({ extra: [], editing: null, form: null, pinned: null });
});

/** The experiment the Train step shows: the one chosen, else the first that loads. */
export function currentExperiment(s: Pick<TrainState, "experiments" | "experiment">): ExperimentSummary | null {
  const all = s.experiments ?? [];
  return all.find((e) => e.name === s.experiment) ?? all.find((e) => !e.error) ?? all[0] ?? null;
}

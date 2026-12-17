import { Check } from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { switchPath, trainMarks, trainOpen } from "@/lib/trainNav";
import { cn } from "@/lib/utils";
import { useLists } from "@/stores/lists";
import { useTrain } from "@/stores/train";
import { type Path, type Screen, STEPS, type StepMark, TRAIN_STEPS, pathOf, stepMarks, stepOpen, useApp } from "@/store";

const PATHS: { id: Path; label: string }[] = [
  { id: "measure", label: "Measure" },
  { id: "train", label: "Train" },
];

/** A quiet two-way switch above the steps: the path the rail shows. */
function PathSwitch({ path }: { path: Path }) {
  return (
    <div role="tablist" aria-label="Measure or train" data-tour="path-switch" className="mb-1.5 flex gap-0.5 rounded-md bg-bg p-0.5">
      {PATHS.map((p) => (
        <button
          key={p.id}
          type="button"
          role="tab"
          aria-selected={p.id === path}
          onClick={() => switchPath(p.id)}
          className={cn(
            "flex-1 rounded-[5px] border-0 bg-transparent px-1 py-[3px] text-[11.5px] text-faint hover:text-dim",
            p.id === path && "bg-raise text-text hover:text-text",
          )}
        >
          {p.label}
        </button>
      ))}
    </div>
  );
}

function useTrainSteps() {
  const project = useApp((s) => s.project);
  const screen = useApp((s) => s.screen);
  const listName = useLists((s) => s.listName);
  const experiments = useTrain((s) => s.experiments);
  const runs = useTrain((s) => s.runs);
  const state = { project, screen, listName, experiments, runs };
  return { marks: trainMarks(state), open: trainOpen(state) };
}

/**
 * The steps of the path the user is on (Measure: Videos, Snout, Breathing; Train: Videos,
 * Snout, Labels, Split, Train, Results), with done, current and to-do marks; a step whose
 * input exists opens. The switch above changes path.
 */
export function StepRail() {
  const screen = useApp((s) => s.screen);
  const measureMarks = useApp(useShallow(stepMarks)) as Record<string, StepMark>;
  const measureOpen = useApp(useShallow(stepOpen)) as Record<string, boolean>;
  const train = useTrainSteps();
  const go = useApp((s) => s.go);
  const path = pathOf(screen) ?? "measure";
  const steps: { id: Screen; label: string }[] = path === "train" ? TRAIN_STEPS : STEPS;
  const marks = path === "train" ? (train.marks as Record<string, StepMark>) : measureMarks;
  const open = path === "train" ? (train.open as Record<string, boolean>) : measureOpen;

  return (
    <nav aria-label="Steps" data-tour="steps" className="chrome flex w-[144px] flex-col gap-0.5 border-r border-line bg-panel px-2 py-2.5">
      <PathSwitch path={path} />
      {steps.map((step, i) => {
        const mark = marks[step.id];
        return (
          <button
            key={step.id}
            type="button"
            data-mark={mark}
            aria-current={mark === "now" ? "step" : undefined}
            disabled={!open[step.id]}
            onClick={() => go(step.id)}
            className={cn(
              "flex w-full items-center gap-[9px] rounded-md border-0 bg-transparent px-2 py-[7px] text-left text-dim",
              open[step.id] && "hover:bg-raise",
              mark === "done" && "text-text",
              mark === "now" && "bg-raise font-medium text-text",
            )}
          >
            <i
              className={cn(
                "grid h-[18px] w-[18px] flex-none place-items-center rounded-full border-[1.5px] border-faint text-[10.5px] not-italic",
                mark === "done" && "border-good bg-good font-semibold text-bg",
                mark === "now" && "border-accent text-accent",
              )}
            >
              {mark === "done" ? <Check size={11} strokeWidth={3} /> : i + 1}
            </i>
            <span>{step.label}</span>
          </button>
        );
      })}
    </nav>
  );
}

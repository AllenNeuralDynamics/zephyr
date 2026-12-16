import { Check } from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { cn } from "@/lib/utils";
import { STEPS, stepMarks, stepOpen, useApp } from "@/store";

/** The three steps of the Measure path, with done, current and to-do marks; a step whose input exists opens. */
export function StepRail() {
  const marks = useApp(useShallow(stepMarks));
  const open = useApp(useShallow(stepOpen));
  const go = useApp((s) => s.go);

  return (
    <nav aria-label="Steps" className="chrome flex w-[144px] flex-col gap-0.5 border-r border-line bg-panel px-2 py-2.5">
      {STEPS.map((step, i) => {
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

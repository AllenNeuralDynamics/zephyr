// The project's experiments with what each has run, and one experiment described as the
// Qt Train page's table does (sides, epochs, seeds, the machine).
import { FileCode } from "lucide-react";
import { Button } from "@/components/ui/button";
import { formatPercent } from "@/lib/format";
import type { ExperimentSummary } from "@/lib/types";
import { cn } from "@/lib/utils";

/** "2 runs, 1 scored · 1 smoke", "nothing run yet", "does not load". */
export function runsText(e: ExperimentSummary): string {
  if (e.error) return "does not load";
  const { real, smoke, scored } = e.runs;
  const parts: string[] = [];
  if (real) parts.push(`${real} ${real === 1 ? "run" : "runs"}${scored ? `, ${scored} scored` : ""}`);
  if (smoke) parts.push(`${smoke} smoke`);
  return parts.length ? parts.join(" · ") : "nothing run yet";
}

/** "1 fold × 2 seeds" */
export function shapeText(e: ExperimentSummary): string {
  const f = e.folds.length;
  const s = e.seeds.length;
  return `${f} ${f === 1 ? "fold" : "folds"} × ${s} ${s === 1 ? "seed" : "seeds"}`;
}

export function ExperimentList({
  experiments,
  selected,
  onSelect,
  onEdit,
}: {
  experiments: ExperimentSummary[];
  selected: string | null;
  onSelect: (name: string) => void;
  onEdit: (name: string) => void;
}) {
  if (!experiments.length) return <p className="m-0 px-3 py-2 text-dim">None yet</p>;
  return (
    <ul role="listbox" aria-label="Experiments" className="m-0 grid list-none content-start p-0">
      {experiments.map((e) => (
        <li
          key={e.name}
          role="option"
          aria-selected={e.name === selected}
          onClick={() => onSelect(e.name)}
          className={cn(
            "group grid cursor-pointer grid-cols-[minmax(0,1fr)_auto] items-center gap-x-2 border-l-2 border-transparent px-3 py-1.5 hover:bg-raise/60",
            e.name === selected && "border-accent bg-raise",
          )}
        >
          <span className="mono min-w-0 truncate text-[12px]" title={e.path}>
            {e.name}
          </span>
          <Button
            size="sm"
            variant="ghost"
            className="opacity-70 group-hover:opacity-100"
            aria-label={`Edit ${e.name} as text`}
            title="Edit as text: every setting (augmentation, loss weights, scales…)"
            onClick={(ev) => {
              ev.stopPropagation();
              onEdit(e.name);
            }}
          >
            <FileCode size={13} />
          </Button>
          <span className={cn("col-span-2 text-[11.5px]", e.error ? "text-poor" : "text-faint")}>{runsText(e)}</span>
        </li>
      ))}
    </ul>
  );
}

function Row({ k, children }: { k: string; children: React.ReactNode }) {
  return (
    <>
      <dt className="text-faint">{k}</dt>
      <dd className="m-0 min-w-0 break-words">{children}</dd>
    </>
  );
}

/** One experiment, described: its fold(s), seeds and machine. */
export function ExperimentDetail({ experiment: e }: { experiment: ExperimentSummary }) {
  if (e.error)
    return (
      <pre className="mono m-0 overflow-auto px-3 py-2 text-[11px] whitespace-pre-wrap text-poor" role="alert">
        {e.error}
      </pre>
    );
  const machine = e.machine;
  return (
    <dl aria-label={`${e.name}, described`} className="m-0 grid grid-cols-[auto_minmax(0,1fr)] gap-x-3 gap-y-1 px-3 py-2 text-[11.5px]">
      {e.folds.map((f) => (
        <FoldRows key={f.name} fold={f} named={e.folds.length > 1} />
      ))}
      <Row k="Seeds">
        <span className="mono">{e.seeds.join(", ")}</span>
      </Row>
      <Row k="Machine">
        {[machine?.device ?? "default device", machine?.amp ? `${machine.amp} precision` : null, machine?.num_workers != null ? `${machine.num_workers} workers` : null]
          .filter(Boolean)
          .join(" · ")}
      </Row>
      {!e.inside && (
        <Row k="Runs in">
          <span className="text-warn">{e.output_dir} (outside the project: never trained from here)</span>
        </Row>
      )}
    </dl>
  );
}

function FoldRows({ fold: f, named }: { fold: ExperimentSummary["folds"][number]; named: boolean }) {
  return (
    <>
      {named && (
        <dt className="col-span-2 mono pt-1 text-dim" key={`${f.name}-name`}>
          {f.name}
        </dt>
      )}
      <Row k="Train on">{f.train.join(", ")}</Row>
      <Row k="Stop early on">{f.val ? f.val.join(", ") : `the last ${formatPercent(f.val_fraction ?? 0.1)} of each clip`}</Row>
      <Row k="Test on">
        {Object.entries(f.test)
          .map(([name, groups]) => (name === "test" ? groups.join(", ") : `${name}: ${groups.join(", ")}`))
          .join("; ")}
      </Row>
      <Row k="Epochs">
        <span className="mono">
          {f.epochs} × {f.steps_per_epoch} steps
        </span>
      </Row>
    </>
  );
}

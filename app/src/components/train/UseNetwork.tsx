// "Use this network": a run's best.pt handed to the Measure path, as a new set of videos
// (the Videos step with this network chosen) or as Change network of a set (the dialog
// with this network chosen). Nothing is made until the user goes on there.
import { ChevronDown } from "lucide-react";
import { Button } from "@/components/ui/button";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuSeparator, DropdownMenuTrigger } from "@/components/ui/dropdown-menu";
import { startNewSet } from "@/lib/measureNav";
import { changeNetworkTo } from "@/lib/network";
import { CHECKPOINT_KEY, store } from "@/screens/Videos";
import { resumeStep, useApp } from "@/store";

/** A new set of videos measured with *checkpoint*: the Videos step, the network chosen. */
function measureWith(checkpoint: string): void {
  const project = useApp.getState().project;
  if (!project) return;
  store(CHECKPOINT_KEY + project.root, checkpoint);
  startNewSet();
}

/** Change network of *set* to *checkpoint*: that set's step, the dialog open with it chosen. */
function changeSetNetwork(set: string, checkpoint: string): void {
  const app = useApp.getState();
  const summary = app.project?.sets.find((s) => s.name === set);
  if (!summary) return;
  app.setSetName(set);
  app.go(resumeStep(summary));
  changeNetworkTo(checkpoint);
}

export function UseNetwork({ checkpoint }: { checkpoint: string | null }) {
  const sets = useApp((s) => s.project?.sets ?? []);
  const current = useApp((s) => s.setName);
  const ordered = [...sets].sort((a, b) => Number(b.name === current) - Number(a.name === current)).slice(0, 8);
  return (
    <DropdownMenu modal={false}>
      <DropdownMenuTrigger asChild>
        <Button variant="primary" disabled={!checkpoint} title={checkpoint ?? "No best.pt yet"} data-tour="results-use">
          Use this network <ChevronDown size={13} />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-[260px]">
        <DropdownMenuItem onSelect={() => checkpoint && measureWith(checkpoint)}>Measure new videos with it…</DropdownMenuItem>
        {ordered.length > 0 && <DropdownMenuSeparator />}
        {ordered.map((s) => (
          <DropdownMenuItem key={s.name} onSelect={() => checkpoint && changeSetNetwork(s.name, checkpoint)}>
            <span className="min-w-0 truncate">
              New set of <span className="mono">{s.name}</span>'s videos…
            </span>
          </DropdownMenuItem>
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

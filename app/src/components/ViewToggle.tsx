import { LayoutGrid, List as ListIcon } from "lucide-react";
import { setView, useSelection } from "@/lib/selection";
import { cn } from "@/lib/utils";
import { Button } from "./ui/button";

const VIEWS = [
  ["grid", "Thumbnails", LayoutGrid],
  ["list", "List", ListIcon],
] as const;

/** A Videos step's two views, thumbnails or a list: one for both paths, kept for the session. */
export function ViewToggle({ tour }: { tour?: string }) {
  const view = useSelection((s) => s.view);
  return (
    <div role="radiogroup" aria-label="Show videos as" data-tour={tour} className="flex">
      {VIEWS.map(([id, label, Icon]) => (
        <Button
          key={id}
          size="icon"
          variant="ghost"
          role="radio"
          aria-checked={view === id}
          aria-label={label}
          title={label}
          className={cn(view === id && "text-accent")}
          onClick={() => setView(id)}
        >
          <Icon size={15} />
        </Button>
      ))}
    </div>
  );
}

import { cn } from "@/lib/utils";
import { Tooltip } from "./ui/tooltip";

export type Chip = {
  id: string;
  label: string;
  on: boolean;
  disabled?: boolean;
  /** A tooltip; for a disabled chip, why it is disabled. */
  tip?: string | null;
};

/**
 * A row of joined chips (the mock's `.tog`): each shows or hides something, or (with
 * `radio`) one of them is chosen.
 */
export function Chips({
  label,
  chips,
  onToggle,
  radio = false,
  className,
}: {
  label: string;
  chips: Chip[];
  onToggle: (id: string) => void;
  radio?: boolean;
  className?: string;
}) {
  return (
    <div
      role={radio ? "radiogroup" : "group"}
      aria-label={label}
      className={cn("chrome flex flex-none overflow-hidden rounded-md border border-line", className)}
    >
      {chips.map((c, i) => (
        <Tooltip key={c.id} content={c.tip ?? null} side="bottom">
          <span className={cn("flex", i > 0 && "border-l border-line")} tabIndex={c.disabled && c.tip ? 0 : undefined}>
            <button
              type="button"
              role={radio ? "radio" : undefined}
              aria-checked={radio ? c.on : undefined}
              aria-pressed={radio ? undefined : c.on}
              disabled={c.disabled}
              onClick={() => onToggle(c.id)}
              className={cn(
                "h-[26px] border-0 px-[9px] text-[12px] whitespace-nowrap",
                c.on ? "bg-raise text-text" : "bg-transparent text-dim hover:text-text",
                c.disabled && "cursor-default text-faint hover:text-faint",
              )}
            >
              {c.label}
            </button>
          </span>
        </Tooltip>
      ))}
    </div>
  );
}

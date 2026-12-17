// The list's sessions and the side each is on: train, validation, test or none. A draw
// fills it; a click moves one session (a session is on one side at most).
import type { GroupsInfo } from "@/lib/types";
import { cn } from "@/lib/utils";
import type { Side, SplitForm } from "@/stores/train";
import { SIDES, sideOf } from "./splitForm";

const TONE: Record<Side, string> = {
  train: "border-accent bg-accent/15 text-accent",
  val: "border-warn bg-warn/15 text-warn",
  test: "border-good bg-good/15 text-good",
};

export function SessionsTable({
  form,
  groups,
  onSide,
}: {
  form: SplitForm;
  groups: GroupsInfo["groups"];
  onSide: (group: string, side: Side | null) => void;
}) {
  return (
    <div className="grid min-h-0 grid-rows-[auto_minmax(0,1fr)] overflow-hidden rounded-md border border-line" data-tour="split-sessions">
      <div className="grid grid-cols-[minmax(0,1fr)_52px_repeat(3,76px)] items-center border-b border-line bg-panel px-2 py-1 text-[11.5px] text-dim">
        <span>Session</span>
        <span className="text-right" title="Clips in use (with a sensor)">
          clips
        </span>
        {SIDES.map((s) => (
          <span key={s.id} className="text-center">
            {s.short} <span className="mono text-faint">{sideOf(form, s.id).length}</span>
          </span>
        ))}
      </div>
      <div role="table" aria-label="Sessions" className="min-h-0 overflow-y-auto">
        {groups.map((g) => {
          const side = form.sides[g.name] ?? null;
          return (
            <div
              key={g.name}
              role="row"
              aria-label={g.name}
              className="grid grid-cols-[minmax(0,1fr)_52px_repeat(3,76px)] items-center border-b border-line/60 px-2 py-[3px] last:border-b-0 hover:bg-raise/50"
            >
              <span className={cn("mono min-w-0 truncate text-[12px]", !g.sensed && "text-faint")} title={g.name}>
                {g.name}
              </span>
              <span className="mono text-right text-[11.5px] text-dim" title={`${g.sensed} with a sensor, ${g.excluded} excluded`}>
                {g.clips}
                {g.sensed < g.clips && <span className="text-faint"> ({g.sensed})</span>}
              </span>
              {SIDES.map((s) => {
                const on = side === s.id;
                return (
                  <span key={s.id} className="grid place-items-center">
                    <button
                      type="button"
                      role="radio"
                      aria-checked={on}
                      aria-label={`${g.name}: ${s.label}`}
                      onClick={() => onSide(g.name, on ? null : s.id)}
                      className={cn(
                        "h-[20px] w-[56px] rounded border text-[11px]",
                        on ? TONE[s.id] : "border-line bg-transparent text-faint hover:border-faint hover:text-dim",
                      )}
                    >
                      {on ? s.short : "·"}
                    </button>
                  </span>
                );
              })}
            </div>
          );
        })}
      </div>
    </div>
  );
}

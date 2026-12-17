// The validation snippets a run prints while it trains (never saved): per clip, the
// prediction against the sensor with both sets of inhales, newest epoch first.
import { ChevronLeft, ChevronRight } from "lucide-react";
import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { formatValue } from "@/lib/format";
import type { Snippet } from "@/lib/types";
import { LineChart } from "./LineChart";
import { THEME } from "@/lib/theme";

const ACCENT = THEME.accent;
const DIM = THEME.dim;

export function Snippets({ snippets }: { snippets: Snippet[] }) {
  const [at, setAt] = useState<number | null>(null); // null: the newest
  const index = at === null ? snippets.length - 1 : Math.min(at, snippets.length - 1);
  const shown = snippets[index];
  useEffect(() => {
    if (at !== null && at >= snippets.length) setAt(null);
  }, [at, snippets.length]);

  if (!shown) return <div className="grid h-full place-items-center text-dim">No snippets yet: they come with the first validation</div>;
  return (
    <div className="grid h-full min-h-0 grid-rows-[28px_minmax(0,1fr)] gap-1">
      <div className="flex items-center gap-1 text-[11.5px] text-dim">
        <Button size="icon" variant="ghost" aria-label="Earlier epoch" disabled={index <= 0} onClick={() => setAt(index - 1)}>
          <ChevronLeft size={14} />
        </Button>
        <span className="mono" aria-live="polite">
          epoch {shown.epoch}
        </span>
        <Button
          size="icon"
          variant="ghost"
          aria-label="Later epoch"
          disabled={index >= snippets.length - 1}
          onClick={() => setAt(index + 1 >= snippets.length - 1 ? null : index + 1)}
        >
          <ChevronRight size={14} />
        </Button>
        <span className="flex-1" />
        <span className="inline-flex items-center gap-1">
          <i className="inline-block h-0 w-3 border-t-2" style={{ borderColor: DIM }} /> sensor
        </span>
        <span className="inline-flex items-center gap-1">
          <i className="inline-block h-0 w-3 border-t-2" style={{ borderColor: ACCENT }} /> prediction
        </span>
      </div>
      <div
        className="grid min-h-0 gap-2 overflow-auto"
        style={{ gridTemplateColumns: `repeat(${Math.min(2, shown.clips.length)}, minmax(0, 1fr))`, gridAutoRows: "minmax(120px, 1fr)" }}
        aria-label={`Snippets of epoch ${shown.epoch}`}
      >
        {shown.clips.map((c) => (
          <div key={c.clip_id} className="grid min-h-0 grid-rows-[auto_minmax(0,1fr)] rounded-md border border-line bg-bg p-1.5">
            <div className="flex min-w-0 items-baseline gap-2 text-[11.5px]">
              <span className="mono min-w-0 truncate" title={c.clip_id}>
                {c.clip_id}
              </span>
              <span className="flex-1" />
              {Object.entries(c.scores).map(([k, v]) => (
                <span key={k} className="whitespace-nowrap text-faint">
                  {k.replace("_f1", " F1")} <span className="mono text-dim">{formatValue(v)}</span>
                </span>
              ))}
            </div>
            <LineChart
              label={`Snippet of ${c.clip_id}`}
              legend={false}
              x={c.time}
              formatX={(v) => `${Math.round(v)} s`}
              series={[
                { label: "sensor", color: DIM, values: c.truth, width: 1.25 },
                { label: "prediction", color: ACCENT, values: c.signal, width: 1.25 },
              ]}
              ticks={[
                { x: c.truth_inhale, color: DIM, row: 0 },
                { x: c.inhale, color: ACCENT, row: 1 },
              ]}
            />
          </div>
        ))}
      </div>
    </div>
  );
}

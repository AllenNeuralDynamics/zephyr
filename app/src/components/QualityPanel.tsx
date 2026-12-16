import { ChevronDown } from "lucide-react";
import { useEffect, useState } from "react";
import { formatCount, formatValue } from "@/lib/format";
import type { Quality, Windows } from "@/lib/types";
import { MeasureRows } from "./MeasureRows";
import { ReliabilityPlot } from "./ReliabilityPlot";
import { Button } from "./ui/button";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "./ui/dropdown-menu";
import { Input } from "./ui/input";
import { Tooltip } from "./ui/tooltip";

/** How many windows lie beyond the reference's good range; null without a reference. */
export function outsideCount(windows: Windows | null): { outside: number; total: number } | null {
  if (!windows?.good_range) return null;
  return { outside: windows.windows.filter((w) => w.outside).length, total: windows.windows.length };
}

export type Measure = Quality["measures"][number];

/** What the count line counts, for its tooltip; null for a measure with no worse side. */
export function countTip(measure: Measure): string | null {
  if (measure.better === null) return null;
  const side = measure.better === "higher" ? "below" : "above";
  return `${measure.label} ${side} what this network's well-predicted validation windows scored`;
}

/** "2 of 30 windows beyond the good range", for the measure the windows were scored on. */
export function CountLine({
  windows,
  measure,
  className,
}: {
  windows: Windows | null;
  measure: Measure | undefined;
  className?: string;
}) {
  const c = outsideCount(windows);
  const tip = measure ? countTip(measure) : null;
  if (!c || !tip) return null;
  return (
    <Tooltip content={tip} side="bottom">
      <span className={className}>
        <span className="mono">{c.outside}</span> of <span className="mono">{c.total}</span> windows beyond the good range
      </span>
    </Tooltip>
  );
}

const SHOWN = 3;
/** The split field's step for the arrow keys, as the Qt app's spin box. */
export const SPLIT_STEP = 0.05;

/** *v* moved *steps* of `SPLIT_STEP`, kept in 0..1, without float dust. */
export function stepSplit(v: number, steps: number): number {
  return Math.min(1, Math.max(0, Math.round((v + steps * SPLIT_STEP) * 100) / 100));
}

/** Which measure the count, the quality track and the list's counts follow. */
function MeasurePicker({ measures, measure, onMeasure }: { measures: Measure[]; measure: Measure | undefined; onMeasure: (name: string) => void }) {
  return (
    <div className="flex min-w-0 items-center gap-2 text-dim">
      <span>Measure</span>
      <DropdownMenu modal={false}>
        <DropdownMenuTrigger asChild>
          <Button size="sm" className="min-w-0 gap-1" aria-label="Measure">
            <span className="truncate">{measure?.label ?? "…"}</span>
            <ChevronDown size={12} />
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent className="max-h-[300px] overflow-y-auto">
          {measures.map((m) => (
            <DropdownMenuItem key={m.name} onSelect={() => onMeasure(m.name)}>
              <span className={m.name === measure?.name ? "text-accent" : undefined}>{m.label}</span>
            </DropdownMenuItem>
          ))}
        </DropdownMenuContent>
      </DropdownMenu>
    </div>
  );
}

function SplitField({ value, onChange }: { value: number; onChange: (v: number) => void }) {
  const [text, setText] = useState(String(value));
  useEffect(() => setText(String(value)), [value]);
  const commit = () => {
    const v = Number(text);
    if (text.trim() !== "" && Number.isFinite(v) && v >= 0 && v <= 1) {
      if (v !== value) onChange(v);
    } else setText(String(value));
  };
  const step = (steps: number) => {
    const v = Number(text);
    const next = stepSplit(Number.isFinite(v) ? v : value, steps);
    setText(String(next));
    if (next !== value) onChange(next);
  };
  return (
    <label className="flex items-center gap-2 text-dim">
      <Tooltip content="Splits the reference's windows by the true F1 the network scored on them" side="left">
        <span>Split at true F1 ≥</span>
      </Tooltip>
      <Input
        className="mono h-[24px] w-[64px] px-1.5"
        inputMode="decimal"
        aria-label="Split at true F1"
        value={text}
        onChange={(e) => setText(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => {
          if (e.key === "Enter") commit();
          if (e.key === "Escape") setText(String(value));
          if (e.key === "ArrowUp" || e.key === "ArrowDown") {
            e.preventDefault();
            step(e.key === "ArrowUp" ? 1 : -1);
          }
        }}
      />
    </label>
  );
}

export type QualityPanelProps = {
  /** `"none"`: the set has no quality reports (`404`). */
  quality: Quality | "none" | null;
  stem: string;
  windows: Windows | null;
  onGoodF1: (v: number) => void;
  /** The measure the windows are of (the quality track's); absent: the first. */
  measure?: Measure;
  onMeasure?: (name: string) => void;
};

/** The side panel's quality control: where this video's scores sit, and how honest the network is. */
export function QualityPanel({ quality, stem, windows, onGoodF1, measure, onMeasure }: QualityPanelProps) {
  const [all, setAll] = useState(false);
  if (quality === null) return <p className="m-0 text-faint">…</p>;
  if (quality === "none") return <p className="m-0 text-dim">No quality reports for this set.</p>;
  const measures = all ? quality.measures : quality.measures.slice(0, SHOWN);
  const more = quality.measures.length > SHOWN;
  const cal = quality.calibration;
  const counted = measure ?? quality.measures[0];

  return (
    <>
      {onMeasure && quality.measures.length > 1 && (
        <MeasurePicker measures={quality.measures} measure={counted} onMeasure={onMeasure} />
      )}
      {outsideCount(windows) && counted && countTip(counted) && (
        <>
          <CountLine windows={windows} measure={counted} className="w-fit text-text" />
          <hr className="m-0 w-full border-0 border-t border-line" />
        </>
      )}
      <div className="grid gap-2">
        {quality.has_reference ? (
          <>
            <h3 className="m-0 text-[12.5px] font-semibold">Against videos with a known answer</h3>
            <div className="flex flex-wrap gap-2.5 text-[11.5px] text-dim">
              <span>
                <i className="mr-1 inline-block h-2 w-2 rounded-[2px] bg-good" />
                true F1 ≥ {quality.good_f1}
              </span>
              <span>
                <i className="mr-1 inline-block h-2 w-2 rounded-[2px] bg-poor" />
                below
              </span>
              <span>
                <i className="mr-1 inline-block h-2 w-2 rounded-[2px] bg-accent" />
                this video
              </span>
            </div>
          </>
        ) : (
          <p className="m-0 text-dim">This network has no reference; videos are shown against each other.</p>
        )}
        <MeasureRows quality={quality} stem={stem} measures={measures} />
        {more && (
          <Button variant="link" className="w-fit" onClick={() => setAll(!all)}>
            {all ? "Fewer measures" : `All ${quality.measures.length} measures`}
          </Button>
        )}
        {quality.has_reference && <SplitField value={quality.good_f1} onChange={onGoodF1} />}
      </div>
      {cal && (
        <>
          <hr className="m-0 w-full border-0 border-t border-line" />
          <div className="grid gap-2">
            <h3 className="m-0 text-[12.5px] font-semibold">Network calibration</h3>
            <ReliabilityPlot points={cal.reliability} />
            <dl className="m-0 grid min-w-0 grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-[11.5px] text-dim">
              <dt>Precision</dt>
              <dd className="mono m-0 text-text">{formatValue(cal.precision)}</dd>
              <dt>
                <Tooltip content="Expected calibration error: before and after the fitted correction" side="left">
                  <span>ECE</span>
                </Tooltip>
              </dt>
              <dd className="mono m-0 whitespace-nowrap text-text">
                {formatValue(cal.ece_raw)} → {formatValue(cal.ece)}
              </dd>
              <dt>Inhales used</dt>
              <dd className="mono m-0 text-text">{formatCount(cal.events)}</dd>
            </dl>
          </div>
        </>
      )}
    </>
  );
}

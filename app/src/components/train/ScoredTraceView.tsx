// A test clip's saved trace against its sensor (the run's `traces/`), with the inhales
// the network found and the sensor's, as the Qt Results page draws it: a window of it
// (20 s at first), paged and widened from the bar.
import { ChevronLeft, ChevronRight } from "lucide-react";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { ApiError } from "@/lib/api";
import { getScoredTrace } from "@/lib/api/train";
import { formatTime } from "@/lib/format";
import type { ScoredTrace } from "@/lib/types";
import { Select } from "./Field";
import { LineChart } from "./LineChart";

const ACCENT = "#6CC4FF";
const DIM = "#8A9199";
/** The windows offered, seconds; 0: the whole clip. */
const SPANS = [10, 20, 60, 300, 0];

export function ScoredTraceView({ runId, clip }: { runId: string; clip: string | null }) {
  const [trace, setTrace] = useState<ScoredTrace | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const [span, setSpan] = useState(20);
  const [t0, setT0] = useState(0);
  const box = useRef<HTMLDivElement>(null);
  const [px, setPx] = useState(800);
  useLayoutEffect(() => {
    const w = box.current?.getBoundingClientRect().width ?? 0;
    if (w > 0) setPx(Math.round(w));
  }, []);

  useEffect(() => {
    setT0(0);
    setTrace(null);
  }, [runId, clip]);

  const duration = trace?.duration ?? null;
  useEffect(() => {
    if (!clip) return;
    let live = true;
    setFailed(null);
    const view = span ? { t0, t1: t0 + span } : {};
    getScoredTrace(runId, clip, { px, ...view })
      .then((t) => live && setTrace(t))
      .catch((e) => live && setFailed(e instanceof ApiError ? e.detail : "Could not read the trace"));
    return () => {
      live = false;
    };
  }, [runId, clip, px, span, t0]);

  const whole = !span || (duration !== null && span >= duration);
  const end = duration === null ? null : whole ? duration : Math.min(duration, t0 + span);
  const page = (dir: number) => {
    if (duration === null || whole) return;
    setT0((t) => Math.max(0, Math.min(duration - span, t + dir * span * 0.9)));
  };
  const inside = (xs: number[]) => (whole ? xs : xs.filter((x) => x >= t0 && x <= t0 + span));

  return (
    <div ref={box} className="grid h-full min-h-0 grid-rows-[24px_minmax(0,1fr)] rounded-md border border-line bg-bg p-2 pt-1">
      <div className="flex min-w-0 items-center gap-2 text-[11.5px] text-dim">
        <span className="mono min-w-0 truncate text-text">{clip ?? ""}</span>
        <span className="inline-flex items-center gap-1 text-faint">
          <i className="inline-block h-0 w-3 border-t-2" style={{ borderColor: DIM }} /> sensor
        </span>
        <span className="inline-flex items-center gap-1 text-faint">
          <i className="inline-block h-0 w-3 border-t-2" style={{ borderColor: ACCENT }} /> prediction
        </span>
        <span className="flex-1" />
        {clip && trace && (
          <>
            <Button size="icon" variant="ghost" aria-label="Earlier" disabled={whole || t0 <= 0} onClick={() => page(-1)}>
              <ChevronLeft size={14} />
            </Button>
            <span className="mono whitespace-nowrap">
              {formatTime(whole ? 0 : t0)}–{formatTime(end ?? 0)}
            </span>
            <Button size="icon" variant="ghost" aria-label="Later" disabled={whole || (end ?? 0) >= (duration ?? 0)} onClick={() => page(1)}>
              <ChevronRight size={14} />
            </Button>
            <div className="w-[84px]">
              <Select
                label="Window"
                value={String(span)}
                onChange={(v) => setSpan(Number(v))}
                options={SPANS.map((s) => ({ value: String(s), label: s ? (s < 60 ? `${s} s` : `${s / 60} min`) : "all" }))}
              />
            </div>
          </>
        )}
      </div>
      {!clip ? (
        <div className="grid place-items-center text-dim">Choose a clip to see its trace</div>
      ) : failed ? (
        <div className="grid place-items-center px-4 text-center text-dim">{failed}</div>
      ) : !trace ? (
        <div className="grid place-items-center text-faint" aria-busy="true">
          …
        </div>
      ) : (
        <LineChart
          legend={false}
          label={`Trace of ${clip}`}
          x={trace.prediction.t}
          xRange={whole ? [0, trace.duration] : [t0, t0 + span]}
          formatX={(v) => formatTime(v)}
          series={[
            ...(trace.truth
              ? [
                  {
                    label: "sensor",
                    color: DIM,
                    values: alignTo(trace.prediction.t, trace.truth.t, trace.truth.hi),
                    lows: alignTo(trace.prediction.t, trace.truth.t, trace.truth.lo),
                    width: 1,
                  },
                ]
              : []),
            { label: "prediction", color: ACCENT, values: trace.prediction.hi, lows: trace.prediction.lo, width: 1 },
          ]}
          ticks={[
            ...(trace.truth_inhale ? [{ x: inside(trace.truth_inhale), color: DIM, row: 0 }] : []),
            { x: inside(trace.inhale), color: ACCENT, row: 1 },
          ]}
        />
      )}
    </div>
  );
}

/** *values* at times *t* resampled onto *at* (nearest bucket; both are the same grid in practice). */
export function alignTo(at: number[], t: number[], values: (number | null)[]): (number | null)[] {
  if (t.length === at.length && t.every((v, i) => v === at[i])) return values;
  let j = 0;
  return at.map((x) => {
    while (j + 1 < t.length && Math.abs(t[j + 1]! - x) <= Math.abs(t[j]! - x)) j++;
    return values[j] ?? null;
  });
}

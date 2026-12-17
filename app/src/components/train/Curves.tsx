// A run's training curves from its history: the losses, and the validation scores on
// whole clips with the epoch best.pt came from, in two panels.
import type { HistoryRow } from "@/lib/types";
import { LineChart } from "./LineChart";
import { THEME } from "@/lib/theme";

const ACCENT = THEME.accent;
const GOOD = THEME.good;
const WARN = THEME.warn;
const DIM = THEME.dim;
const TEXT = THEME.text;

const val = (rows: HistoryRow[], key: string) =>
  rows.map((r) => (typeof r[key] === "number" && Number.isFinite(r[key]) ? (r[key] as number) : null));

/** Whether a series has gaps (scored every few epochs): drawn with dots. */
const sparse = (values: (number | null)[]) => values.some((v) => v === null) && values.some((v) => v !== null);

export function Curves({ rows, planned, className }: { rows: HistoryRow[]; planned: number | null; className?: string }) {
  const x = rows.map((r) => r.epoch + 1);
  const last = Math.max(planned ?? 0, x.at(-1) ?? 1, 2);
  const range: [number, number] = [1, last];
  const best = rows.filter((r) => r.since_best === 0).at(-1);
  const marks = best ? [{ x: best.epoch + 1, color: ACCENT, label: `best.pt, epoch ${best.epoch + 1}` }] : [];
  const scores = [
    { label: "correlation", color: ACCENT, values: val(rows, "xcorr") },
    { label: "inhale F1", color: GOOD, values: val(rows, "inhale_f1") },
    { label: "exhale F1", color: WARN, values: val(rows, "exhale_f1") },
    { label: "correlation (EMA)", color: DIM, values: val(rows, "ema_xcorr"), dashed: true },
  ].filter((s) => s.values.some((v) => v !== null));
  return (
    <div className={`grid min-h-0 grid-cols-2 gap-3 ${className ?? ""}`} data-testid="curves">
      <LineChart
        title="Loss"
        label="Loss by epoch"
        x={x}
        xRange={range}
        xLabel="epoch"
        wholeX
        series={[
          { label: "train", color: TEXT, values: val(rows, "train_loss"), width: 1.25 },
          { label: "validation", color: ACCENT, values: val(rows, "val_loss"), dots: sparse(val(rows, "val_loss")) },
        ]}
        marks={marks}
      />
      <LineChart
        title="Validation, whole clips"
        label="Validation scores by epoch"
        x={x}
        xRange={range}
        xLabel="epoch"
        wholeX
        yRange={[0, 1]}
        series={scores.map((s) => ({ ...s, dots: sparse(s.values) }))}
      />
    </div>
  );
}

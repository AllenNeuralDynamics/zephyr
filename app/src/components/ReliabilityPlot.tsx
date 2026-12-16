import { formatCount, formatPercent } from "@/lib/format";

type Point = { predicted: number; observed: number; n: number };

// Drawn in a 240-unit-wide box, the side panel's content width, so its text is at its stated size.
const W = 240;
const L = 30; // room for "observed" and the y ticks
const R = 8;
const T = 6;
const S_Y = 164;
const S_X = W - L - R;
const H = T + S_Y + 34; // the x ticks and "predicted" below
const FONT = "'IBM Plex Mono', ui-monospace, monospace";

/** Predicted against observed onset probability: the diagonal is a perfectly honest network; dot area follows `n`. */
export function ReliabilityPlot({ points }: { points: Point[] }) {
  const maxN = Math.max(1, ...points.map((p) => p.n));
  const x = (v: number) => L + Math.min(Math.max(v, 0), 1) * S_X;
  const y = (v: number) => T + S_Y - Math.min(Math.max(v, 0), 1) * S_Y;
  const tick = { fontSize: 10, fill: "var(--dim)", fontFamily: FONT } as const;
  const label = { fontSize: 11, fill: "var(--dim)" } as const;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block h-auto w-full" role="img" aria-label="Calibration">
      <rect x={L} y={T} width={S_X} height={S_Y} fill="none" stroke="var(--line)" />
      <path d={`M${x(0)} ${y(0)}L${x(1)} ${y(1)}`} stroke="var(--faint)" strokeDasharray="3 3" />
      {points.map((p, i) => (
        <circle
          key={i}
          cx={x(p.predicted)}
          cy={y(p.observed)}
          r={2.5 + 6 * Math.sqrt(p.n / maxN)}
          fill="var(--good)"
          stroke="var(--panel)"
          strokeWidth={1.5}
        >
          <title>{`Predicted ${formatPercent(p.predicted)}, observed ${formatPercent(p.observed)} (n ${formatCount(p.n)})`}</title>
        </circle>
      ))}
      <text x={x(0)} y={T + S_Y + 14} textAnchor="middle" {...tick}>
        0
      </text>
      <text x={x(1)} y={T + S_Y + 14} textAnchor="middle" {...tick}>
        1
      </text>
      <text x={L - 6} y={y(0) + 3.5} textAnchor="end" {...tick}>
        0
      </text>
      <text x={L - 6} y={y(1) + 7} textAnchor="end" {...tick}>
        1
      </text>
      <text x={L + S_X / 2} y={H - 4} textAnchor="middle" {...label}>
        predicted
      </text>
      <text x={10} y={T + S_Y / 2} textAnchor="middle" transform={`rotate(-90 10 ${T + S_Y / 2})`} {...label}>
        observed
      </text>
    </svg>
  );
}

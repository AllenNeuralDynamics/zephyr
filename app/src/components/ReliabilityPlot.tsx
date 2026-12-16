import { formatPercent } from "@/lib/format";

type Point = { predicted: number; observed: number; n: number };

/** Predicted against observed onset probability: the diagonal is a perfectly honest network; dot area follows `n`. */
export function ReliabilityPlot({ points, size = 84 }: { points: Point[]; size?: number }) {
  const maxN = Math.max(1, ...points.map((p) => p.n));
  const L = 14;
  const T = 4;
  const S = 86;
  const x = (v: number) => L + Math.min(Math.max(v, 0), 1) * S;
  const y = (v: number) => T + S - Math.min(Math.max(v, 0), 1) * S;
  return (
    <svg viewBox="0 0 104 104" width={size} height={size} className="block flex-none" role="img" aria-label="Calibration">
      <rect x={L} y={T} width={S} height={S} fill="none" stroke="var(--line)" />
      <path d={`M${L} ${T + S}L${L + S} ${T}`} stroke="var(--faint)" strokeDasharray="3 3" />
      {points.map((p, i) => (
        <circle
          key={i}
          cx={x(p.predicted)}
          cy={y(p.observed)}
          r={2 + 5 * Math.sqrt(p.n / maxN)}
          fill="var(--good)"
          stroke="var(--panel)"
          strokeWidth={1.5}
        >
          <title>{`Predicted ${formatPercent(p.predicted)}, observed ${formatPercent(p.observed)} (n ${p.n})`}</title>
        </circle>
      ))}
      <text x={L + S / 2} y={102} textAnchor="middle" fontSize={8} fill="var(--dim)">
        predicted
      </text>
      <text x={8} y={T + S / 2} textAnchor="middle" fontSize={8} fill="var(--dim)" transform={`rotate(-90 8 ${T + S / 2})`}>
        observed
      </text>
    </svg>
  );
}

import { formatValue } from "@/lib/format";
import type { QRow, Quality } from "@/lib/types";

const COLOURS = { good: "var(--good)", poor: "var(--poor)", video: "var(--accent)", other: "var(--faint)" } as const;
const W = 240;

type Drawn = { row: QRow; colour: string; line: number; faint?: boolean };

/** The rows a measure draws: good, poor and this video; without a reference, the other videos and this one. */
export function rowsFor(rows: QRow[], stem: string): Drawn[] {
  const good = rows.find((r) => r.kind === "good");
  const poor = rows.find((r) => r.kind === "poor");
  const mine = rows.find((r) => r.kind === "video" && r.stem === stem);
  const out: Drawn[] = [];
  if (good || poor) {
    if (good) out.push({ row: good, colour: COLOURS.good, line: 0 });
    if (poor) out.push({ row: poor, colour: COLOURS.poor, line: 1 });
    if (mine) out.push({ row: mine, colour: COLOURS.video, line: 2 });
  } else {
    for (const r of rows) {
      if (r.kind === "video" && r.stem !== stem) out.push({ row: r, colour: COLOURS.other, line: 0, faint: true });
    }
    if (mine) out.push({ row: mine, colour: COLOURS.video, line: 1 });
  }
  return out.filter((d) => d.row.spread !== null);
}

function Spread({ d, x, y }: { d: Drawn; x: (v: number) => number; y: number }) {
  const [p05, p25, p50, p75, p95] = d.row.spread!;
  return (
    <g opacity={d.faint ? 0.6 : 1}>
      <title>{`${d.row.label}: median ${formatValue(p50)}, 5–95% ${formatValue(p05)}–${formatValue(p95)} (n ${d.row.n})`}</title>
      <path d={`M${x(p05)} ${y}H${x(p95)}`} stroke={d.colour} strokeWidth={1.5} vectorEffect="non-scaling-stroke" />
      <rect
        x={x(p25)}
        y={y - 3.5}
        width={Math.max(0.5, x(p75) - x(p25))}
        height={7}
        rx={2}
        fill={d.colour}
        fillOpacity={d.faint ? 0.15 : 0.35}
        stroke={d.colour}
        strokeWidth={1}
        vectorEffect="non-scaling-stroke"
      />
      <path d={`M${x(p50)} ${y - 4.5}v9`} stroke={d.colour} strokeWidth={2.5} vectorEffect="non-scaling-stroke" />
    </g>
  );
}

/** One row per measure: a 5–95% whisker, a 25–75% box and a median tick for each group, and this video's median. */
export function MeasureRows({
  quality,
  stem,
  measures,
}: {
  quality: Quality;
  stem: string;
  measures: Quality["measures"];
}) {
  return (
    <>
      {measures.map((m) => {
        const drawn = rowsFor(quality.rows[m.name] ?? [], stem);
        const mine = drawn.find((d) => d.row.kind === "video" && d.row.stem === stem);
        const lines = Math.max(1, ...drawn.map((d) => d.line + 1));
        let lo = Math.min(...drawn.map((d) => d.row.spread![0]));
        let hi = Math.max(...drawn.map((d) => d.row.spread![4]));
        if (!Number.isFinite(lo) || !Number.isFinite(hi)) [lo, hi] = [0, 1];
        const pad = (hi - lo) * 0.04 || 0.5;
        const x = (v: number) => ((v - (lo - pad)) / (hi - lo + 2 * pad)) * W;
        const h = 1 + lines * 11;
        return (
          <div key={m.name} className="grid gap-0.5" data-measure={m.name}>
            <div className="flex justify-between gap-2">
              <span className="truncate">{m.label}</span>
              <span className="mono text-dim">{formatValue(mine?.row.spread?.[2])}</span>
            </div>
            <svg
              viewBox={`0 0 ${W} ${h}`}
              preserveAspectRatio="none"
              className="block w-full"
              style={{ height: h }}
              aria-label={`${m.label} spread`}
              role="img"
            >
              {drawn.map((d, i) => (
                <Spread key={i} d={d} x={x} y={6 + d.line * 11} />
              ))}
            </svg>
          </div>
        );
      })}
    </>
  );
}

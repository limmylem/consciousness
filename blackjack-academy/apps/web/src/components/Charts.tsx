import { FAN_PERCENTILES, type FanPoint } from '@bja/engine';
import { money } from '../lib/format';

/** Percentile fan chart of cumulative results over hours. */
export function FanChart({ points, unit = 'chips' }: { points: FanPoint[]; unit?: string }) {
  const W = 600;
  const H = 240;
  const P = 40;
  const all = points.flatMap((p) => p.values);
  const lo = Math.min(0, ...all);
  const hi = Math.max(0, ...all);
  const span = hi - lo || 1;
  const maxH = points[points.length - 1]?.hour || 1;
  const x = (h: number) => P + (h / maxH) * (W - P - 10);
  const y = (v: number) => 10 + (1 - (v - lo) / span) * (H - 40);
  const line = (k: number) => points.map((p) => `${x(p.hour)},${y(p.values[k])}`).join(' ');
  const band = (a: number, b: number) =>
    `${points.map((p) => `${x(p.hour)},${y(p.values[a])}`).join(' ')} ${[...points]
      .reverse()
      .map((p) => `${x(p.hour)},${y(p.values[b])}`)
      .join(' ')}`;
  const last = points[points.length - 1];
  return (
    <figure className="space-y-1">
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full"
        role="img"
        aria-label={`After ${maxH} hours: 5th percentile ${money(last.values[0])}, median ${money(last.values[2])}, 95th percentile ${money(last.values[4])} ${unit}`}
      >
        <polygon points={band(0, 4)} fill="#0f766e" fillOpacity="0.18" />
        <polygon points={band(1, 3)} fill="#0f766e" fillOpacity="0.3" />
        <polyline points={line(2)} fill="none" stroke="#0f766e" strokeWidth="2" />
        <line
          x1={P}
          x2={W - 10}
          y1={y(0)}
          y2={y(0)}
          stroke="currentColor"
          strokeOpacity="0.6"
          strokeDasharray="5 4"
        />
        <text x={P - 4} y={y(0) + 4} fontSize="10" textAnchor="end" fill="currentColor">
          0
        </text>
        <text x={P - 4} y={y(hi) + 8} fontSize="10" textAnchor="end" fill="currentColor">
          {money(hi)}
        </text>
        <text x={P - 4} y={y(lo)} fontSize="10" textAnchor="end" fill="currentColor">
          {money(lo)}
        </text>
        <text x={W - 10} y={H - 8} fontSize="10" textAnchor="end" fill="currentColor">
          {maxH} h
        </text>
        <text x={P} y={H - 8} fontSize="10" fill="currentColor">
          0 h
        </text>
      </svg>
      <figcaption className="muted text-xs">
        Shaded bands: {FAN_PERCENTILES[0]}th–{FAN_PERCENTILES[4]}th and {FAN_PERCENTILES[1]}th–
        {FAN_PERCENTILES[3]}th percentiles of the total result; line: median. Normal approximation
        from the simulated mean and SD.
      </figcaption>
    </figure>
  );
}

/** Histogram of values (e.g. session results). */
export function Histogram({
  values,
  bins = 30,
  label,
}: {
  values: number[];
  bins?: number;
  label: string;
}) {
  if (!values.length) return null;
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  const w = (hi - lo) / bins || 1;
  const counts = new Array(bins).fill(0);
  for (const v of values) counts[Math.min(bins - 1, Math.floor((v - lo) / w))]++;
  const max = Math.max(...counts);
  const W = 600;
  const H = 160;
  const bw = W / bins;
  return (
    <svg viewBox={`0 0 ${W} ${H + 16}`} className="w-full" role="img" aria-label={label}>
      {counts.map((c, i) => {
        const mid = lo + (i + 0.5) * w;
        const h = (c / max) * H;
        return (
          <rect
            key={i}
            x={i * bw + 1}
            y={H - h}
            width={bw - 2}
            height={h}
            fill={mid >= 0 ? '#009e73' : '#d55e00'}
          />
        );
      })}
      <text x="0" y={H + 13} fontSize="11" fill="currentColor">
        {money(lo)}
      </text>
      <text x={W} y={H + 13} fontSize="11" textAnchor="end" fill="currentColor">
        {money(hi)}
      </text>
    </svg>
  );
}

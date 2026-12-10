import {
  cellCode,
  CODE_LABEL,
  HARD_ROWS,
  PAIR_ROWS,
  SOFT_ROWS,
  UPCARDS,
  type Chart,
  type CellKind,
} from '@bja/engine';
import { upLabel } from '../lib/format';

const HARD_SHOWN = HARD_ROWS.filter((t) => t >= 5 && t <= 17);
const SOFT_SHOWN = SOFT_ROWS.filter((t) => t >= 13 && t <= 20);

export function rowLabel(kind: CellKind, row: number): string {
  if (kind === 'hard') return row === 17 ? '17+' : String(row);
  if (kind === 'soft') return `A,${row - 11}`;
  return row === 1 ? 'A,A' : row === 10 ? '10,10' : `${row},${row}`;
}

/** Strategy chart grid. Optional `heat` (0..1 accuracy per cell key) overlays a weak-spot map. */
export function ChartGrid({
  chart,
  kind,
  heat,
  onCell,
}: {
  chart: Chart;
  kind: CellKind;
  heat?: (key: string) => number | null;
  onCell?: (kind: CellKind, row: number, up: number) => void;
}) {
  const rows = kind === 'hard' ? HARD_SHOWN : kind === 'soft' ? SOFT_SHOWN : PAIR_ROWS;
  const title = kind === 'hard' ? 'Hard totals' : kind === 'soft' ? 'Soft totals' : 'Pairs';
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-separate border-spacing-0.5 text-center text-xs sm:text-sm">
        <caption className="mb-1 text-left font-semibold">{title}</caption>
        <thead>
          <tr>
            <th scope="col" className="muted px-1 text-left font-normal">
              You \ Dealer
            </th>
            {UPCARDS.map((u) => (
              <th scope="col" key={u} className="px-1 font-semibold">
                {upLabel(u)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row}>
              <th scope="row" className="px-1 text-left font-semibold whitespace-nowrap">
                {rowLabel(kind, row)}
              </th>
              {UPCARDS.map((up) => {
                const cell = chart[kind][row][up];
                const code = cellCode(cell);
                const h = heat?.(`${kind}:${row}:${up}`);
                const label = `${rowLabel(kind, row)} vs ${upLabel(up)}: ${CODE_LABEL[code]}`;
                const content = (
                  <span className="relative block min-w-7 rounded px-0.5 py-1 font-bold">
                    {code}
                    {h !== null && h !== undefined && (
                      <span
                        aria-hidden
                        className="absolute inset-0 rounded"
                        style={{
                          boxShadow: `inset 0 0 0 3px rgba(220,38,38,${Math.max(0, 1 - h).toFixed(2)})`,
                        }}
                      />
                    )}
                  </span>
                );
                return (
                  <td key={up} className={`code-${code} rounded p-0`} title={label}>
                    {onCell ? (
                      <button
                        type="button"
                        className="w-full"
                        aria-label={label}
                        onClick={() => onCell(kind, row, up)}
                      >
                        {content}
                      </button>
                    ) : (
                      <span aria-label={label}>{content}</span>
                    )}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function ChartLegend() {
  const codes = ['H', 'S', 'D', 'Ds', 'P', 'R', 'Rs', 'Rp'] as const;
  return (
    <ul className="grid grid-cols-1 gap-1 text-xs">
      {codes.map((c) => (
        <li key={c} className="flex items-center gap-2">
          <span className={`code-${c} inline-block w-8 rounded py-0.5 text-center font-bold`}>
            {c}
          </span>
          <span>{CODE_LABEL[c]}</span>
        </li>
      ))}
    </ul>
  );
}

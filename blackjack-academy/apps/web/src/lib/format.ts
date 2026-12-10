export function pct(x: number, digits = 2): string {
  if (!Number.isFinite(x)) return x > 0 ? '∞' : '−∞';
  const s = (x * 100).toFixed(digits);
  return `${s.replace('-', '−')}%`;
}

export function signedPct(x: number, digits = 2): string {
  const s = pct(x, digits);
  return x > 0 ? `+${s}` : s;
}

export function num(x: number, digits = 0): string {
  if (!Number.isFinite(x)) return x > 0 ? '∞' : '−∞';
  return x
    .toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: digits })
    .replace('-', '−');
}

export function money(x: number): string {
  const s = Math.abs(x).toLocaleString(undefined, { maximumFractionDigits: 0 });
  return `${x < 0 ? '−' : ''}${s}`;
}

export function seconds(ms: number): string {
  if (!Number.isFinite(ms)) return '—';
  return `${(ms / 1000).toFixed(1)} s`;
}

export function dayKey(t: number = Date.now()): string {
  const d = new Date(t);
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
}

/** Consecutive practice days ending today (or yesterday). */
export function streak(days: readonly string[], now: number = Date.now()): number {
  const set = new Set(days);
  let n = 0;
  const d = new Date(now);
  if (!set.has(dayKey(d.getTime()))) d.setDate(d.getDate() - 1);
  while (set.has(dayKey(d.getTime()))) {
    n++;
    d.setDate(d.getDate() - 1);
  }
  return n;
}

export const ACTION_LABEL = {
  hit: 'Hit',
  stand: 'Stand',
  double: 'Double',
  split: 'Split',
  surrender: 'Surrender',
} as const;
export const ACTION_KEY = {
  hit: 'H',
  stand: 'S',
  double: 'D',
  split: 'P',
  surrender: 'R',
} as const;

export function upLabel(v: number): string {
  return v === 1 ? 'A' : String(v);
}

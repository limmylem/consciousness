/**
 * Basic strategy chart generation for any rule set, chart lookup, and the EV
 * cost of a decision. Nothing here is hardcoded: every cell is the argmax of
 * solver EVs (see docs/DESIGN.md §2.2 and D-005).
 */
import { type Card, cardValue, fullComposition } from '../cards';
import { totalOfValues } from '../hand';
import type { Action } from '../round';
import { canDoubleTotal, type Rules, strategyKey } from '../rules';
import { type ActionEVs, rankActions } from './evs';
import { FiniteUpcardSolver } from './finite';
import { InfiniteSolver } from './infinite';

/** Upcards in display order: 2..10 then A. Values (A = 1). */
export const UPCARDS: readonly number[] = [2, 3, 4, 5, 6, 7, 8, 9, 10, 1];
export const HARD_ROWS: readonly number[] = [
  4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
];
export const SOFT_ROWS: readonly number[] = [12, 13, 14, 15, 16, 17, 18, 19, 20, 21];
export const PAIR_ROWS: readonly number[] = [2, 3, 4, 5, 6, 7, 8, 9, 10, 1];

export type CellKind = 'hard' | 'soft' | 'pair';

export interface Cell {
  /** Allowed first actions sorted by EV, best first. Play the first legal one. */
  order: Action[];
  /** EV per unit bet of each allowed first action. */
  evs: ActionEVs;
  /** True when the EVs come from two-card starting hands (vs a representative total). */
  exact: boolean;
}

export interface Chart {
  key: string;
  rules: Rules;
  model: 'infinite' | 'finite';
  /** hard[total][up] etc.; `up` is the card value (A = 1). */
  hard: Record<number, Record<number, Cell>>;
  soft: Record<number, Record<number, Cell>>;
  pair: Record<number, Record<number, Cell>>;
}

function makeCell(evs: ActionEVs, exact: boolean): Cell {
  return { order: rankActions(evs), evs, exact };
}

/** Infinite-deck chart (the total-dependent strategy). */
export function generateInfiniteChart(rules: Rules, probs?: readonly number[]): Chart {
  const s = new InfiniteSolver(rules, probs);
  const chart: Chart = {
    key: strategyKey(rules),
    rules,
    model: 'infinite',
    hard: {},
    soft: {},
    pair: {},
  };
  for (const t of HARD_ROWS) {
    chart.hard[t] = {};
    for (const up of UPCARDS) chart.hard[t][up] = makeCell(s.initialEVs(t, false, up), true);
  }
  for (const t of SOFT_ROWS) {
    chart.soft[t] = {};
    for (const up of UPCARDS) chart.soft[t][up] = makeCell(s.initialEVs(t, true, up), true);
  }
  for (const x of PAIR_ROWS) {
    chart.pair[x] = {};
    const tv = totalOfValues([x, x]);
    for (const up of UPCARDS)
      chart.pair[x][up] = makeCell(s.initialEVs(tv.total, tv.soft, up, x), true);
  }
  return chart;
}

type Acc = Map<string, { w: number; evs: Record<string, number> }>;

function accumulate(acc: Acc, key: string, w: number, evs: ActionEVs): void {
  let a = acc.get(key);
  if (!a) {
    a = { w: 0, evs: {} };
    acc.set(key, a);
  }
  a.w += w;
  for (const [k, v] of Object.entries(evs)) a.evs[k] = (a.evs[k] ?? 0) + w * (v as number);
}

export interface TwoCardHand {
  a: number;
  b: number;
  up: number;
  /** Probability of this (unordered) hand and upcard being dealt. */
  w: number;
  evs: ActionEVs;
}

/**
 * Composition-dependent EVs for every two-card hand against every upcard in a
 * full shoe of `rules.decks` decks. Expensive: run it in a worker.
 */
export function finiteTwoCardEVs(
  rules: Rules,
  onProgress?: (done: number, total: number) => void,
): TwoCardHand[] {
  const shoe = fullComposition(rules.decks);
  const N = rules.decks * 52;
  const out: TwoCardHand[] = [];
  let done = 0;
  for (const up of UPCARDS) {
    const solver = new FiniteUpcardSolver(rules, shoe, up);
    const pUp = shoe[up] / N;
    for (let a = 1; a <= 10; a++) {
      for (let b = a; b <= 10; b++) {
        const ca = shoe[a] - (a === up ? 1 : 0);
        const cb = shoe[b] - (b === up ? 1 : 0) - (a === b ? 1 : 0);
        if (ca <= 0 || cb <= 0) continue;
        const ordered = (ca / (N - 1)) * (cb / (N - 2));
        const w = pUp * ordered * (a === b ? 1 : 2);
        const isBJ = (a === 1 && b === 10) || (a === 10 && b === 1);
        const evs = isBJ ? {} : solver.initialEVs(a, b);
        out.push({ a, b, up, w, evs });
      }
    }
    done++;
    onProgress?.(done, UPCARDS.length);
  }
  return out;
}

/** Cell a two-card hand belongs to when it is played (pairs → pair cell). */
export function cellOf(a: number, b: number): { kind: CellKind; row: number } {
  if (a === b) return { kind: 'pair', row: a };
  const t = totalOfValues([a, b]);
  return { kind: t.soft ? 'soft' : 'hard', row: t.total };
}

/**
 * Finite-deck chart: each cell's EVs are the probability-weighted average of
 * the composition-dependent EVs of the two-card hands in that cell. Cells
 * with no two-card hand (hard 4, 20, 21, soft 12, 21) use the infinite solver
 * with the full-shoe probabilities.
 */
export function generateFiniteChart(rules: Rules, hands?: TwoCardHand[]): Chart {
  const all = hands ?? finiteTwoCardEVs(rules);
  const acc: Acc = new Map();
  for (const h of all) {
    if (Object.keys(h.evs).length === 0) continue;
    const c = cellOf(h.a, h.b);
    accumulate(acc, `${c.kind}:${c.row}:${h.up}`, h.w, h.evs);
  }
  const base = generateInfiniteChart(
    rules,
    fullComposition(rules.decks).map((n) => n / (rules.decks * 52)),
  );
  const chart: Chart = { ...base, model: 'finite' };
  for (const kind of ['hard', 'soft', 'pair'] as const) {
    const table = chart[kind];
    for (const row of Object.keys(table).map(Number)) {
      for (const up of UPCARDS) {
        const a = acc.get(`${kind}:${row}:${up}`);
        if (!a || a.w === 0) {
          table[row][up] = { ...table[row][up], exact: false };
          continue;
        }
        const evs: ActionEVs = {};
        for (const [k, v] of Object.entries(a.evs)) evs[k as Action] = v / a.w;
        table[row][up] = makeCell(evs, true);
      }
    }
  }
  return chart;
}

/** The chart of record for a rule set: composition-dependent averaged (D-005). */
export function generateChart(rules: Rules): Chart {
  return generateFiniteChart(rules);
}

const chartCache = new Map<string, Chart>();

/** Cached chart. Takes one to two seconds the first time: call it from a worker in the UI. */
export function getChart(rules: Rules): Chart {
  const key = strategyKey(rules);
  let c = chartCache.get(key);
  if (!c) {
    c = generateChart(rules);
    chartCache.set(key, c);
  }
  return c;
}

export function primeChartCache(chart: Chart): void {
  chartCache.set(chart.key, chart);
}

/** Which cell applies to a hand given the legal actions. */
export function cellFor(
  chart: Chart,
  values: readonly number[],
  up: number,
  legal: readonly Action[],
): Cell {
  if (values.length === 2 && values[0] === values[1] && legal.includes('split')) {
    return chart.pair[values[0]][up];
  }
  const t = totalOfValues(values);
  if (t.soft) return chart.soft[Math.max(12, t.total)][up];
  return chart.hard[Math.max(4, Math.min(21, t.total))][up];
}

/** Basic strategy action for a hand given what is legal right now. */
export function recommend(
  chart: Chart,
  cards: readonly Card[],
  upcard: Card,
  legal: readonly Action[],
): Action {
  const values = cards.map(cardValue);
  const cell = cellFor(chart, values, cardValue(upcard), legal);
  for (const a of cell.order) if (legal.includes(a)) return a;
  // Fallback: hit/stand comparison from the cell.
  return (cell.evs.hit ?? -1) > (cell.evs.stand ?? -1) && legal.includes('hit') ? 'hit' : 'stand';
}

export function recommendValues(
  chart: Chart,
  values: readonly number[],
  up: number,
  legal: readonly Action[],
): Action {
  const cell = cellFor(chart, values, up, legal);
  for (const a of cell.order) if (legal.includes(a)) return a;
  return legal.includes('stand') ? 'stand' : legal[0];
}

/**
 * EV cost (per unit bet, ≥ 0) of choosing `chosen` instead of the best legal
 * action, from the cell EVs. Returns 0 when the cell has no EV for the action.
 */
export function mistakeCost(cell: Cell, chosen: Action, legal: readonly Action[]): number {
  const best = cell.order.find((a) => legal.includes(a));
  if (!best) return 0;
  const bv = cell.evs[best];
  const cv = cell.evs[chosen];
  if (bv === undefined || cv === undefined) return 0;
  return Math.max(0, bv - cv);
}

/** Chart code for display: H, S, D (double else hit), Ds (double else stand), P, R (surrender else hit), Rs, Rp. */
export type ChartCode = 'H' | 'S' | 'D' | 'Ds' | 'P' | 'R' | 'Rs' | 'Rp';

export function cellCode(cell: Cell): ChartCode {
  const [first, ...rest] = cell.order;
  const after = (excluded: Action[]): Action | undefined => rest.find((a) => !excluded.includes(a));
  switch (first) {
    case 'hit':
      return 'H';
    case 'stand':
      return 'S';
    case 'split':
      return 'P';
    case 'double':
      return after(['split', 'surrender']) === 'stand' ? 'Ds' : 'D';
    case 'surrender': {
      const f = after(['double']);
      return f === 'split' ? 'Rp' : f === 'stand' ? 'Rs' : 'R';
    }
    default:
      return 'H';
  }
}

export const CODE_LABEL: Record<ChartCode, string> = {
  H: 'Hit',
  S: 'Stand',
  D: 'Double if allowed, otherwise hit',
  Ds: 'Double if allowed, otherwise stand',
  P: 'Split',
  R: 'Surrender if allowed, otherwise hit',
  Rs: 'Surrender if allowed, otherwise stand',
  Rp: 'Surrender if allowed, otherwise split',
};

/** Whether doubling is allowed on these two cards before any split. */
export function canDoubleValues(rules: Rules, values: readonly number[]): boolean {
  const t = totalOfValues(values);
  return values.length === 2 && canDoubleTotal(rules, t.soft ? t.total - 10 : t.total, t.soft);
}

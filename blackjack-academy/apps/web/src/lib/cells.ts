/** Chart cells as drill items, example hands for a cell, and one-line reasons from engine EVs. */
import {
  canDoubleValues,
  dealerDistInfinite,
  infiniteProbs,
  rankActions,
  strategyKey,
  type Action,
  type Card,
  type Cell,
  type CellKind,
  type Chart,
  type Rank,
  type Rng,
  type Rules,
  SUITS,
  UPCARDS,
} from '@bja/engine';
import { ACTION_LABEL, upLabel } from './format';

export interface CellRef {
  kind: CellKind;
  row: number;
  up: number;
}

/** Cells reachable with two starting cards (no blackjack). */
export function drillCells(kinds: readonly CellKind[] = ['hard', 'soft', 'pair']): CellRef[] {
  const out: CellRef[] = [];
  for (const up of UPCARDS) {
    if (kinds.includes('hard'))
      for (let t = 5; t <= 19; t++) out.push({ kind: 'hard', row: t, up });
    if (kinds.includes('soft'))
      for (let t = 13; t <= 20; t++) out.push({ kind: 'soft', row: t, up });
    if (kinds.includes('pair'))
      for (const x of [2, 3, 4, 5, 6, 7, 8, 9, 10, 1]) out.push({ kind: 'pair', row: x, up });
  }
  return out;
}

export function cellKey(rules: Rules, c: CellRef): string {
  return `bs:${strategyKey(rules)}:${c.kind}:${c.row}:${c.up}`;
}

const TEN_RANKS: Rank[] = ['T', 'J', 'Q', 'K'];

export function cardFor(v: number, rng: Rng): Card {
  const suit = rng.pick(SUITS);
  if (v === 1) return { rank: 'A', suit };
  if (v === 10) return { rank: rng.pick(TEN_RANKS), suit };
  return { rank: String(v) as Rank, suit };
}

/** Two card values that make this cell. */
export function valuesFor(c: CellRef, rng: Rng): [number, number] {
  if (c.kind === 'pair') return [c.row, c.row];
  if (c.kind === 'soft') return rng.next() < 0.5 ? [1, c.row - 11] : [c.row - 11, 1];
  const opts: [number, number][] = [];
  for (let a = 2; a <= 10; a++) {
    const b = c.row - a;
    if (b >= 2 && b <= 10 && a !== b) opts.push([a, b]);
  }
  return rng.pick(opts);
}

export function legalInitial(rules: Rules, values: readonly number[]): Action[] {
  const legal: Action[] = ['hit', 'stand'];
  if (canDoubleValues(rules, values)) legal.push('double');
  if (values.length === 2 && values[0] === values[1] && rules.maxSplitHands >= 2)
    legal.push('split');
  if (rules.surrender === 'late') legal.push('surrender');
  return legal;
}

export function cellOfRef(chart: Chart, c: CellRef): Cell {
  return chart[c.kind][c.row][c.up];
}

export function bestLegal(cell: Cell, legal: readonly Action[]): Action {
  return cell.order.find((a) => legal.includes(a)) ?? 'stand';
}

const bustCache = new Map<string, number>();
function dealerBust(up: number, h17: boolean): number {
  const k = `${up}${h17}`;
  if (!bustCache.has(k)) bustCache.set(k, dealerDistInfinite(infiniteProbs(), up, h17, true).p[5]);
  return bustCache.get(k) as number;
}

function evStr(x: number): string {
  return `${x >= 0 ? '+' : '−'}${Math.abs(x).toFixed(3)}`;
}

/** A one-line reason built from the cell's EVs and dealer bust chance (engine numbers). */
export function reasonFor(rules: Rules, c: CellRef, cell: Cell, legal: readonly Action[]): string {
  const order = rankActions(cell.evs).filter((a) => legal.includes(a));
  const [best, second] = order;
  const bv = cell.evs[best] as number;
  const sv = second ? (cell.evs[second] as number) : bv;
  const diff = (bv - sv).toFixed(3);
  const bust = dealerBust(c.up, rules.hitSoft17);
  const up = upLabel(c.up);
  const total = c.kind === 'pair' ? null : c.row;
  if (best === 'surrender')
    return `Every other play loses more than half the bet on average (best: ${ACTION_LABEL[second]}, ${evStr(sv)} per bet), so give up half.`;
  if (best === 'stand' && total !== null && total >= 12 && total <= 16 && !(c.kind === 'soft'))
    return `Dealer ${up} busts about ${Math.round(bust * 100)}% of the time; standing lets the dealer take the risk (${diff} better than ${ACTION_LABEL[second]}).`;
  if (best === 'hit' && total !== null && total >= 12 && total <= 16 && c.kind === 'hard')
    return `Dealer ${up} busts only about ${Math.round(bust * 100)}%; ${total} rarely wins by standing, so hitting loses less (${diff} per bet).`;
  if (best === 'double')
    return `You are the favourite here: doubling earns ${diff} more per original bet than ${ACTION_LABEL[second].toLowerCase()}.`;
  if (best === 'split')
    return `Two hands starting with ${upLabel(c.row)} are worth ${diff} more per bet than playing ${c.row === 1 ? 'soft 12' : c.row * 2} as one hand.`;
  return `${ACTION_LABEL[best]} has the highest expected value: ${evStr(bv)} per bet vs ${evStr(sv)} for ${ACTION_LABEL[second ?? best].toLowerCase()}.`;
}

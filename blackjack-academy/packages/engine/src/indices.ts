/**
 * Index generator. For each play, compare the EV of the high-count action
 * with the low-count action across true counts (D-007) and report where the
 * high-count action becomes better. Definitions of the Illustrious 18 and
 * Fab 4 plays are data here; their index *numbers* are always computed.
 */
import { HI_LO, shiftedProbs, type CountingSystem } from './counting';
import type { Action } from './round';
import type { Rules } from './rules';
import { InfiniteSolver } from './strategy/infinite';
import { totalOfValues } from './hand';

export type IndexHand =
  { kind: 'hard'; total: number } | { kind: 'pair'; value: number } | { kind: 'insurance' };

export interface IndexPlay {
  id: string;
  set: 'I18' | 'Fab4';
  label: string;
  hand: IndexHand;
  /** Dealer upcard value (A = 1). */
  up: number;
  /** Action taken at or above the index. */
  high: Action | 'insure';
  /** Action taken below the index. */
  low: Action | 'no-insurance';
}

const hard = (total: number): IndexHand => ({ kind: 'hard', total });

/** The Illustrious 18 and the Fab 4 surrender plays (definitions only). */
export const INDEX_PLAYS: readonly IndexPlay[] = [
  {
    id: 'ins',
    set: 'I18',
    label: 'Insurance',
    hand: { kind: 'insurance' },
    up: 1,
    high: 'insure',
    low: 'no-insurance',
  },
  { id: '16v10', set: 'I18', label: '16 vs 10', hand: hard(16), up: 10, high: 'stand', low: 'hit' },
  { id: '15v10', set: 'I18', label: '15 vs 10', hand: hard(15), up: 10, high: 'stand', low: 'hit' },
  {
    id: 'TTv5',
    set: 'I18',
    label: '10,10 vs 5',
    hand: { kind: 'pair', value: 10 },
    up: 5,
    high: 'split',
    low: 'stand',
  },
  {
    id: 'TTv6',
    set: 'I18',
    label: '10,10 vs 6',
    hand: { kind: 'pair', value: 10 },
    up: 6,
    high: 'split',
    low: 'stand',
  },
  {
    id: '10v10',
    set: 'I18',
    label: '10 vs 10',
    hand: hard(10),
    up: 10,
    high: 'double',
    low: 'hit',
  },
  { id: '12v3', set: 'I18', label: '12 vs 3', hand: hard(12), up: 3, high: 'stand', low: 'hit' },
  { id: '12v2', set: 'I18', label: '12 vs 2', hand: hard(12), up: 2, high: 'stand', low: 'hit' },
  { id: '11vA', set: 'I18', label: '11 vs A', hand: hard(11), up: 1, high: 'double', low: 'hit' },
  { id: '9v2', set: 'I18', label: '9 vs 2', hand: hard(9), up: 2, high: 'double', low: 'hit' },
  { id: '10vA', set: 'I18', label: '10 vs A', hand: hard(10), up: 1, high: 'double', low: 'hit' },
  { id: '9v7', set: 'I18', label: '9 vs 7', hand: hard(9), up: 7, high: 'double', low: 'hit' },
  { id: '16v9', set: 'I18', label: '16 vs 9', hand: hard(16), up: 9, high: 'stand', low: 'hit' },
  { id: '13v2', set: 'I18', label: '13 vs 2', hand: hard(13), up: 2, high: 'stand', low: 'hit' },
  { id: '12v4', set: 'I18', label: '12 vs 4', hand: hard(12), up: 4, high: 'stand', low: 'hit' },
  { id: '12v5', set: 'I18', label: '12 vs 5', hand: hard(12), up: 5, high: 'stand', low: 'hit' },
  { id: '12v6', set: 'I18', label: '12 vs 6', hand: hard(12), up: 6, high: 'stand', low: 'hit' },
  { id: '13v3', set: 'I18', label: '13 vs 3', hand: hard(13), up: 3, high: 'stand', low: 'hit' },
  {
    id: '14v10s',
    set: 'Fab4',
    label: '14 vs 10 (surrender)',
    hand: hard(14),
    up: 10,
    high: 'surrender',
    low: 'hit',
  },
  {
    id: '15v10s',
    set: 'Fab4',
    label: '15 vs 10 (surrender)',
    hand: hard(15),
    up: 10,
    high: 'surrender',
    low: 'hit',
  },
  {
    id: '15v9s',
    set: 'Fab4',
    label: '15 vs 9 (surrender)',
    hand: hard(15),
    up: 9,
    high: 'surrender',
    low: 'hit',
  },
  {
    id: '15vAs',
    set: 'Fab4',
    label: '15 vs A (surrender)',
    hand: hard(15),
    up: 1,
    high: 'surrender',
    low: 'hit',
  },
];

export interface GeneratedIndex {
  play: IndexPlay;
  /** Break-even true count (one decimal), or ±Infinity if it never changes in range. */
  breakEven: number;
  /** Integer index: take the high action at true counts ≥ index. */
  index: number;
  /** false when the high action is better (or worse) across the whole range. */
  inRange: boolean;
}

export const TC_RANGE = { min: -10, max: 12, step: 0.1 } as const;

/** Advantage (EV units) of the high action over the low action at a true count. */
export function indexEdge(
  rules: Rules,
  play: IndexPlay,
  tc: number,
  system: CountingSystem = HI_LO,
): number {
  const probs = shiftedProbs(system, tc);
  if (play.hand.kind === 'insurance') {
    // Insurance pays 2:1 on a half bet: per unit of insurance, EV = 3·P(ten) − 1.
    return 3 * probs[10] - 1;
  }
  const s = new InfiniteSolver(
    { ...rules, surrender: play.high === 'surrender' ? 'late' : rules.surrender },
    probs,
  );
  let evs;
  if (play.hand.kind === 'pair') {
    const t = totalOfValues([play.hand.value, play.hand.value]);
    evs = s.initialEVs(t.total, t.soft, play.up, play.hand.value, { surrender: true });
  } else {
    evs = s.initialEVs(play.hand.total, false, play.up, undefined, { surrender: true });
  }
  const hi = evs[play.high as Action];
  const lo = evs[play.low as Action];
  if (hi === undefined || lo === undefined) return NaN;
  // Fab 4: compare surrender with the best other first action (excluding double).
  if (play.high === 'surrender') {
    const other = Math.max(evs.hit ?? -Infinity, evs.stand ?? -Infinity);
    return hi - other;
  }
  return hi - lo;
}

export function generateIndex(
  rules: Rules,
  play: IndexPlay,
  system: CountingSystem = HI_LO,
): GeneratedIndex {
  const { min, max, step } = TC_RANGE;
  let prev = indexEdge(rules, play, min, system);
  if (prev >= 0) return { play, breakEven: -Infinity, index: -Infinity, inRange: false };
  for (let i = 1; min + i * step <= max + 1e-9; i++) {
    const tc = min + i * step;
    const cur = indexEdge(rules, play, tc, system);
    if (cur >= 0) {
      // Linear interpolation between grid points.
      const prevTc = tc - step;
      const be = prevTc + (step * -prev) / (cur - prev);
      const r = Math.round(be * 10) / 10;
      return { play, breakEven: r, index: Math.round(be), inRange: true };
    }
    prev = cur;
  }
  return { play, breakEven: Infinity, index: Infinity, inRange: false };
}

export function generateIndices(
  rules: Rules,
  plays: readonly IndexPlay[] = INDEX_PLAYS,
  system: CountingSystem = HI_LO,
): GeneratedIndex[] {
  return plays.map((p) => generateIndex(rules, p, system));
}

/** Format an index for display: "+3", "0", "−1", "always", "never". */
export function formatIndex(n: number): string {
  if (n === -Infinity) return 'always';
  if (n === Infinity) return 'never';
  if (n === 0) return '0';
  return n > 0 ? `+${n}` : `−${Math.abs(n)}`;
}

/** Does this index play apply to a hand (two cards, hard total or pair) vs upcard? */
export function matchesIndex(play: IndexPlay, values: readonly number[], up: number): boolean {
  if (play.up !== up || play.hand.kind === 'insurance') return false;
  if (play.hand.kind === 'pair')
    return values.length === 2 && values[0] === play.hand.value && values[1] === play.hand.value;
  const t = totalOfValues(values);
  return (
    !t.soft &&
    t.total === play.hand.total &&
    !(values.length === 2 && values[0] === values[1] && play.high === 'split')
  );
}

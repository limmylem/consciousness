/** Counting systems as data, running count, true count and deck estimation. */
import { type Card, cardValue, PER_DECK, type Value } from './cards';

export interface CountingSystem {
  id: string;
  name: string;
  /** Tag per card value, index 1..10 (index 0 unused). */
  tags: readonly number[];
  balanced: boolean;
  level: number;
  /** Initial running count for unbalanced systems (by number of decks). */
  initialRunningCount?: (decks: number) => number;
  notes: string;
}

export const HI_LO: CountingSystem = {
  id: 'hilo',
  name: 'Hi-Lo',
  //       -  A  2  3  4  5  6  7  8  9  T
  tags: [0, -1, 1, 1, 1, 1, 1, 0, 0, 0, -1],
  balanced: true,
  level: 1,
  notes: '2–6 count +1, 7–9 count 0, tens and aces count −1. A full deck sums to zero.',
};

export const KO: CountingSystem = {
  id: 'ko',
  name: 'KO (Knock-Out)',
  tags: [0, -1, 1, 1, 1, 1, 1, 1, 0, 0, -1],
  balanced: false,
  level: 1,
  initialRunningCount: (decks) => -4 * (decks - 1),
  notes:
    'Like Hi-Lo but 7 counts +1, so a deck sums to +4. No true count conversion; uses a key count instead.',
};

export const OMEGA_II: CountingSystem = {
  id: 'omega2',
  name: 'Omega II',
  tags: [0, 0, 1, 1, 2, 2, 2, 1, 0, -1, -2],
  balanced: true,
  level: 2,
  notes: 'Level-two system; aces count 0 and are usually side-counted.',
};

export const ZEN: CountingSystem = {
  id: 'zen',
  name: 'Zen Count',
  tags: [0, -1, 1, 1, 2, 2, 2, 1, 0, 0, -2],
  balanced: true,
  level: 2,
  notes: 'Level-two balanced system.',
};

export const COUNTING_SYSTEMS: readonly CountingSystem[] = [HI_LO, KO, OMEGA_II, ZEN];

export function tagOf(system: CountingSystem, card: Card | Value): number {
  const v = typeof card === 'number' ? card : cardValue(card);
  return system.tags[v];
}

export function countCards(system: CountingSystem, cards: readonly Card[], start = 0): number {
  let rc = start;
  for (const c of cards) rc += tagOf(system, c);
  return rc;
}

/** Sum of tags over one full deck (0 for balanced systems). */
export function deckSum(system: CountingSystem): number {
  let s = 0;
  for (let v = 1; v <= 10; v++) s += PER_DECK[v] * system.tags[v];
  return s;
}

export type TrueCountRounding = 'exact' | 'floor' | 'truncate' | 'round';

export const ROUNDING_LABEL: Record<TrueCountRounding, string> = {
  exact: 'Exact (one decimal)',
  floor: 'Floor (round down: +2.9 → +2, −0.5 → −1)',
  truncate: 'Truncate toward zero (+2.9 → +2, −0.5 → 0)',
  round: 'Round to nearest (+2.5 → +3)',
};

export function trueCount(
  runningCount: number,
  decksRemaining: number,
  rounding: TrueCountRounding = 'exact',
): number {
  const d = Math.max(decksRemaining, 0.25);
  const tc = runningCount / d;
  switch (rounding) {
    case 'floor':
      return Math.floor(tc + 1e-9);
    case 'truncate':
      return Math.trunc(tc);
    case 'round':
      return Math.round(tc);
    default:
      return Math.round(tc * 10) / 10;
  }
}

/** Estimate decks remaining to the nearest `step` deck (0.5 = half-deck, 0.25 = quarter-deck). */
export function estimateDecksRemaining(cardsRemaining: number, step = 0.5): number {
  const d = cardsRemaining / 52;
  return Math.max(step, Math.round(d / step) * step);
}

/**
 * Probability vector (index 1..10) for an infinite deck whose per-deck
 * composition corresponds to true count `tc` in a balanced system (D-007).
 * Each value's share shifts in proportion to its tag so that the remaining
 * cards carry −tc tags per deck and the deck size stays 52.
 */
export function shiftedProbs(system: CountingSystem, tc: number): number[] {
  if (!system.balanced) throw new Error('shiftedProbs needs a balanced system');
  let s2 = 0;
  for (let v = 1; v <= 10; v++) s2 += PER_DECK[v] * system.tags[v] ** 2;
  const out = [0];
  for (let v = 1; v <= 10; v++) {
    const n = PER_DECK[v] * (1 - (tc * system.tags[v]) / s2);
    out.push(Math.max(0, n) / 52);
  }
  const total = out.reduce((a, b) => a + b, 0);
  return out.map((x) => x / total);
}

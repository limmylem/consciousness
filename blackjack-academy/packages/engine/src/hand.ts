import { type Card, type Value, cardValue } from './cards';

export interface HandTotal {
  /** Best total (counting one ace as 11 when that does not bust). */
  total: number;
  /** True when an ace is being counted as 11. */
  soft: boolean;
  /** Total with all aces counted as 1. */
  hard: number;
}

export function totalOfValues(values: readonly number[]): HandTotal {
  let hard = 0;
  let aces = 0;
  for (const v of values) {
    hard += v;
    if (v === 1) aces++;
  }
  if (aces > 0 && hard + 10 <= 21) return { total: hard + 10, soft: true, hard };
  return { total: hard, soft: false, hard };
}

export function handTotal(cards: readonly Card[]): HandTotal {
  return totalOfValues(cards.map(cardValue));
}

export function isBlackjackValues(values: readonly number[]): boolean {
  return values.length === 2 && totalOfValues(values).total === 21;
}

export function isBust(cards: readonly Card[]): boolean {
  return handTotal(cards).total > 21;
}

export function isPair(cards: readonly Card[]): boolean {
  return cards.length === 2 && cardValue(cards[0]) === cardValue(cards[1]);
}

/** Add a card value to a (total, soft) state. Used by solvers. */
export function addValue(
  total: number,
  soft: boolean,
  v: Value | number,
): { total: number; soft: boolean } {
  let t = total + v;
  let s = soft;
  if (v === 1 && t + 10 <= 21) {
    t += 10;
    s = true;
  }
  if (t > 21 && s) {
    t -= 10;
    s = false;
  }
  return { total: t, soft: s };
}

/** Human description of a hand, e.g. "soft 18" or "hard 16". */
export function describeTotal(t: HandTotal): string {
  return `${t.soft ? 'soft' : 'hard'} ${t.total}`;
}

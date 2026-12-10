import fc from 'fast-check';
import { describe, expect, it } from 'vitest';
import {
  COUNTING_SYSTEMS,
  DEFAULT_RULES,
  HI_LO,
  KO,
  INDEX_PLAYS,
  countCards,
  createRng,
  deckSum,
  estimateDecksRemaining,
  formatIndex,
  generateIndices,
  indexEdge,
  makeDecks,
  shiftedProbs,
  trueCount,
  type Card,
} from '../src/index';

describe('counting systems', () => {
  it('balanced systems sum to zero over a full deck; KO sums to +4', () => {
    for (const s of COUNTING_SYSTEMS) expect(deckSum(s)).toBe(s.balanced ? 0 : 4);
    expect(KO.initialRunningCount?.(6)).toBe(-20);
  });
  it('a shuffled full shoe ends at zero (property)', () => {
    fc.assert(
      fc.property(fc.integer(), fc.integer({ min: 1, max: 8 }), (seed, decks) => {
        const cards = createRng(seed).shuffle(makeDecks(decks));
        expect(countCards(HI_LO, cards)).toBe(0);
      }),
      { numRuns: 50 },
    );
  });
  it('Hi-Lo tags', () => {
    const c = (r: string) => ({ rank: r, suit: 'H' }) as Card;
    expect(countCards(HI_LO, [c('2'), c('6'), c('7'), c('9'), c('T'), c('A'), c('K')])).toBe(2 - 3);
  });
});

describe('true count', () => {
  it('divides by decks remaining with rounding conventions', () => {
    expect(trueCount(7, 2)).toBe(3.5);
    expect(trueCount(7, 2, 'floor')).toBe(3);
    expect(trueCount(7, 2, 'round')).toBe(4);
    expect(trueCount(-3, 2, 'floor')).toBe(-2);
    expect(trueCount(-3, 2, 'truncate')).toBe(-1);
    expect(trueCount(6, 1.5, 'floor')).toBe(4);
  });
  it('estimates decks remaining to the step', () => {
    expect(estimateDecksRemaining(156, 0.5)).toBe(3);
    expect(estimateDecksRemaining(130, 0.5)).toBe(2.5);
    expect(estimateDecksRemaining(10, 0.5)).toBe(0.5);
  });
  it('shifted probabilities keep total 1 and move tens up with the count', () => {
    for (const tc of [-6, 0, 3, 8]) {
      const p = shiftedProbs(HI_LO, tc);
      expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    }
    expect(shiftedProbs(HI_LO, 0)[10]).toBeCloseTo(4 / 13, 12);
    expect(shiftedProbs(HI_LO, 4)[10]).toBeGreaterThan(4 / 13);
    expect(shiftedProbs(HI_LO, 4)[5]).toBeLessThan(1 / 13);
  });
});

describe('index generator', () => {
  /**
   * Published Hi-Lo indices for multi-deck S17 (Illustrious 18 and Fab 4,
   * typed as references). The generator models a true count by shifting an
   * infinite deck (D-007), so a difference of one is accepted; exact matches
   * are counted and every mismatch is listed in docs/MILESTONES.md.
   */
  const PUBLISHED_S17: Record<string, number> = {
    ins: 3,
    '16v10': 0,
    '15v10': 4,
    TTv5: 5,
    TTv6: 4,
    '10v10': 4,
    '12v3': 2,
    '12v2': 3,
    '11vA': 1,
    '9v2': 1,
    '10vA': 4,
    '9v7': 3,
    '16v9': 5,
    '13v2': -1,
    '12v4': 0,
    '12v5': -2,
    '12v6': -1,
    '13v3': -2,
    '14v10s': 3,
    '15v10s': 0,
    '15v9s': 2,
    '15vAs': 1,
  };
  const gen = generateIndices(DEFAULT_RULES);
  it('covers every play', () => {
    expect(gen).toHaveLength(INDEX_PLAYS.length);
    for (const g of gen) expect(g.inRange).toBe(true);
  });
  it('is within ±1 of the published S17 indices, and exact for most', () => {
    let exact = 0;
    const off: string[] = [];
    for (const g of gen) {
      const want = PUBLISHED_S17[g.play.id];
      expect(Math.abs(g.index - want)).toBeLessThanOrEqual(1);
      if (g.index === want) exact++;
      else off.push(`${g.play.id}: ${formatIndex(g.index)} vs ${formatIndex(want)}`);
    }
    expect(exact).toBeGreaterThanOrEqual(19);
    expect(off).toEqual(['12v3: +1 vs +2', '16v9: +4 vs +5', '15vAs: +2 vs +1']);
  });
  it('insurance becomes favourable when tens exceed one third', () => {
    const ins = INDEX_PLAYS[0];
    expect(indexEdge(DEFAULT_RULES, ins, 0)).toBeLessThan(0);
    expect(indexEdge(DEFAULT_RULES, ins, 4)).toBeGreaterThan(0);
  });
  it('H17 moves 11 vs A and 15 vs A surrender down', () => {
    const h = generateIndices({ ...DEFAULT_RULES, hitSoft17: true });
    const s = gen;
    const get = (xs: typeof gen, id: string) => xs.find((g) => g.play.id === id)!.index;
    expect(get(h, '11vA')).toBeLessThan(get(s, '11vA'));
    expect(get(h, '15vAs')).toBeLessThan(get(s, '15vAs'));
    expect(get(h, '10vA')).toBe(3);
  });
});

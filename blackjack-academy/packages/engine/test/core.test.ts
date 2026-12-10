import fc from 'fast-check';
import { describe, expect, it } from 'vitest';
import {
  DEFAULT_RULES,
  RULE_PRESETS,
  Round,
  Shoe,
  cardValue,
  createRng,
  deriveSeed,
  describeRules,
  fullComposition,
  makeDecks,
  totalOfValues,
  validateRules,
  addValue,
  handTotal,
  type Card,
} from '../src/index';

describe('rng', () => {
  it('is reproducible from a seed', () => {
    const a = createRng(42);
    const b = createRng(42);
    const xs = Array.from({ length: 20 }, () => a.next());
    const ys = Array.from({ length: 20 }, () => b.next());
    expect(xs).toEqual(ys);
    expect(createRng(43).next()).not.toEqual(xs[0]);
  });
  it('int is uniform enough and in range', () => {
    const r = createRng(1);
    const counts = new Array(10).fill(0);
    for (let i = 0; i < 100_000; i++) counts[r.int(10)]++;
    for (const c of counts) expect(Math.abs(c - 10_000)).toBeLessThan(500);
  });
  it('derived seeds differ', () => {
    expect(deriveSeed(1, 0)).not.toEqual(deriveSeed(1, 1));
  });
  it('shuffle is a permutation', () => {
    fc.assert(
      fc.property(fc.integer(), fc.array(fc.integer(), { maxLength: 60 }), (seed, xs) => {
        const ys = createRng(seed).shuffle([...xs]);
        expect([...ys].sort()).toEqual([...xs].sort());
      }),
    );
  });
});

describe('hand totals', () => {
  it('counts one ace as 11 when it fits', () => {
    expect(totalOfValues([1, 6])).toEqual({ total: 17, soft: true, hard: 7 });
    expect(totalOfValues([1, 6, 10])).toEqual({ total: 17, soft: false, hard: 17 });
    expect(totalOfValues([1, 1])).toEqual({ total: 12, soft: true, hard: 2 });
    expect(totalOfValues([10, 1]).total).toBe(21);
  });
  it('addValue agrees with totalOfValues', () => {
    fc.assert(
      fc.property(
        fc.array(fc.integer({ min: 1, max: 10 }), { minLength: 1, maxLength: 8 }),
        (vals) => {
          let st = { total: 0, soft: false };
          for (const v of vals) st = addValue(st.total, st.soft, v);
          const t = totalOfValues(vals);
          if (t.total <= 21) {
            expect(st.total).toBe(t.total);
            expect(st.soft).toBe(t.soft);
          } else expect(st.total).toBeGreaterThan(21);
        },
      ),
    );
  });
  it('soft implies an ace and total ≤ 21', () => {
    fc.assert(
      fc.property(
        fc.array(fc.integer({ min: 1, max: 10 }), { minLength: 1, maxLength: 10 }),
        (vals) => {
          const t = totalOfValues(vals);
          if (t.soft) {
            expect(vals).toContain(1);
            expect(t.total).toBeLessThanOrEqual(21);
            expect(t.total).toBe(t.hard + 10);
          } else expect(t.total).toBe(t.hard);
        },
      ),
    );
  });
});

describe('rules', () => {
  it('presets are valid and described', () => {
    for (const p of RULE_PRESETS) {
      expect(validateRules(p.rules)).toEqual([]);
      expect(describeRules(p.rules).length).toBeGreaterThan(3);
    }
  });
  it('rejects bad rules', () => {
    expect(validateRules({ ...DEFAULT_RULES, decks: 0 })).not.toEqual([]);
    expect(validateRules({ ...DEFAULT_RULES, penetration: 1.2 })).not.toEqual([]);
  });
});

describe('shoe', () => {
  it('contains exactly the right cards', () => {
    const shoe = new Shoe({ decks: 6, penetration: 0.75, shuffle: 'shoe' }, createRng(5), {
      burn: 0,
    });
    const comp = shoe.remainingComposition();
    expect(comp).toEqual(fullComposition(6));
    expect(shoe.remaining).toBe(312);
  });
  it('conserves cards: dealt + remaining = full shoe', () => {
    fc.assert(
      fc.property(fc.integer(), fc.integer({ min: 0, max: 200 }), (seed, k) => {
        const shoe = new Shoe({ decks: 4, penetration: 0.8, shuffle: 'shoe' }, createRng(seed), {
          burn: 0,
        });
        const dealt: Card[] = [];
        for (let i = 0; i < k; i++) dealt.push(shoe.draw());
        const comp = shoe.remainingComposition();
        for (const c of dealt) comp[cardValue(c)]++;
        expect(comp).toEqual(fullComposition(4));
      }),
    );
  });
  it('signals the cut card and reshuffles', () => {
    const shoe = new Shoe({ decks: 1, penetration: 0.5, shuffle: 'shoe' }, createRng(1));
    let n = 0;
    while (!shoe.needsShuffle) {
      shoe.draw();
      n++;
    }
    expect(n + 1).toBe(26); // one burn card
    expect(shoe.prepareRound()).toBe(true);
    expect(shoe.remaining).toBe(51);
  });
  it('a CSM shuffles every round', () => {
    const shoe = new Shoe({ decks: 6, penetration: 0.75, shuffle: 'csm' }, createRng(1));
    expect(shoe.needsShuffle).toBe(true);
  });
  it('deck order is the same for the same seed', () => {
    const a = new Shoe(DEFAULT_RULES, createRng(9)).peekRemaining();
    const b = new Shoe(DEFAULT_RULES, createRng(9)).peekRemaining();
    expect(a).toEqual(b);
    expect(makeDecks(1)).toHaveLength(52);
  });
});

/** Build a shoe whose next cards are `order` (after the burn card). */
function riggedShoe(rules = DEFAULT_RULES, order: string): Shoe {
  const shoe = new Shoe(rules, createRng(1), { burn: 0 });
  const cards = order.split(' ').map((r) => ({ rank: r, suit: 'S' }) as Card);
  // Replace the internal order through the public peek: rebuild by drawing.
  const internal = shoe as unknown as { cards: Card[]; pos: number };
  internal.cards = [...cards, ...internal.cards];
  internal.pos = 0;
  return shoe;
}

describe('round', () => {
  it('pays 3:2 for a blackjack', () => {
    // player A, dealer 9, player K, hole 7
    const r = new Round(DEFAULT_RULES, riggedShoe(DEFAULT_RULES, 'A 9 K 7'), [10]);
    expect(r.phase).toBe('settled');
    expect(r.seatNet(0)).toBe(15);
  });
  it('pays 6:5 when configured', () => {
    const rules = { ...DEFAULT_RULES, blackjackPays: 1.2 };
    const r = new Round(rules, riggedShoe(rules, 'A 9 K 7'), [10]);
    expect(r.seatNet(0)).toBe(12);
  });
  it('dealer blackjack after peek takes only the original bet; insurance pays 2:1', () => {
    const r = new Round(DEFAULT_RULES, riggedShoe(DEFAULT_RULES, '9 A 9 K'), [10]);
    expect(r.phase).toBe('insurance');
    r.insure([true]);
    expect(r.phase).toBe('settled');
    expect(r.dealerBlackjack).toBe(true);
    expect(r.seatNet(0)).toBe(-10 + 10);
  });
  it('no-peek: dealer blackjack takes a double too', () => {
    const rules = { ...DEFAULT_RULES, dealerPeeks: false };
    // player 6, dealer T, player 5 (=11), double gets 2, dealer hole A
    const r = new Round(rules, riggedShoe(rules, '6 T 5 2 A'), [10]);
    expect(r.legalActions()).toContain('double');
    r.act('double');
    expect(r.phase).toBe('settled');
    expect(r.dealerBlackjack).toBe(true);
    expect(r.seatNet(0)).toBe(-20);
  });
  it('dealer hits soft 17 only under H17', () => {
    for (const h17 of [false, true]) {
      const rules = { ...DEFAULT_RULES, hitSoft17: h17 };
      // player T, dealer A, player 8, hole 6 (soft 17), next card 3
      const r = new Round(rules, riggedShoe(rules, 'T A 8 6 3'), [10]);
      r.insure([false]);
      r.act('stand');
      expect(handTotal(r.dealer).total).toBe(h17 ? 20 : 17);
      expect(r.seatNet(0)).toBe(h17 ? -10 : 10);
    }
  });
  it('splits, deals each hand, and allows DAS', () => {
    // player 8, dealer 6, player 8, hole T; split: hand1 gets 3 (11) -> double gets T; hand2 gets 2 -> stand
    const r = new Round(DEFAULT_RULES, riggedShoe(DEFAULT_RULES, '8 6 8 T 3 T 2 9'), [10]);
    expect(r.legalActions()).toContain('split');
    r.act('split');
    expect(r.legalActions()).toContain('double');
    r.act('double');
    r.act('stand');
    expect(r.phase).toBe('settled');
    // dealer 16 draws 9 -> bust: hand1 +20, hand2 +10
    expect(r.seatNet(0)).toBe(30);
  });
  it('split aces get one card each', () => {
    const r = new Round(DEFAULT_RULES, riggedShoe(DEFAULT_RULES, 'A 7 A T K 5 2'), [10]);
    r.act('split');
    expect(r.phase).toBe('settled');
    const hands = r.seats[0].hands;
    expect(hands).toHaveLength(2);
    expect(hands.every((h) => h.cards.length === 2)).toBe(true);
    // A+K = 21 (not blackjack) wins 1:1, A+5 = 16 loses to 17
    expect(hands[0].net).toBe(10);
    expect(hands[1].net).toBe(-10);
  });
  it('surrender returns half', () => {
    const r = new Round(DEFAULT_RULES, riggedShoe(DEFAULT_RULES, 'T 9 6 8'), [10]);
    r.act('surrender');
    expect(r.seatNet(0)).toBe(-5);
  });
  it('random play always settles and conserves cards (property)', () => {
    fc.assert(
      fc.property(
        fc.integer(),
        fc.integer({ min: 1, max: 4 }),
        fc.boolean(),
        (seed, seats, peek) => {
          const rules = { ...DEFAULT_RULES, dealerPeeks: peek, resplitAces: true };
          const rng = createRng(seed);
          const shoe = new Shoe(rules, rng);
          const before = shoe.remaining;
          const round = new Round(rules, shoe, new Array(seats).fill(10));
          if (round.phase === 'insurance') round.insure(new Array(seats).fill(rng.next() < 0.5));
          let guard = 0;
          while (round.phase === 'player' && guard++ < 200) {
            const legal = round.legalActions();
            round.act(rng.pick(legal));
          }
          expect(round.phase).toBe('settled');
          expect(round.allCards().length).toBe(before - shoe.remaining);
          for (let i = 0; i < seats; i++) {
            const n = round.seatNet(i);
            expect(Math.abs(n)).toBeLessThanOrEqual(10 * 2 * rules.maxSplitHands + 5);
          }
        },
      ),
      { numRuns: 300 },
    );
  });
});

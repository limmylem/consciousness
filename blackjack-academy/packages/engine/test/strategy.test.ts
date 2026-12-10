/**
 * Strategy solver verification. The reference charts below are well-known
 * published basic strategy charts, typed in as test references only (hard
 * rule 4: the app never shows these; it shows what the solver generates).
 * Row format: codes vs dealer 2 3 4 5 6 7 8 9 10 A.
 */
import { describe, expect, it } from 'vitest';
import {
  DEFAULT_RULES,
  HARD_ROWS,
  UPCARDS,
  cellCode,
  dealerDistFinite,
  dealerDistFiniteFast,
  dealerDistInfinite,
  finiteHouseEdge,
  finiteTwoCardEVs,
  fullComposition,
  generateFiniteChart,
  generateInfiniteChart,
  infiniteHouseEdge,
  infiniteProbs,
  mistakeCost,
  recommend,
  type Card,
  type Chart,
  type Rules,
} from '../src/index';

type Ref = {
  hard: Record<number, string>;
  soft: Record<number, string>;
  pair: Record<number, string>;
};

const S17_DAS_LS_MULTI: Ref = {
  hard: {
    5: 'H H H H H H H H H H',
    8: 'H H H H H H H H H H',
    9: 'H D D D D H H H H H',
    10: 'D D D D D D D D H H',
    11: 'D D D D D D D D D H',
    12: 'H H S S S H H H H H',
    13: 'S S S S S H H H H H',
    14: 'S S S S S H H H H H',
    15: 'S S S S S H H H R H',
    16: 'S S S S S H H R R R',
    17: 'S S S S S S S S S S',
  },
  soft: {
    13: 'H H H D D H H H H H',
    14: 'H H H D D H H H H H',
    15: 'H H D D D H H H H H',
    16: 'H H D D D H H H H H',
    17: 'H D D D D H H H H H',
    18: 'S Ds Ds Ds Ds S S H H H',
    19: 'S S S S S S S S S S',
    20: 'S S S S S S S S S S',
  },
  pair: {
    2: 'P P P P P P H H H H',
    3: 'P P P P P P H H H H',
    4: 'H H H P P H H H H H',
    5: 'D D D D D D D D H H',
    6: 'P P P P P H H H H H',
    7: 'P P P P P P H H H H',
    8: 'P P P P P P P P P P',
    9: 'P P P P P S P P S S',
    10: 'S S S S S S S S S S',
    1: 'P P P P P P P P P P',
  },
};

const H17_DAS_LS_MULTI: Ref = {
  hard: {
    ...S17_DAS_LS_MULTI.hard,
    11: 'D D D D D D D D D D',
    15: 'S S S S S H H H R R',
    17: 'S S S S S S S S S Rs',
  },
  soft: { ...S17_DAS_LS_MULTI.soft, 18: 'Ds Ds Ds Ds Ds S S H H H', 19: 'S S S S Ds S S S S S' },
  pair: { ...S17_DAS_LS_MULTI.pair, 8: 'P P P P P P P P P Rp' },
};

const SINGLE_H17_NDAS: Ref = {
  hard: {
    8: 'H H H D D H H H H H',
    9: 'D D D D D H H H H H',
    10: 'D D D D D D D D H H',
    11: 'D D D D D D D D D D',
    12: 'H H S S S H H H H H',
    13: 'S S S S S H H H H H',
    16: 'S S S S S H H H H H',
    17: 'S S S S S S S S S S',
  },
  soft: {
    13: 'H H D D D H H H H H',
    14: 'H H D D D H H H H H',
    15: 'H H D D D H H H H H',
    16: 'H H D D D H H H H H',
    17: 'D D D D D H H H H H',
    18: 'S Ds Ds Ds Ds S S H H H',
    19: 'S S S S Ds S S S S S',
  },
  pair: {
    2: 'H P P P P P H H H H',
    3: 'H H P P P P H H H H',
    4: 'H H H D D H H H H H',
    6: 'P P P P P H H H H H',
    7: 'P P P P P P H H S H',
    8: 'P P P P P P P P P P',
    9: 'P P P P P S P P S S',
    10: 'S S S S S S S S S S',
    1: 'P P P P P P P P P P',
  },
};

function diff(chart: Chart, ref: Ref): string[] {
  const out: string[] = [];
  for (const kind of ['hard', 'soft', 'pair'] as const) {
    for (const [row, line] of Object.entries(ref[kind])) {
      const want = line.split(' ');
      UPCARDS.forEach((up, i) => {
        const got = cellCode(chart[kind][Number(row)][up]);
        if (got !== want[i])
          out.push(`${kind} ${row} vs ${up === 1 ? 'A' : up}: got ${got}, published ${want[i]}`);
      });
    }
  }
  return out;
}

const S17: Rules = { ...DEFAULT_RULES };
const H17: Rules = { ...DEFAULT_RULES, hitSoft17: true };
const ONE_DECK: Rules = {
  ...DEFAULT_RULES,
  decks: 1,
  hitSoft17: true,
  doubleAfterSplit: false,
  surrender: 'none',
};

describe('dealer distributions', () => {
  it('sum to one and match the fast table', () => {
    const probs = infiniteProbs();
    for (let up = 1; up <= 10; up++) {
      for (const h17 of [false, true]) {
        const d = dealerDistInfinite(probs, up, h17, true);
        expect(d.p.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
        const comp = fullComposition(2);
        comp[up]--;
        comp[10] -= 2;
        const slow = dealerDistFinite(comp, up, h17, false);
        const fast = dealerDistFiniteFast(comp, up, h17, false);
        slow.p.forEach((p, i) => expect(fast.p[i]).toBeCloseTo(p, 12));
        expect(fast.bj).toBeCloseTo(slow.bj, 12);
        expect(slow.p.reduce((a, b) => a + b, 0) + slow.bj).toBeCloseTo(1, 12);
      }
    }
  });
  it('dealer bust with 6 up is about 42% (infinite deck, S17)', () => {
    const d = dealerDistInfinite(infiniteProbs(), 6, false, true);
    expect(d.p[5]).toBeGreaterThan(0.41);
    expect(d.p[5]).toBeLessThan(0.43);
  });
});

describe('generated charts vs published references', () => {
  it('6 decks S17 DAS LS (finite model) matches exactly', () => {
    expect(diff(generateFiniteChart({ ...S17, decks: 6 }), S17_DAS_LS_MULTI)).toEqual([]);
  });
  it('6 decks H17 DAS LS (finite model) matches exactly', () => {
    expect(diff(generateFiniteChart({ ...H17, decks: 6 }), H17_DAS_LS_MULTI)).toEqual([]);
  });
  it('infinite-deck S17 chart differs from the 6-deck chart only in two soft doubles', () => {
    // Known composition effects: A,2 vs 5 and A,4 vs 4 are doubles in 4–8 decks
    // but hits for an infinite deck (EVs within about 0.01). This is why the
    // chart of record uses the finite model (D-005).
    expect(diff(generateInfiniteChart(S17), S17_DAS_LS_MULTI)).toEqual([
      'soft 13 vs 5: got H, published D',
      'soft 15 vs 4: got H, published D',
    ]);
  });
  it('single deck H17 no DAS (finite model) matches exactly', () => {
    expect(diff(generateFiniteChart(ONE_DECK), SINGLE_H17_NDAS)).toEqual([]);
  });
  it('every cell has hit and stand and a best action', () => {
    const c = generateInfiniteChart(S17);
    for (const t of HARD_ROWS)
      for (const up of UPCARDS) {
        const cell = c.hard[t][up];
        expect(cell.order.length).toBeGreaterThanOrEqual(2);
        expect(cell.evs.hit).toBeDefined();
        expect(cell.evs.stand).toBeDefined();
        for (const v of Object.values(cell.evs)) {
          expect(v).toBeGreaterThanOrEqual(-2);
          expect(v).toBeLessThanOrEqual(2);
        }
      }
  });
});

describe('house edge (analytic) within published ranges', () => {
  // Published ranges (Wizard of Odds house edge calculator, typed as references):
  // 6D S17 DAS no surrender ≈ 0.40%, 8D ≈ 0.43%, 1D H17 no DAS ≈ 0.15–0.19%,
  // late surrender is worth roughly 0.06–0.08% in 6 decks, H17 costs ≈ 0.2%,
  // 6:5 costs ≈ 1.4%.
  const he = (r: Rules) => -finiteHouseEdge(r, finiteTwoCardEVs(r)).playerEV;
  it('6D S17 DAS no surrender ≈ 0.40%', () => {
    const v = he({ ...S17, surrender: 'none' });
    expect(v).toBeGreaterThan(0.0037);
    expect(v).toBeLessThan(0.0044);
  });
  it('8D S17 DAS no surrender ≈ 0.43%', () => {
    const v = he({ ...S17, decks: 8, surrender: 'none' });
    expect(v).toBeGreaterThan(0.004);
    expect(v).toBeLessThan(0.0047);
  });
  it('1D H17 no DAS ≈ 0.15–0.19%', () => {
    const v = he(ONE_DECK);
    expect(v).toBeGreaterThan(0.0012);
    expect(v).toBeLessThan(0.0021);
  });
  it('rule effects have the right size', () => {
    const base = infiniteHouseEdge({ ...S17, surrender: 'none' }).playerEV;
    const ls = infiniteHouseEdge(S17).playerEV;
    const h17 = infiniteHouseEdge({ ...H17, surrender: 'none' }).playerEV;
    const sixFive = infiniteHouseEdge({ ...S17, surrender: 'none', blackjackPays: 1.2 }).playerEV;
    expect(ls - base).toBeGreaterThan(0.0005);
    expect(ls - base).toBeLessThan(0.0011);
    expect(base - h17).toBeGreaterThan(0.0017);
    expect(base - h17).toBeLessThan(0.0025);
    expect(base - sixFive).toBeGreaterThan(0.013);
    expect(base - sixFive).toBeLessThan(0.0145);
  });
});

describe('recommendation and mistake cost', () => {
  const chart = generateInfiniteChart(S17);
  const c = (r: string) => ({ rank: r, suit: 'S' }) as Card;
  it('falls back when double is not allowed', () => {
    // soft 18 vs 4: double, otherwise stand
    expect(recommend(chart, [c('A'), c('7')], c('4'), ['hit', 'stand', 'double'])).toBe('double');
    expect(recommend(chart, [c('A'), c('2'), c('5')], c('4'), ['hit', 'stand'])).toBe('stand');
    // 11 vs 6 with three cards: hit
    expect(recommend(chart, [c('2'), c('3'), c('6')], c('6'), ['hit', 'stand'])).toBe('hit');
  });
  it('16 vs 10: surrender if allowed, otherwise hit', () => {
    expect(
      recommend(chart, [c('T'), c('6')], c('K'), ['hit', 'stand', 'double', 'surrender']),
    ).toBe('surrender');
    expect(recommend(chart, [c('T'), c('6')], c('K'), ['hit', 'stand', 'double'])).toBe('hit');
  });
  it('mistake cost is zero for the best action and positive otherwise', () => {
    const cell = chart.hard[16][10];
    const legal = ['hit', 'stand', 'double', 'surrender'] as const;
    expect(mistakeCost(cell, 'surrender', legal)).toBe(0);
    expect(mistakeCost(cell, 'stand', legal)).toBeGreaterThan(0);
    expect(mistakeCost(chart.hard[11][6], 'stand', legal)).toBeGreaterThan(0.5);
  });
});

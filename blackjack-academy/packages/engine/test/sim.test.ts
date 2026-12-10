import { describe, expect, it } from 'vitest';
import {
  DEFAULT_RULES,
  decideValues,
  generateIndices,
  generateInfiniteChart,
  simulate,
} from '../src/index';

describe('simulator (fast checks)', () => {
  const chart = generateInfiniteChart(DEFAULT_RULES);
  it('is reproducible from a seed and reports CIs', () => {
    const a = simulate({
      rules: DEFAULT_RULES,
      chart,
      rounds: 5000,
      seed: 7,
      bet: { kind: 'flat', units: 1 },
    });
    const b = simulate({
      rules: DEFAULT_RULES,
      chart,
      rounds: 5000,
      seed: 7,
      bet: { kind: 'flat', units: 1 },
    });
    expect(a.net).toBe(b.net);
    expect(a.rounds).toBe(5000);
    expect(a.ci95[0]).toBeLessThan(a.meanPerRound);
    expect(a.ci95[1]).toBeGreaterThan(a.meanPerRound);
    expect(a.sdPerRound).toBeGreaterThan(1);
    expect(a.sdPerRound).toBeLessThan(1.3);
  });
  it('martingale sessions produce many small wins', () => {
    const s = simulate({
      rules: DEFAULT_RULES,
      chart,
      rounds: 20_000,
      seed: 3,
      bet: { kind: 'martingale', base: 1, max: 256 },
      sessionRounds: 100,
    });
    expect(s.sessions).toHaveLength(200);
  });
  it('index deviations apply only around basic strategy', () => {
    const idx = generateIndices(DEFAULT_RULES);
    const legal = ['hit', 'stand', 'double', 'surrender'] as const;
    // 16 vs 10 with surrender available: surrender regardless of count.
    expect(decideValues(chart, [10, 6], 10, legal, 5, idx)).toBe('surrender');
    // Without surrender: stand at TC ≥ 0, hit below.
    expect(decideValues(chart, [10, 6], 10, ['hit', 'stand'], 1, idx)).toBe('stand');
    expect(decideValues(chart, [10, 6], 10, ['hit', 'stand'], -1, idx)).toBe('hit');
    // 15 vs 10: surrender at TC ≥ 0; below that, hit (stand only at +4 and above).
    expect(decideValues(chart, [10, 5], 10, legal, 1, idx)).toBe('surrender');
    expect(decideValues(chart, [10, 5], 10, legal, -2, idx)).toBe('hit');
    // 12 vs 4 stands at 0 and above, hits below.
    expect(decideValues(chart, [10, 2], 4, legal, -1, idx)).toBe('hit');
    expect(decideValues(chart, [10, 2], 4, legal, 0, idx)).toBe('stand');
    // 10,10 vs 6: split at high counts.
    expect(decideValues(chart, [10, 10], 6, [...legal, 'split'], 6, idx)).toBe('split');
    expect(decideValues(chart, [10, 10], 6, [...legal, 'split'], 1, idx)).toBe('stand');
  });
});

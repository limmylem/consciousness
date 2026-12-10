import { describe, expect, it } from 'vitest';
import {
  bankrollForRor,
  betFor,
  countingRating,
  DEFAULT_RULES,
  fanChart,
  gameWarnings,
  kellyFraction,
  nZero,
  normalCdf,
  normalQuantile,
  probLosing,
  recommendRamp,
  riskOfRuin,
} from '../src/index';

describe('normal helpers', () => {
  it('cdf and quantile are inverse', () => {
    for (const p of [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
      expect(normalCdf(normalQuantile(p))).toBeCloseTo(p, 5);
    expect(normalCdf(1.96)).toBeCloseTo(0.975, 3);
  });
});

describe('risk maths', () => {
  it('risk of ruin is 100% without an edge and falls with bankroll', () => {
    expect(riskOfRuin(-0.01, 1.1, 1000)).toBe(1);
    const small = riskOfRuin(0.02, 3, 200);
    const big = riskOfRuin(0.02, 3, 800);
    expect(big).toBeLessThan(small);
    expect(bankrollForRor(0.02, 3, small)).toBeCloseTo(200, 6);
  });
  it('n0 = (sd / mean)^2', () => {
    expect(nZero(0.02, 3)).toBeCloseTo(22500, 6);
    expect(nZero(-0.01, 1)).toBe(Infinity);
  });
  it('losing-session probability is near 50% for a tiny edge and short sessions', () => {
    const p = probLosing(0.01, 1.15, 100);
    expect(p).toBeGreaterThan(0.45);
    expect(p).toBeLessThan(0.5);
    expect(probLosing(-0.005, 1.15, 100)).toBeGreaterThan(0.5);
  });
  it('fan chart median follows the mean', () => {
    const f = fanChart(0.01, 1.1, 100, 10);
    expect(f).toHaveLength(11);
    expect(f[10].values[2]).toBeCloseTo(10, 6);
    expect(f[10].values[0]).toBeLessThan(0);
  });
  it('kelly fraction and ramp', () => {
    expect(kellyFraction(0.01, 1.3)).toBeCloseTo(0.01 / 1.3, 12);
    expect(kellyFraction(-0.01, 1.3)).toBe(0);
    const ramp = recommendRamp({
      edgeByTc: { [-1]: -0.01, 0: -0.003, 1: 0.002, 2: 0.007, 3: 0.012, 4: 0.017 },
      variance: 1.3,
      bankroll: 10000,
      tableMin: 10,
      tableMax: 500,
      kellyMultiplier: 0.5,
      betStep: 5,
    });
    // Non-decreasing, starts at the minimum.
    expect(ramp[0].units).toBe(1);
    for (let i = 1; i < ramp.length; i++) expect(ramp[i].units).toBeGreaterThan(ramp[i - 1].units);
    expect(betFor({ kind: 'ramp', ramp }, 4, 0, 1)).toBe(ramp[ramp.length - 1].units);
  });
  it('martingale doubles after a loss up to the maximum', () => {
    const spec = { kind: 'martingale', base: 1, max: 8 } as const;
    expect(betFor(spec, 0, -4, 4)).toBe(8);
    expect(betFor(spec, 0, -8, 8)).toBe(8);
    expect(betFor(spec, 0, 2, 2)).toBe(1);
  });
});

describe('game selection', () => {
  it('warns about 6:5 and continuous shufflers', () => {
    const w = gameWarnings({ ...DEFAULT_RULES, blackjackPays: 1.2, shuffle: 'csm' });
    expect(w.filter((x) => x.severity === 'severe')).toHaveLength(2);
    expect(countingRating({ ...DEFAULT_RULES, shuffle: 'csm' }, -0.004).score).toBe(0);
  });
  it('rates deep-dealt double deck above shallow 8 deck', () => {
    const a = countingRating({ ...DEFAULT_RULES, decks: 2, penetration: 0.8 }, -0.003);
    const b = countingRating({ ...DEFAULT_RULES, decks: 8, penetration: 0.65 }, -0.0045);
    expect(a.score).toBeGreaterThan(b.score);
  });
});

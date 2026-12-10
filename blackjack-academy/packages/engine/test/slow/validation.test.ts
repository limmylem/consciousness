/**
 * Simulation validation with tolerance bands (slow: `npm run test:slow`).
 * Monte Carlo results must agree with the analytic engine within their CI,
 * and counting with a spread must show a positive edge under good conditions.
 */
import { describe, expect, it } from 'vitest';
import {
  DEFAULT_RULES,
  finiteHouseEdge,
  generateChart,
  generateIndices,
  simulate,
} from '../../src/index';

describe('simulation validation', () => {
  const rules = DEFAULT_RULES;
  const chart = generateChart(rules);
  it('flat basic strategy agrees with the analytic house edge', () => {
    const analytic = finiteHouseEdge(rules, undefined, chart).playerEV;
    const s = simulate({
      rules,
      chart,
      rounds: 3_000_000,
      seed: 11,
      bet: { kind: 'flat', units: 1 },
    });
    const halfWidth = (s.ci95Edge[1] - s.ci95Edge[0]) / 2;
    console.log(
      `analytic ${(analytic * 100).toFixed(3)}%  sim ${(s.edgePerInitialBet * 100).toFixed(3)}% ± ${(halfWidth * 100).toFixed(3)}% (${s.rounds} rounds)`,
    );
    // 99.9% band: allow 1.7 × the 95% half width.
    expect(Math.abs(s.edgePerInitialBet - analytic)).toBeLessThan(1.7 * halfWidth);
  });
  it('Hi-Lo with a 1–12 spread and indices has a positive edge at 75% penetration', () => {
    const s = simulate({
      rules,
      chart,
      rounds: 3_000_000,
      seed: 12,
      indices: generateIndices(rules),
      bet: {
        kind: 'ramp',
        ramp: [
          { tc: -100, units: 1 },
          { tc: 1, units: 2 },
          { tc: 2, units: 4 },
          { tc: 3, units: 8 },
          { tc: 4, units: 12 },
        ],
      },
    });
    console.log(
      `counting edge ${(s.edgePerInitialBet * 100).toFixed(3)}% CI [${s.ci95Edge.map((x) => (x * 100).toFixed(3)).join(', ')}]`,
    );
    expect(s.ci95Edge[0]).toBeGreaterThan(0);
  });
  it('a continuous shuffler gives a counter no edge', () => {
    const csm = { ...rules, shuffle: 'csm' as const };
    const s = simulate({
      rules: csm,
      chart,
      rounds: 1_000_000,
      seed: 13,
      bet: {
        kind: 'ramp',
        ramp: [
          { tc: -100, units: 1 },
          { tc: 2, units: 12 },
        ],
      },
    });
    console.log(`CSM counter edge ${(s.edgePerInitialBet * 100).toFixed(3)}%`);
    expect(s.ci95Edge[0]).toBeLessThan(0);
  });
});

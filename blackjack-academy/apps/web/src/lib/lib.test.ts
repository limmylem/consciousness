import { describe, expect, it } from 'vitest';
import { createRng, DEFAULT_RULES, getChart, recommendValues } from '@bja/engine';
import { accuracy, review, weight, weightedPick } from './srs';
import { generatePlan, placementStage } from './plan';
import { pct, seconds, streak, dayKey } from './format';
import { bestLegal, cellOfRef, drillCells, legalInitial, valuesFor } from './cells';
import { SRS_INTERVALS_MS } from '../config/app';
import { STAGES } from '../config/stages';

describe('srs', () => {
  it('moves up a box on a correct answer and back to 0 on a miss', () => {
    let it = review(undefined, true, 900, 0);
    expect(it.box).toBe(1);
    expect(it.due).toBe(SRS_INTERVALS_MS[1]);
    it = review(it, true, 900, 10);
    expect(it.box).toBe(2);
    it = review(it, false, 900, 20);
    expect(it.box).toBe(0);
    expect(it.seen).toBe(3);
    expect(it.correct).toBe(2);
  });
  it('caps at the last box', () => {
    let it = review(undefined, true, 1, 0);
    for (let i = 0; i < 50; i++) it = review(it, true, 1, i);
    expect(it.box).toBe(SRS_INTERVALS_MS.length - 1);
  });
  it('weights weak and due items above mastered ones', () => {
    let good = review(undefined, true, 1, 0);
    for (let i = 0; i < 6; i++) good = review(good, true, 1, 0);
    const bad = review(undefined, false, 1, 0);
    expect(weight(bad, 1)).toBeGreaterThan(weight(good, 1));
    expect(weight(undefined, 0)).toBeGreaterThan(0);
    expect(accuracy(undefined)).toBe(0);
  });
  it('weightedPick follows the weights', () => {
    const rng = createRng(3);
    const counts = { a: 0, b: 0 };
    for (let i = 0; i < 4000; i++)
      counts[weightedPick(['a', 'b'] as const, (x) => (x === 'a' ? 3 : 1), rng)]++;
    expect(counts.a / 4000).toBeGreaterThan(0.7);
    expect(counts.a / 4000).toBeLessThan(0.8);
  });
});

describe('plan', () => {
  it('covers every remaining stage within the chosen days', () => {
    for (const days of [7, 14, 30]) {
      const plan = generatePlan(days, 20, 1);
      expect(plan).toHaveLength(days);
      const seen = new Set(plan.flatMap((d) => d.tasks.map((t) => t.stage)));
      for (const s of STAGES) expect(seen.has(s.id)).toBe(true);
      for (const d of plan) {
        const total = d.tasks.reduce((a, t) => a + t.minutes, 0);
        expect(total).toBeLessThanOrEqual(20 + 1);
      }
    }
  });
  it('skips placed-out stages', () => {
    const plan = generatePlan(14, 30, 4);
    const studied = plan.slice(0, 3).flatMap((d) => d.tasks.map((t) => t.stage));
    expect(studied).not.toContain('rules');
  });
  it('placement needs 80% at each level', () => {
    expect(placementStage({ rules: 0.5, strategy: 1, counting: 1 })).toBe(1);
    expect(placementStage({ rules: 1, strategy: 0.5, counting: 1 })).toBe(2);
    expect(placementStage({ rules: 1, strategy: 1, counting: 0 })).toBe(3);
    expect(placementStage({ rules: 1, strategy: 1, counting: 1 })).toBe(4);
  });
});

describe('format', () => {
  it('formats numbers', () => {
    expect(pct(-0.0033)).toBe('−0.33%');
    expect(seconds(1500)).toBe('1.5 s');
    expect(seconds(Infinity)).toBe('—');
  });
  it('counts a practice streak ending today or yesterday', () => {
    const now = new Date(2026, 5, 10, 12).getTime();
    const day = (n: number) => dayKey(now - n * 86_400_000);
    expect(streak([day(0), day(1), day(2)], now)).toBe(3);
    expect(streak([day(1), day(2)], now)).toBe(2);
    expect(streak([day(2)], now)).toBe(0);
  });
});

describe('drill cells', () => {
  it('the trainer answer is the engine recommendation for every cell', () => {
    const rules = DEFAULT_RULES;
    const chart = getChart(rules);
    const rng = createRng(1);
    for (const c of drillCells()) {
      const values = valuesFor(c, rng);
      const legal = legalInitial(rules, values);
      expect(bestLegal(cellOfRef(chart, c), legal), `${c.kind} ${c.row} v ${c.up}`).toBe(
        recommendValues(chart, values, c.up, legal),
      );
    }
  });
});

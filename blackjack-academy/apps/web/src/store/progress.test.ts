import { beforeEach, describe, expect, it } from 'vitest';
import { EMPTY_PROGRESS, isUnlocked, useProgress } from './progress';

describe('progress store', () => {
  beforeEach(() => useProgress.getState().replace(EMPTY_PROGRESS));

  it('stages unlock in order', () => {
    const p = useProgress.getState();
    expect(isUnlocked(p, 'rules')).toBe(true);
    expect(isUnlocked(p, 'strategy')).toBe(false);
    p.pass('rules');
    expect(isUnlocked(useProgress.getState(), 'strategy')).toBe(true);
    expect(isUnlocked(useProgress.getState(), 'variance')).toBe(false);
  });
  it('placement opens earlier stages', () => {
    expect(isUnlocked({ passed: {}, placement: 4 }, 'counting')).toBe(true);
    expect(isUnlocked({ passed: {}, placement: 4 }, 'truecount')).toBe(false);
  });
  it('answers update runs and SRS items', () => {
    const p = useProgress.getState();
    p.answer('strategy', true, 800, 'k');
    p.answer('strategy', true, 800, 'k');
    p.answer('strategy', false, 800, 'k');
    const s = useProgress.getState();
    expect(s.skills.strategy).toMatchObject({ answered: 3, correct: 2, run: 0, bestRun: 2 });
    expect(s.srs.k.box).toBe(0);
  });
  it('rewards come from accuracy only: nothing in progress tracks chips won', () => {
    expect(Object.keys(EMPTY_PROGRESS).join(' ')).not.toMatch(/chip|win|profit|balance/i);
  });
});

import { describe, expect, it } from 'vitest';
import { LESSONS } from './lessons';
import { GLOSSARY } from './glossary';
import { REGIONS } from '../config/regions';
import { STAGES } from '../config/stages';

const BANNED =
  /always win|guaranteed (profit|win)|beat the casino|risk-free|can.t lose|sure thing/i;

describe('content', () => {
  it('quiz answers point at a real option', () => {
    for (const l of LESSONS)
      for (const q of l.quiz) {
        expect(q.answer, `${l.id}/${q.id}`).toBeGreaterThanOrEqual(0);
        expect(q.answer, `${l.id}/${q.id}`).toBeLessThan(q.options.length);
      }
  });
  it('every quiz-tested stage has a lesson with a quiz', () => {
    for (const s of STAGES.filter((x) => x.route.startsWith('#/lesson/'))) {
      const l = LESSONS.find((x) => `#/lesson/${x.id}` === s.route);
      expect(l?.quiz.length, s.id).toBeGreaterThan(0);
    }
  });
  it('quiz and glossary text is honest (no hype claims as correct answers)', () => {
    for (const l of LESSONS)
      for (const q of l.quiz) {
        expect(q.q).not.toMatch(BANNED);
        expect(q.options[q.answer]).not.toMatch(/guarantee|every session/i);
      }
    for (const t of GLOSSARY) expect(`${t.term} ${t.def}`).not.toMatch(BANNED);
  });
  it('every region has an age and a helpline; Australia is 18 with Gambling Help Online', () => {
    for (const r of REGIONS) {
      expect(r.minAge).toBeGreaterThanOrEqual(18);
      expect(r.helplines.length).toBeGreaterThan(0);
    }
    const au = REGIONS.find((r) => r.id === 'AU')!;
    expect(au.minAge).toBe(18);
    expect(au.helplines[0].phone).toBe('1800 858 858');
  });
});

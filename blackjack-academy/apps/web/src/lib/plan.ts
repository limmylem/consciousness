/**
 * Daily plan generator: a day-by-day schedule over N days from the placement
 * result and the minutes available per day. Each day mixes new material for
 * the current stage with review of earlier stages.
 */
import { STAGES, type StageId } from '../config/stages';

export interface PlanTask {
  stage: StageId;
  title: string;
  minutes: number;
  route: string;
}

export interface PlanDay {
  day: number;
  tasks: PlanTask[];
}

/** Relative effort per stage (how many "days" of focus it gets). */
const EFFORT: Record<StageId, number> = {
  rules: 0.5,
  strategy: 3,
  variance: 0.5,
  counting: 3,
  truecount: 1.5,
  betting: 1,
  indices: 2,
  games: 0.5,
  casino: 2,
};

const TASK_TITLE: Record<StageId, string> = {
  rules: 'Rules lesson and quiz',
  strategy: 'Basic strategy drill',
  variance: 'Risk and variance lesson',
  counting: 'Counting drill',
  truecount: 'True count drill',
  betting: 'Bet ramp lesson and builder',
  indices: 'Index play drill',
  games: 'Game selection lesson',
  casino: 'Casino-realism table',
};

const ROUTE: Record<StageId, string> = Object.fromEntries(
  STAGES.map((s) => [s.id, s.route]),
) as Record<StageId, string>;

export function generatePlan(days: number, minutesPerDay: number, startStage: number): PlanDay[] {
  const remaining = STAGES.filter((s) => s.n >= startStage);
  const done = STAGES.filter((s) => s.n < startStage);
  const effort = remaining.reduce((a, s) => a + EFFORT[s.id], 0) || 1;
  // Reserve the last ~15% of days for review and the exam.
  const studyDays = Math.max(1, Math.round(days * 0.85));
  const out: PlanDay[] = [];
  let cursor = 0;
  const bounds = remaining.map((s) => {
    const start = cursor;
    cursor += (EFFORT[s.id] / effort) * studyDays;
    return { s, start, end: cursor };
  });
  for (let d = 0; d < days; d++) {
    const tasks: PlanTask[] = [];
    // Every stage whose share of the schedule overlaps this day (short plans fit several in a day).
    const focus = bounds.filter((b) => b.start < d + 1 - 1e-9 && b.end > d + 1e-9);
    if (d < studyDays && focus.length) {
      const reviewPool = [...done, ...bounds.filter((b) => b.end <= d).map((b) => b.s)].filter(
        (s) => s.id !== 'rules',
      );
      const reviewMin = reviewPool.length ? Math.max(3, Math.round(minutesPerDay * 0.3)) : 0;
      const each = Math.max(1, Math.floor((minutesPerDay - reviewMin) / focus.length));
      for (const f of focus)
        tasks.push({
          stage: f.s.id,
          title: TASK_TITLE[f.s.id],
          minutes: each,
          route: ROUTE[f.s.id],
        });
      if (reviewMin) {
        const r = reviewPool[d % reviewPool.length];
        tasks.push({
          stage: r.id,
          title: `Review: ${TASK_TITLE[r.id].toLowerCase()}`,
          minutes: reviewMin,
          route: ROUTE[r.id],
        });
      }
    } else {
      // Final days: mixed review, then exam practice.
      const mix: StageId[] = ['strategy', 'counting', 'truecount', 'indices', 'casino'];
      const a = mix[d % mix.length];
      const b = mix[(d + 2) % mix.length];
      tasks.push({
        stage: a,
        title: `Review: ${TASK_TITLE[a].toLowerCase()}`,
        minutes: Math.ceil(minutesPerDay / 2),
        route: ROUTE[a],
      });
      tasks.push({
        stage: b,
        title: `Review: ${TASK_TITLE[b].toLowerCase()}`,
        minutes: Math.floor(minutesPerDay / 2),
        route: ROUTE[b],
      });
    }
    out.push({ day: d + 1, tasks });
  }
  return out;
}

/** Placement: highest stage the answers show the user can skip to (1 = start). */
export function placementStage(scores: {
  rules: number;
  strategy: number;
  counting: number;
}): number {
  if (scores.rules < 0.8) return 1;
  if (scores.strategy < 0.8) return 2;
  if (scores.counting < 0.8) return 3;
  return 4;
}

import { create } from 'zustand';
import type { StageId } from '../config/stages';
import { STAGES } from '../config/stages';
import { review, type SrsItem } from '../lib/srs';
import { dayKey } from '../lib/format';
import type { PlanDay } from '../lib/plan';

export interface SkillStats {
  answered: number;
  correct: number;
  totalMs: number;
  /** Current run of correct answers. */
  run: number;
  bestRun: number;
}

export type SkillId = 'strategy' | 'counting' | 'truecount' | 'indices' | 'play' | 'casino';

export interface HistoryEntry {
  t: number;
  kind: string;
  text: string;
}

export interface ExamSection {
  passed: boolean;
  at: number;
  detail: string;
}

export interface Progress {
  version: 1;
  passed: Partial<Record<StageId, number>>;
  /** Stages before this number were skipped by placement (1 = none). */
  placement: number;
  srs: Record<string, SrsItem>;
  skills: Record<SkillId, SkillStats>;
  practiceDays: string[];
  history: HistoryEntry[];
  quizBest: Record<string, number>;
  deckRuns: { ms: number; correct: boolean; at: number }[];
  exam: Record<string, ExamSection>;
  plan: { days: number; minutes: number; createdAt: number; schedule: PlanDay[] } | null;
  /** Minutes practised per day key. */
  minutesByDay: Record<string, number>;
}

const emptySkill = (): SkillStats => ({ answered: 0, correct: 0, totalMs: 0, run: 0, bestRun: 0 });

export const EMPTY_PROGRESS: Progress = {
  version: 1,
  passed: {},
  placement: 1,
  srs: {},
  skills: {
    strategy: emptySkill(),
    counting: emptySkill(),
    truecount: emptySkill(),
    indices: emptySkill(),
    play: emptySkill(),
    casino: emptySkill(),
  },
  practiceDays: [],
  history: [],
  quizBest: {},
  deckRuns: [],
  exam: {},
  plan: null,
  minutesByDay: {},
};

interface ProgressStore extends Progress {
  hydrated: boolean;
  replace: (p: Progress) => void;
  /** Record one answer for a skill (and optional SRS item). */
  answer: (skill: SkillId, ok: boolean, ms: number, srsKey?: string) => void;
  resetRun: (skill: SkillId) => void;
  pass: (stage: StageId, text?: string) => void;
  log: (kind: string, text: string) => void;
  quiz: (id: string, score: number) => void;
  deckRun: (ms: number, correct: boolean) => void;
  examResult: (section: string, passed: boolean, detail: string) => void;
  setPlacement: (n: number) => void;
  setPlan: (plan: Progress['plan']) => void;
  addMinutes: (m: number) => void;
}

function touchDay(days: string[]): string[] {
  const k = dayKey();
  return days.includes(k) ? days : [...days, k].slice(-400);
}

export const useProgress = create<ProgressStore>((set, get) => ({
  ...EMPTY_PROGRESS,
  hydrated: false,
  replace: (p) =>
    set({
      ...EMPTY_PROGRESS,
      ...p,
      skills: { ...EMPTY_PROGRESS.skills, ...p.skills },
      hydrated: true,
    }),
  answer: (skill, ok, ms, srsKey) => {
    const s = get();
    const st = { ...s.skills[skill] };
    st.answered++;
    if (ok) st.correct++;
    st.totalMs += ms;
    st.run = ok ? st.run + 1 : 0;
    st.bestRun = Math.max(st.bestRun, st.run);
    const patch: Partial<Progress> = {
      skills: { ...s.skills, [skill]: st },
      practiceDays: touchDay(s.practiceDays),
    };
    if (srsKey) patch.srs = { ...s.srs, [srsKey]: review(s.srs[srsKey], ok, ms, Date.now()) };
    set(patch);
  },
  resetRun: (skill) =>
    set((s) => ({ skills: { ...s.skills, [skill]: { ...s.skills[skill], run: 0 } } })),
  pass: (stage, text) => {
    const s = get();
    if (s.passed[stage]) return;
    const title = STAGES.find((x) => x.id === stage)?.title ?? stage;
    set({
      passed: { ...s.passed, [stage]: Date.now() },
      history: [
        ...s.history,
        { t: Date.now(), kind: 'stage', text: text ?? `Passed: ${title}` },
      ].slice(-500),
    });
  },
  log: (kind, text) =>
    set((s) => ({ history: [...s.history, { t: Date.now(), kind, text }].slice(-500) })),
  quiz: (id, score) =>
    set((s) => ({
      quizBest: { ...s.quizBest, [id]: Math.max(s.quizBest[id] ?? 0, score) },
      practiceDays: touchDay(s.practiceDays),
    })),
  deckRun: (ms, correct) =>
    set((s) => ({
      deckRuns: [...s.deckRuns, { ms, correct, at: Date.now() }].slice(-200),
      practiceDays: touchDay(s.practiceDays),
    })),
  examResult: (section, passed, detail) =>
    set((s) => ({
      exam: { ...s.exam, [section]: { passed, at: Date.now(), detail } },
      history: [
        ...s.history,
        {
          t: Date.now(),
          kind: 'exam',
          text: `Exam — ${section}: ${passed ? 'passed' : 'not passed'} (${detail})`,
        },
      ].slice(-500),
    })),
  setPlacement: (n) => set({ placement: n }),
  setPlan: (plan) => set({ plan }),
  addMinutes: (m) =>
    set((s) => {
      const k = dayKey();
      return { minutesByDay: { ...s.minutesByDay, [k]: (s.minutesByDay[k] ?? 0) + m } };
    }),
}));

export function progressSnapshot(): Progress {
  const s = useProgress.getState();
  const out: Record<string, unknown> = {};
  for (const k of Object.keys(EMPTY_PROGRESS)) out[k] = s[k as keyof Progress];
  return out as unknown as Progress;
}

/** Is a stage unlocked? Stage n needs stage n−1 passed (or placement past it). */
export function isUnlocked(p: Pick<Progress, 'passed' | 'placement'>, stage: StageId): boolean {
  const st = STAGES.find((s) => s.id === stage);
  if (!st) return false;
  if (st.n <= p.placement) return true;
  const prev = STAGES.find((s) => s.n === st.n - 1);
  return !prev || p.passed[prev.id] !== undefined || prev.n < p.placement;
}

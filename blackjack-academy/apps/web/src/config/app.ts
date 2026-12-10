/** App-wide configuration. Every tunable UI number lives here (or in regions.ts). */
export const APP_NAME = 'Blackjack Academy';
export const CHIPS_LABEL = 'practice chips';

/** Rounds per hour used to turn per-round figures into hourly ones. */
export const HANDS_PER_HOUR = 100;

export const SESSION = {
  /** Default minutes before a take-a-break reminder. */
  reminderMinutes: 30,
  reminderChoices: [15, 20, 30, 45, 60, 90],
};

export const SPEED_TARGETS_MS = {
  /** Second stage: decisions under 3 seconds. */
  fast: 3000,
  /** Third stage: table speed, under 1.5 seconds. */
  table: 1500,
};

export const MASTERY = {
  /** Basic strategy mastery: this many correct in a row. */
  strategyStreak: 200,
  /** Rules / variance / betting / games quizzes: pass mark. */
  quizPass: 0.8,
  /** Counting stage: full-deck counts in a row, correct, under this time. */
  deckCountRuns: 2,
  deckCountMs: 45_000,
  /** True count stage: prompts and pass mark. */
  trueCountPrompts: 20,
  trueCountPass: 0.9,
  /** Index stage: prompts and pass mark. */
  indexPrompts: 50,
  indexPass: 0.9,
};

/** Certification exam thresholds (section 9 of the brief), configurable. */
export const EXAM = {
  strategyHands: 200,
  strategyAccuracy: 1,
  strategyMaxMs: SPEED_TARGETS_MS.table,
  deckRuns: 5,
  deckMaxMs: 30_000,
  shoeDecks: 6,
  shoeCheckTolerance: 1,
  trueCountPrompts: 50,
  trueCountAccuracy: 0.95,
  indexPrompts: 50,
  indexAccuracy: 0.95,
};

/** Leitner boxes: review interval per box (ms). Box 0 = new / just missed. */
export const SRS_INTERVALS_MS = [
  0,
  60_000,
  10 * 60_000,
  60 * 60_000,
  24 * 3600_000,
  3 * 24 * 3600_000,
  7 * 24 * 3600_000,
];

/** Plan generator defaults. */
export const PLAN = {
  defaultMinutes: 20,
  minuteChoices: [10, 15, 20, 30, 45, 60],
  lengths: [14, 30],
};

export const SIM_DEFAULTS = {
  rounds: 400_000,
  quickRounds: 150_000,
  sessionHours: 4,
  fanHours: 100,
};

/** Paid modules (not wired; nothing is charged, see D-011). */
export const PRO_MODULES = ['indices', 'games', 'bankroll', 'analytics'] as const;

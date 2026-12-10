/** The learning path. Each stage unlocks when the previous stage's mastery test is passed. */
export type StageId =
  | 'rules'
  | 'strategy'
  | 'variance'
  | 'counting'
  | 'truecount'
  | 'betting'
  | 'indices'
  | 'games'
  | 'casino';

export interface Stage {
  id: StageId;
  n: number;
  title: string;
  summary: string;
  /** Route of the stage's main screen. */
  route: string;
  /** What passing looks like (shown to the user). */
  test: string;
}

export const STAGES: readonly Stage[] = [
  {
    id: 'rules',
    n: 1,
    title: 'Rules and table basics',
    summary: 'How a round works, what each action does, how payouts work.',
    route: '#/lesson/rules',
    test: 'Pass the rules quiz (80%).',
  },
  {
    id: 'strategy',
    n: 2,
    title: 'Basic strategy',
    summary: 'The best play for every hand, generated for your rules.',
    route: '#/trainer',
    test: '200 decisions in a row without a mistake.',
  },
  {
    id: 'variance',
    n: 3,
    title: 'Risk and variance',
    summary: 'Why good decisions still lose sessions, and what the house edge means.',
    route: '#/lesson/variance',
    test: 'Pass the variance quiz (80%).',
  },
  {
    id: 'counting',
    n: 4,
    title: 'Hi-Lo counting',
    summary: 'Card values, cancellation, full-deck counts.',
    route: '#/counting',
    test: 'Count a full deck correctly twice in a row, each under 45 seconds.',
  },
  {
    id: 'truecount',
    n: 5,
    title: 'True count',
    summary: 'Estimate decks remaining and convert the running count.',
    route: '#/truecount',
    test: '20 true count prompts at 90% or better.',
  },
  {
    id: 'betting',
    n: 6,
    title: 'Bet ramps and bankroll',
    summary: 'Spreading bets with the count, Kelly, risk of ruin.',
    route: '#/lesson/betting',
    test: 'Pass the bankroll quiz (80%).',
  },
  {
    id: 'indices',
    n: 7,
    title: 'Index plays',
    summary: 'The Illustrious 18 and Fab 4, generated for your rules.',
    route: '#/indices',
    test: '50 index prompts at 90% or better.',
  },
  {
    id: 'games',
    n: 8,
    title: 'Game selection',
    summary: 'Rules, penetration, shufflers, and why online games cannot be counted.',
    route: '#/lesson/games',
    test: 'Pass the game selection quiz (80%).',
  },
  {
    id: 'casino',
    n: 9,
    title: 'Casino realism and certification',
    summary: 'A full table at dealing speed with distractions, then the exam.',
    route: '#/casino',
    test: 'Pass every section of the certification exam.',
  },
];

export function stageById(id: StageId): Stage {
  return STAGES.find((s) => s.id === id) as Stage;
}
